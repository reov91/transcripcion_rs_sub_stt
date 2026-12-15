use anyhow::{bail, Result};
use rustfft::{num_complex::Complex, FftPlanner};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;
use tract_onnx::prelude::*;

const SAMPLE_RATE: usize = 16000;
const FRAME_LEN: usize = 400;
const FRAME_SHIFT: usize = 160;
const N_FFT: usize = 512;
const N_MEL: usize = 80;

pub struct Turno {
    pub campos: Vec<String>,
    pub start: f64,
    pub dur: f64,
    pub end: f64,
}

fn leer_wav_mono16(path: &Path) -> Result<(Vec<f32>, usize)> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.bits_per_sample != 16 {
        bail!("Se esperaba un WAV PCM de 16 bits.");
    }
    let samples: Vec<i16> = reader
        .samples::<i16>()
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let sr = spec.sample_rate as usize;
    if spec.channels == 1 {
        Ok((samples.into_iter().map(|s| s as f32).collect(), sr))
    } else {
        let ch = spec.channels as usize;
        let mut out = Vec::with_capacity(samples.len() / ch);
        for chunk in samples.chunks(ch) {
            let sum: f32 = chunk.iter().map(|&s| s as f32).sum();
            out.push(sum / ch as f32);
        }
        Ok((out, sr))
    }
}

fn leer_rttm(path: &Path) -> Result<Vec<Turno>> {
    let text = fs::read_to_string(path)?;
    let mut turnos = Vec::new();
    for linea in text.lines() {
        let campos: Vec<String> = linea.split_whitespace().map(|s| s.to_string()).collect();
        if campos.len() < 8 || campos[0] != "SPEAKER" {
            continue;
        }
        let start = match campos[3].parse::<f64>() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let dur = match campos[4].parse::<f64>() {
            Ok(v) => v,
            Err(_) => continue,
        };
        if dur > 0.0 {
            turnos.push(Turno {
                campos,
                start,
                dur,
                end: start + dur,
            });
        }
    }
    if turnos.is_empty() {
        bail!("RTTM sin segmentos SPEAKER.");
    }
    Ok(turnos)
}

fn mel_scale(f: f64) -> f64 {
    1127.0 * (1.0 + f / 700.0).ln()
}

struct Fbank {
    banks: Vec<Vec<f32>>,
    window: Vec<f32>,
    planner: std::sync::Arc<dyn rustfft::Fft<f32>>,
}

impl Fbank {
    fn new() -> Self {
        let num_fft_bins = N_FFT / 2; // 256
        let nyquist = 0.5 * SAMPLE_RATE as f64;
        let low_freq = 20.0;
        let high_freq = nyquist;
        let fft_bin_width = SAMPLE_RATE as f64 / N_FFT as f64;
        let mel_low = mel_scale(low_freq);
        let mel_high = mel_scale(high_freq);
        let delta = (mel_high - mel_low) / (N_MEL as f64 + 1.0);
        let mut banks = vec![vec![0.0f32; num_fft_bins]; N_MEL];
        for b in 0..N_MEL {
            let left = mel_low + b as f64 * delta;
            let center = mel_low + (b as f64 + 1.0) * delta;
            let right = mel_low + (b as f64 + 2.0) * delta;
            for k in 0..num_fft_bins {
                let mel = mel_scale(fft_bin_width * k as f64);
                let up = (mel - left) / (center - left);
                let down = (right - mel) / (right - center);
                banks[b][k] = up.min(down).max(0.0) as f32;
            }
        }
        let window: Vec<f32> = (0..FRAME_LEN)
            .map(|n| {
                (0.54 - 0.46 * (2.0 * std::f64::consts::PI * n as f64 / (FRAME_LEN as f64 - 1.0)).cos())
                    as f32
            })
            .collect();
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);
        Self {
            banks,
            window,
            planner: fft,
        }
    }

    fn features(&self, samples: &[f32]) -> Result<Vec<f32>> {
        if samples.len() < FRAME_LEN {
            bail!("Audio demasiado corto para fbank.");
        }
        let n_frames = 1 + (samples.len() - FRAME_LEN) / FRAME_SHIFT;
        let mut feats = vec![0.0f32; n_frames * N_MEL];
        let mut buffer = vec![Complex::<f32>::new(0.0, 0.0); N_FFT];
        let mut frame = vec![0.0f32; FRAME_LEN];
        for f in 0..n_frames {
            let start = f * FRAME_SHIFT;
            let mut mean = 0.0f32;
            for i in 0..FRAME_LEN {
                frame[i] = samples[start + i];
                mean += frame[i];
            }
            mean /= FRAME_LEN as f32;
            for x in frame.iter_mut() {
                *x -= mean;
            }
            let first = frame[0];
            let mut prev = first;
            for x in frame.iter_mut() {
                let v = *x;
                *x = v - 0.97 * prev;
                prev = v;
            }
            for i in 0..N_FFT {
                if i < FRAME_LEN {
                    buffer[i] = Complex::new(frame[i] * self.window[i], 0.0);
                } else {
                    buffer[i] = Complex::new(0.0, 0.0);
                }
            }
            self.planner.process(&mut buffer);
            let mut power = [0.0f32; N_FFT / 2];
            for k in 0..N_FFT / 2 {
                let c = buffer[k];
                power[k] = c.re * c.re + c.im * c.im;
            }
            for b in 0..N_MEL {
                let mut sum = 0.0f32;
                for k in 0..N_FFT / 2 {
                    sum += self.banks[b][k] * power[k];
                }
                let e = sum.max(f32::EPSILON).ln();
                feats[f * N_MEL + b] = e;
            }
        }
        for b in 0..N_MEL {
            let mut mean = 0.0f64;
            for f in 0..n_frames {
                mean += feats[f * N_MEL + b] as f64;
            }
            mean /= n_frames as f64;
            for f in 0..n_frames {
                feats[f * N_MEL + b] = (feats[f * N_MEL + b] as f64 - mean) as f32;
            }
        }
        Ok(feats)
    }
}

fn distancia_matriz(x: &[Vec<f32>]) -> Vec<Vec<f64>> {
    let n = x.len();
    let mut d = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let mut dot = 0.0f64;
            for k in 0..x[i].len() {
                dot += x[i][k] as f64 * x[j][k] as f64;
            }
            let mut dist = 1.0 - dot;
            if !dist.is_finite() {
                dist = 1.0;
            }
            d[i][j] = dist;
            d[j][i] = dist;
        }
    }
    d
}

fn jerarquia(d: &[Vec<f64>]) -> Vec<(usize, usize)> {
    let n = d.len();
    if n <= 1 {
        return Vec::new();
    }
    let mut dist = d.to_vec();
    let mut size = vec![1.0f64; n];
    let mut activos = vec![true; n];
    let mut merges = Vec::with_capacity(n - 1);
    let mut restantes = n;
    while restantes > 1 {
        let mut best_i = 0usize;
        let mut best_j = 1usize;
        let mut best = f64::INFINITY;
        for i in 0..n {
            if !activos[i] {
                continue;
            }
            for j in (i + 1)..n {
                if !activos[j] {
                    continue;
                }
                if dist[i][j] < best {
                    best = dist[i][j];
                    best_i = i;
                    best_j = j;
                }
            }
        }
        let si = size[best_i];
        let sj = size[best_j];
        for c in 0..n {
            if c != best_i && activos[c] {
                let nd = (si * dist[best_i][c] + sj * dist[best_j][c]) / (si + sj);
                dist[best_i][c] = nd;
                dist[c][best_i] = nd;
            }
        }
        size[best_i] = si + sj;
        activos[best_j] = false;
        merges.push((best_i, best_j));
        restantes -= 1;
    }
    merges
}

fn labels_para_k(n: usize, merges: &[(usize, usize)], k: usize) -> Vec<usize> {
    let k = k.max(1);
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut a: usize) -> usize {
        while parent[a] != a {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        a
    }
    let merges_a_usar = n.saturating_sub(k);
    for &(a, b) in merges.iter().take(merges_a_usar) {
        let ra = find(&mut parent, a);
        let rb = find(&mut parent, b);
        if ra != rb {
            parent[rb] = ra;
        }
    }
    let mut map: HashMap<usize, usize> = HashMap::new();
    let mut labels = vec![0usize; n];
    for i in 0..n {
        let r = find(&mut parent, i);
        let next = map.len();
        let lab = *map.entry(r).or_insert(next);
        labels[i] = lab;
    }
    labels
}

fn aglomerar(d: &[Vec<f64>], k: usize) -> Vec<usize> {
    let n = d.len();
    if n == 0 {
        return Vec::new();
    }
    if k <= 1 {
        return vec![0; n];
    }
    let merges = jerarquia(d);
    labels_para_k(n, &merges, k)
}

fn silhouette_score(d: &[Vec<f64>], labels: &[usize]) -> f64 {
    let n = labels.len();
    if n == 0 {
        return 0.0;
    }
    let mut grupos: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, l) in labels.iter().enumerate() {
        grupos.entry(*l).or_default().push(i);
    }
    if grupos.len() < 2 || grupos.len() >= n {
        return 0.0;
    }
    let mut total = 0.0;
    for i in 0..n {
        let li = labels[i];
        let same = &grupos[&li];
        let a = if same.len() <= 1 {
            0.0
        } else {
            let mut sum = 0.0;
            for &j in same {
                if j != i {
                    sum += d[i][j];
                }
            }
            sum / (same.len() - 1) as f64
        };
        let mut b = f64::INFINITY;
        for (lj, idxs) in &grupos {
            if *lj == li {
                continue;
            }
            let mut sum = 0.0;
            for &j in idxs {
                sum += d[i][j];
            }
            let avg = sum / idxs.len() as f64;
            if avg < b {
                b = avg;
            }
        }
        let s = if a.max(b) > 0.0 { (b - a) / a.max(b) } else { 0.0 };
        total += if same.len() <= 1 { 0.0 } else { s };
    }
    total / n as f64
}

fn elegir_k_auto(d: &[Vec<f64>], n: usize) -> usize {
    if n < 3 {
        return n.max(1);
    }
    let max_k = 20.min(n - 1);
    if max_k < 2 {
        return 1;
    }
    let merges = jerarquia(d);
    let mut mejor_k = 2;
    let mut mejor_score = -2.0f64;
    for k in 2..=max_k {
        let labels = labels_para_k(n, &merges, k);
        let uniq: BTreeSet<usize> = labels.iter().copied().collect();
        if uniq.len() < 2 {
            continue;
        }
        let score = silhouette_score(d, &labels);
        if score > mejor_score {
            mejor_k = k;
            mejor_score = score;
        }
    }
    mejor_k
}

fn resolver_onnx(modelo: &Path) -> Result<std::path::PathBuf> {
    if modelo.is_dir() {
        let onnx = modelo.join("speaker-embedding.onnx");
        if onnx.is_file() {
            return Ok(onnx);
        }
        bail!(
            "El directorio {} no contiene speaker-embedding.onnx (se requiere ONNX en Rust).",
            modelo.display()
        );
    }
    if modelo.is_file() && modelo.extension().and_then(|e| e.to_str()) == Some("onnx") {
        return Ok(modelo.to_path_buf());
    }
    bail!(
        "Modelo Wespeaker ONNX no encontrado en {} (coloca speaker-embedding.onnx).",
        modelo.display()
    )
}

fn embedding_file(fbank: &Fbank, samples: &[f32]) -> Result<Vec<f32>> {
    let feats = fbank.features(samples)?;
    let mut t = 0usize;
    if !feats.is_empty() {
        t = feats.len() / N_MEL;
    }
    if t == 0 {
        bail!("Fbank sin frames.");
    }
    Ok(feats)
}

pub fn recluster(
    wav: &Path,
    rttm_in: &Path,
    rttm_out: &Path,
    n_speakers: i64,
    wespeaker_model: &Path,
    on_progress: &mut dyn FnMut(usize, usize),
) -> Result<usize, String> {
    let onnx = resolver_onnx(wespeaker_model).map_err(|e| e.to_string())?;
    let model = tract_onnx::onnx()
        .model_for_path(&onnx)
        .map_err(|e| format!("ONNX model: {e}"))?
        .into_optimized()
        .map_err(|e| format!("ONNX optimize: {e}"))?
        .into_runnable()
        .map_err(|e| format!("ONNX runnable: {e}"))?;

    let (audio, sr) = leer_wav_mono16(wav).map_err(|e| e.to_string())?;
    if sr != SAMPLE_RATE {
        return Err(format!("Se esperaba WAV a 16 kHz, recibido {sr} Hz."));
    }
    let turnos = leer_rttm(rttm_in).map_err(|e| e.to_string())?;
    let n_total = turnos.len();
    let fbank = Fbank::new();
    let max_samples = (8.0 * sr as f64) as usize;
    let min_samples = (0.1 * sr as f64) as usize;

    let mut x: Vec<Vec<f32>> = Vec::with_capacity(n_total);
    let mut dur = Vec::with_capacity(n_total);
    on_progress(0, n_total);

    for (i, t) in turnos.iter().enumerate() {
        let a = (t.start * sr as f64).round().max(0.0) as usize;
        let a = a.min(audio.len());
        let b = (t.end * sr as f64).round().max(0.0) as usize;
        let b = b.min(audio.len()).max(a);
        let mut frag = audio[a..b].to_vec();
        if frag.len() > max_samples {
            let centro = (frag.len() - max_samples) / 2;
            frag = frag[centro..centro + max_samples].to_vec();
        }
        if frag.len() < min_samples {
            frag.resize(min_samples, 0.0);
        }
        let feats = fbank.features(&frag).map_err(|e| e.to_string())?;
        let t_frames = feats.len() / N_MEL;
        let input = Tensor::from_shape(&[1, t_frames, N_MEL], &feats)
            .map_err(|e| e.to_string())?
            .into_tvalue();
        let outputs = model
            .run(tvec!(input))
            .map_err(|e| format!("embedding: {e}"))?;
        if outputs.is_empty() {
            return Err("ONNX sin salida.".to_string());
        }
        let view = outputs[0]
            .to_plain_array_view::<f32>()
            .map_err(|e| e.to_string())?;
        let mut e: Vec<f32> = view.iter().copied().collect();
        let norma = e.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
        if norma > 0.0 {
            for v in e.iter_mut() {
                *v = (*v as f64 / norma) as f32;
            }
        }
        x.push(e);
        dur.push(t.dur as f32);
        if (i + 1) % 5 == 0 || i + 1 == n_total {
            on_progress(i + 1, n_total);
        }
    }

    let mut anchor_min = 2.5f64;
    let mut anclas: Vec<usize> = (0..n_total)
        .filter(|&i| dur[i] as f64 >= anchor_min)
        .collect();
    while anclas.len() < 8 && anchor_min > 1.0 {
        anchor_min -= 0.5;
        anclas = (0..n_total)
            .filter(|&i| dur[i] as f64 >= anchor_min)
            .collect();
    }
    if anclas.len() < 2 {
        let mut idx: Vec<usize> = (0..n_total).collect();
        idx.sort_by(|&a, &b| dur[b].partial_cmp(&dur[a]).unwrap_or(std::cmp::Ordering::Equal));
        idx.truncate(8.min(n_total));
        idx.sort_unstable();
        anclas = idx;
    }
    let xa: Vec<Vec<f32>> = anclas.iter().map(|&i| x[i].clone()).collect();
    let da = distancia_matriz(&xa);
    let k_auto = elegir_k_auto(&da, anclas.len());

    let n_objetivo = if n_speakers >= 2 { n_speakers as usize } else { 0 };
    let mut k_anchor = if n_objetivo > 0 {
        k_auto.min(n_objetivo)
    } else {
        k_auto
    };
    k_anchor = k_anchor.max(1).min(anclas.len());
    let mut lab_anchor = if k_anchor >= 2 {
        aglomerar(&da, k_anchor)
    } else {
        vec![0usize; anclas.len()]
    };

    let dim = x[0].len();
    let mut cent = vec![vec![0.0f64; dim]; k_anchor];
    for (ai, &pi) in anclas.iter().enumerate() {
        let c = lab_anchor[ai];
        for k in 0..dim {
            cent[c][k] += x[pi][k] as f64;
        }
    }
    for c in 0..k_anchor {
        let norm = cent[c].iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 0.0 {
            for v in cent[c].iter_mut() {
                *v /= norm;
            }
        }
    }
    let mut asign = vec![0usize; n_total];
    let mut best_sim = vec![0.0f64; n_total];
    for i in 0..n_total {
        let mut best = -f64::INFINITY;
        let mut bc = 0usize;
        for c in 0..k_anchor {
            let dot: f64 = (0..dim)
                .map(|k| x[i][k] as f64 * cent[c][k])
                .sum();
            if dot > best {
                best = dot;
                bc = c;
            }
        }
        asign[i] = bc;
        best_sim[i] = best;
    }
    let mut labels = asign.clone();
    for (ai, &pi) in anclas.iter().enumerate() {
        labels[pi] = lab_anchor[ai];
    }
    let mut es_ancla = vec![false; n_total];
    for &i in &anclas {
        es_ancla[i] = true;
    }
    let pool: Vec<usize> = (0..n_total)
        .filter(|&i| !es_ancla[i] && best_sim[i] < 0.30)
        .collect();

    if !pool.is_empty() && n_objetivo > 0 {
        let restantes = n_objetivo.saturating_sub(k_anchor);
        if restantes > 0 {
            let k_pool = restantes.min(pool.len());
            if k_pool <= 1 {
                for &p in &pool {
                    labels[p] = k_anchor;
                }
            } else {
                let xp: Vec<Vec<f32>> = pool.iter().map(|&i| x[i].clone()).collect();
                let dp = distancia_matriz(&xp);
                let lp = aglomerar(&dp, k_pool);
                for (pi, &p) in pool.iter().enumerate() {
                    labels[p] = k_anchor + lp[pi];
                }
            }
        } else {
            for &p in &pool {
                labels[p] = asign[p];
            }
        }
    } else if !pool.is_empty() {
        for &p in &pool {
            labels[p] = asign[p];
        }
    }

    if n_objetivo > 0 && pool.is_empty() {
        let uniq: BTreeSet<usize> = labels.iter().copied().collect();
        if uniq.len() < n_objetivo {
            let k2 = n_objetivo.min(anclas.len());
            if k2 > k_anchor {
                lab_anchor = if k2 >= 2 {
                    aglomerar(&da, k2)
                } else {
                    vec![0usize; anclas.len()]
                };
                for (ai, &pi) in anclas.iter().enumerate() {
                    labels[pi] = lab_anchor[ai];
                }
                let mut cent2 = vec![vec![0.0f64; dim]; k2];
                for (ai, &pi) in anclas.iter().enumerate() {
                    let c = lab_anchor[ai];
                    for k in 0..dim {
                        cent2[c][k] += x[pi][k] as f64;
                    }
                }
                for c in 0..k2 {
                    let norm = cent2[c].iter().map(|v| v * v).sum::<f64>().sqrt();
                    if norm > 0.0 {
                        for v in cent2[c].iter_mut() {
                            *v /= norm;
                        }
                    }
                }
                for i in 0..n_total {
                    if !es_ancla[i] {
                        let mut best = -f64::INFINITY;
                        let mut bc = 0usize;
                        for c in 0..k2 {
                            let dot: f64 = (0..dim)
                                .map(|k| x[i][k] as f64 * cent2[c][k])
                                .sum();
                            if dot > best {
                                best = dot;
                                bc = c;
                            }
                        }
                        labels[i] = bc;
                    }
                }
            }
        }
    }

    let mut total_por_cluster: HashMap<usize, f64> = HashMap::new();
    for (i, t) in turnos.iter().enumerate() {
        let c = labels[i];
        *total_por_cluster.entry(c).or_insert(0.0) += t.dur;
    }
    let mut orden: Vec<(usize, f64)> = total_por_cluster.into_iter().collect();
    orden.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let ancho = 2.max(orden.len().to_string().len());
    let mut mapa: HashMap<usize, String> = HashMap::new();
    for (pos, (c, _)) in orden.iter().enumerate() {
        mapa.insert(*c, format!("speaker_{:0ancho$}", pos + 1));
    }

    let mut salida: Vec<(f64, String)> = Vec::with_capacity(n_total);
    for (i, t) in turnos.iter().enumerate() {
        let mut campos = t.campos.clone();
        if let Some(label) = mapa.get(&labels[i]) {
            campos[7] = label.clone();
        }
        salida.push((t.start, campos.join(" ")));
    }
    salida.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut text = String::new();
    for (_, linea) in &salida {
        text.push_str(linea);
        text.push('\n');
    }
    fs::write(rttm_out, text).map_err(|e| e.to_string())?;
    Ok(orden.len())
}
