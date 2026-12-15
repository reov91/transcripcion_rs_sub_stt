use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;

const PALETA: [&str; 8] = [
    "&H003C8CF0",
    "&H005AA03C",
    "&H00E68246",
    "&H00C85AA0",
    "&H005050DC",
    "&H00B4B43C",
    "&H00D0A020",
    "&H008050D0",
];

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SpeakerSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub speaker_id: Option<String>,
    pub speaker: Option<String>,
    pub coverage: f64,
    pub dominance: f64,
    pub overlap_seconds: BTreeMap<String, f64>,
    pub review: bool,
}

pub fn leer_transcripcion(path: &Path) -> Result<Vec<(f64, f64, String)>, String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let data: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let mut segmentos = Vec::new();
    if let Some(arr) = data.get("transcription").and_then(|v| v.as_array()) {
        for s in arr {
            let inicio = s
                .pointer("/offsets/from")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0)
                / 1000.0;
            let fin = s
                .pointer("/offsets/to")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0)
                / 1000.0;
            let texto = s
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if fin > inicio && !texto.is_empty() {
                segmentos.push((inicio, fin, texto));
            }
        }
    }
    if segmentos.is_empty() {
        return Err("No hay segmentos en transcription/offsets del JSON.".to_string());
    }
    Ok(segmentos)
}

pub fn leer_rttm(path: &Path) -> Result<Vec<(f64, f64, String)>, String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut segmentos = Vec::new();
    for linea in text.lines() {
        let trimmed = linea.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let campos: Vec<&str> = linea.split_whitespace().collect();
        if campos.len() < 8 || campos[0] != "SPEAKER" {
            continue;
        }
        let inicio = match campos[3].parse::<f64>() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let duracion = match campos[4].parse::<f64>() {
            Ok(v) => v,
            Err(_) => continue,
        };
        if duracion > 0.0 {
            segmentos.push((inicio, inicio + duracion, campos[7].to_string()));
        }
    }
    if segmentos.is_empty() {
        return Err("No se encontraron intervenciones SPEAKER en el RTTM.".to_string());
    }
    Ok(segmentos)
}

fn union_segundos(mut intervalos: Vec<(f64, f64)>) -> f64 {
    if intervalos.is_empty() {
        return 0.0;
    }
    intervalos.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let (mut a0, mut b0) = intervalos[0];
    let mut total = 0.0;
    for (a, b) in intervalos.into_iter().skip(1) {
        if a <= b0 {
            if b > b0 {
                b0 = b;
            }
        } else {
            total += b0 - a0;
            a0 = a;
            b0 = b;
        }
    }
    total + b0 - a0
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

pub fn asignar(
    textos: &[(f64, f64, String)],
    voces: &[(f64, f64, String)],
) -> Vec<SpeakerSegment> {
    let min_cobertura = 0.50;
    let min_dominancia = 0.70;
    let mut resultado = Vec::with_capacity(textos.len());
    for (inicio, fin, texto) in textos {
        let mut rangos: HashMap<String, Vec<(f64, f64)>> = HashMap::new();
        for (a, b, hablante) in voces {
            let x = inicio.max(*a);
            let y = fin.min(*b);
            if x < y {
                rangos
                    .entry(hablante.clone())
                    .or_default()
                    .push((x, y));
            }
        }
        let mut solapes: BTreeMap<String, f64> = BTreeMap::new();
        for (h, iv) in rangos {
            solapes.insert(h, union_segundos(iv));
        }
        let dur = fin - inicio;
        if solapes.is_empty() {
            resultado.push(SpeakerSegment {
                start: round3(*inicio),
                end: round3(*fin),
                text: texto.clone(),
                speaker_id: None,
                speaker: None,
                coverage: 0.0,
                dominance: 0.0,
                overlap_seconds: BTreeMap::new(),
                review: true,
            });
            continue;
        }
        let mut hablante = String::new();
        let mut dominante = -1.0f64;
        for (h, v) in &solapes {
            if *v > dominante {
                dominante = *v;
                hablante = h.clone();
            }
        }
        let suma: f64 = solapes.values().sum();
        let cobertura = if dur > 0.0 { dominante / dur } else { 0.0 };
        let dominancia = if suma > 0.0 { dominante / suma } else { 0.0 };
        let revisar = cobertura < min_cobertura || dominancia < min_dominancia;
        let overlap_seconds = solapes
            .iter()
            .map(|(k, v)| (k.clone(), round3(*v)))
            .collect();
        resultado.push(SpeakerSegment {
            start: round3(*inicio),
            end: round3(*fin),
            text: texto.clone(),
            speaker_id: Some(hablante.clone()),
            speaker: Some(hablante),
            coverage: round3(cobertura),
            dominance: round3(dominancia),
            overlap_seconds,
            review: revisar,
        });
    }
    resultado
}

pub fn marca_srt(t: f64) -> String {
    let ms = (t * 1000.0).round().max(0.0) as i64;
    let h = ms / 3_600_000;
    let rem = ms % 3_600_000;
    let m = rem / 60_000;
    let rem = rem % 60_000;
    let s = rem / 1000;
    let ms = rem % 1000;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

fn marca_ass(t: f64) -> String {
    let cs = (t * 100.0).round().max(0.0) as i64;
    let h = cs / 360_000;
    let rem = cs % 360_000;
    let m = rem / 6000;
    let rem = rem % 6000;
    let s = rem / 100;
    let cs = rem % 100;
    format!("{h}:{m:02}:{s:02}.{cs:02}")
}

fn marca_hms(t: f64) -> String {
    let seg = t.round().max(0.0) as i64;
    let h = seg / 3600;
    let rem = seg % 3600;
    let m = rem / 60;
    let s = rem % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

fn etiqueta(seg: &SpeakerSegment) -> String {
    seg.speaker
        .clone()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "sin_asignar".to_string())
}

fn sanitizar(s: &str) -> String {
    let filtrado: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = filtrado.trim_matches('_');
    if trimmed.is_empty() {
        "speaker".to_string()
    } else {
        trimmed.to_string()
    }
}

fn escribir_srt_combinado(segmentos: &[SpeakerSegment], destino: &Path) -> std::io::Result<()> {
    let mut out = String::new();
    for (i, seg) in segmentos.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n[{}] {}\n\n",
            i + 1,
            marca_srt(seg.start),
            marca_srt(seg.end),
            etiqueta(seg),
            seg.text
        ));
    }
    fs::write(destino, out)
}

fn escribir_srt_por_hablante(segmentos: &[SpeakerSegment], carpeta: &Path) -> std::io::Result<usize> {
    let mut grupos: BTreeMap<String, Vec<&SpeakerSegment>> = BTreeMap::new();
    for seg in segmentos {
        grupos.entry(etiqueta(seg)).or_default().push(seg);
    }
    fs::create_dir_all(carpeta)?;
    if let Ok(rd) = fs::read_dir(carpeta) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()) == Some("srt") {
                let _ = fs::remove_file(p);
            }
        }
    }
    let mut usados: BTreeSet<String> = BTreeSet::new();
    for (hablante, lista) in &grupos {
        let base = sanitizar(hablante);
        let mut nombre = base.clone();
        let mut i = 2;
        while usados.contains(&nombre.to_lowercase()) {
            nombre = format!("{base}_{i}");
            i += 1;
        }
        usados.insert(nombre.to_lowercase());
        let mut out = String::new();
        for (idx, seg) in lista.iter().enumerate() {
            out.push_str(&format!(
                "{}\n{} --> {}\n{}\n\n",
                idx + 1,
                marca_srt(seg.start),
                marca_srt(seg.end),
                seg.text
            ));
        }
        fs::write(carpeta.join(format!("{nombre}.srt")), out)?;
    }
    Ok(grupos.len())
}

fn escribir_txt_dialogo(segmentos: &[SpeakerSegment], destino: &Path) -> std::io::Result<()> {
    let mut out = String::new();
    for seg in segmentos {
        out.push_str(&format!(
            "[{} - {}] {}: {}\n",
            marca_hms(seg.start),
            marca_hms(seg.end),
            etiqueta(seg),
            seg.text
        ));
    }
    fs::write(destino, out)
}

fn escribir_ass(segmentos: &[SpeakerSegment], destino: &Path) -> std::io::Result<()> {
    let mut etiquetas: BTreeSet<String> = BTreeSet::new();
    for s in segmentos {
        etiquetas.insert(etiqueta(s));
    }
    let hablantes: Vec<String> = etiquetas
        .iter()
        .filter(|e| e.as_str() != "sin_asignar")
        .cloned()
        .collect();
    let mut estilos: HashMap<String, String> = HashMap::new();
    let mut usados: BTreeSet<String> = BTreeSet::new();
    for et in &etiquetas {
        let base = sanitizar(et);
        let mut nombre = base.clone();
        let mut i = 2;
        while usados.contains(&nombre.to_lowercase()) {
            nombre = format!("{base}_{i}");
            i += 1;
        }
        usados.insert(nombre.to_lowercase());
        estilos.insert(et.clone(), nombre);
    }
    let mut lineas: Vec<String> = vec![
        "[Script Info]".to_string(),
        "Title: Subtitulos con hablantes".to_string(),
        "ScriptType: v4.00+".to_string(),
        "PlayResX: 1920".to_string(),
        "PlayResY: 1080".to_string(),
        String::new(),
        "[V4+ Styles]".to_string(),
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding".to_string(),
    ];
    for (i, h) in hablantes.iter().enumerate() {
        let color = PALETA[i % PALETA.len()];
        lineas.push(format!(
            "Style: {},Arial,46,&H00FFFFFF,&H000000FF,{},&H96000000,-1,0,0,0,100,100,0,0,1,2,1,2,80,80,55,1",
            estilos[h], color
        ));
    }
    if let Some(est) = estilos.get("sin_asignar") {
        lineas.push(format!(
            "Style: {est},Arial,46,&H00FFFFFF,&H000000FF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,2,1,2,80,80,55,1"
        ));
    }
    lineas.push(String::new());
    lineas.push("[Events]".to_string());
    lineas.push(
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text".to_string(),
    );
    for seg in segmentos {
        let et = etiqueta(seg);
        let estilo = estilos.get(&et).cloned().unwrap_or_else(|| sanitizar(&et));
        let texto = seg.text.replace('\n', " ");
        lineas.push(format!(
            "Dialogue: 0,{},{},{},,0,0,0,,{}",
            marca_ass(seg.start),
            marca_ass(seg.end),
            estilo,
            texto
        ));
    }
    fs::write(destino, lineas.join("\n") + "\n")
}

fn escribir_json(
    segmentos: &[SpeakerSegment],
    destino: &Path,
    source: &str,
    speaker_mapping: &BTreeMap<String, String>,
) -> std::io::Result<()> {
    let data = serde_json::json!({
        "source": source,
        "speaker_mapping": speaker_mapping,
        "segments": segmentos,
    });
    let text = serde_json::to_string_pretty(&data).map_err(std::io::Error::other)?;
    fs::write(destino, text)
}

fn escribir_revision(segmentos: &[SpeakerSegment], destino: &Path) -> std::io::Result<()> {
    let mut out = String::from("Segmentos que requieren revision (heuristica de solapamiento):\n");
    for s in segmentos {
        if s.review && s.speaker_id.is_some() {
            out.push_str(&format!(
                "{} - {} [{}] cobertura={:.0}%, dominancia={:.0}%: {}\n",
                marca_srt(s.start),
                marca_srt(s.end),
                etiqueta(s),
                s.coverage * 100.0,
                s.dominance * 100.0,
                s.text
            ));
        }
    }
    out.push_str("\nSin hablante asignado:\n");
    for s in segmentos {
        if s.speaker_id.is_none() {
            out.push_str(&format!(
                "{} - {}: {}\n",
                marca_srt(s.start),
                marca_srt(s.end),
                s.text
            ));
        }
    }
    fs::write(destino, out)
}

pub struct Resumen {
    pub segmentos: usize,
    pub hablantes: usize,
    pub archivos_por_hablante: usize,
    pub dudosos: usize,
    pub sin_asignar: usize,
}

pub fn generar(
    json_whisper: &Path,
    rttm: &Path,
    out_dir: &Path,
    source: &str,
    separado: bool,
    mapping: Option<&BTreeMap<String, String>>,
) -> Result<Resumen, String> {
    let textos = leer_transcripcion(json_whisper)?;
    let voces = leer_rttm(rttm)?;
    let mut segmentos = asignar(&textos, &voces);

    let detectados: BTreeSet<String> = segmentos
        .iter()
        .filter_map(|s| s.speaker_id.clone())
        .collect();
    let mut completo: BTreeMap<String, String> = BTreeMap::new();
    for h in &detectados {
        let nombre = mapping
            .and_then(|m| m.get(h))
            .filter(|v| !v.is_empty())
            .cloned()
            .unwrap_or_else(|| h.clone());
        completo.insert(h.clone(), nombre);
    }
    for seg in &mut segmentos {
        if let Some(id) = &seg.speaker_id {
            if let Some(n) = completo.get(id) {
                seg.speaker = Some(n.clone());
            }
        }
    }

    escribir_srt_combinado(&segmentos, &out_dir.join("subtitulos_con_hablantes.srt"))
        .map_err(|e| e.to_string())?;
    escribir_txt_dialogo(
        &segmentos,
        &out_dir.join("transcripcion_con_hablantes.txt"),
    )
    .map_err(|e| e.to_string())?;
    escribir_ass(&segmentos, &out_dir.join("subtitulos_con_hablantes.ass"))
        .map_err(|e| e.to_string())?;
    escribir_json(
        &segmentos,
        &out_dir.join("transcripcion_con_hablantes.json"),
        source,
        &completo,
    )
    .map_err(|e| e.to_string())?;
    escribir_revision(&segmentos, &out_dir.join("revision.txt")).map_err(|e| e.to_string())?;

    let numero_hablantes = if separado {
        escribir_srt_por_hablante(&segmentos, &out_dir.join("hablantes"))
            .map_err(|e| e.to_string())?
    } else {
        0
    };

    Ok(Resumen {
        segmentos: segmentos.len(),
        hablantes: detectados.len(),
        archivos_por_hablante: numero_hablantes,
        dudosos: segmentos
            .iter()
            .filter(|s| s.review && s.speaker_id.is_some())
            .count(),
        sin_asignar: segmentos.iter().filter(|s| s.speaker_id.is_none()).count(),
    })
}
