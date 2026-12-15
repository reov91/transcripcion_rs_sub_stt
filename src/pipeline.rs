use crate::config;
use crate::model_catalog;
use crate::recluster;
use crate::salidas;
use crate::state::{now_ts, FileEntry, JobState, Updater};
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::CString;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

pub const IDIOMAS: [&str; 12] = [
    "auto", "es", "en", "pt", "fr", "it", "de", "nl", "ru", "ja", "zh", "ko",
];

pub fn modelo_valido(modelo: &str) -> bool {
    if let Some(spec) = model_catalog::by_id(modelo) {
        return spec.category == "transcription";
    }
    model_catalog::resolve_local_model(modelo).is_some()
}

pub fn idioma_valido(idioma: &str) -> bool {
    IDIOMAS.contains(&idioma)
}

pub fn extension_permitida(ext: &str) -> bool {
    matches!(
        ext,
        ".wav"
            | ".mp3"
            | ".flac"
            | ".ogg"
            | ".oga"
            | ".opus"
            | ".m4a"
            | ".aac"
            | ".wma"
            | ".mp4"
            | ".mkv"
            | ".mov"
            | ".avi"
            | ".webm"
            | ".flv"
            | ".m4v"
            | ".wmv"
            | ".mpg"
            | ".mpeg"
            | ".ts"
    )
}

fn env_or(key: &str, default: PathBuf) -> PathBuf {
    std::env::var(key)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or(default)
}

pub fn ffmpeg_bin() -> PathBuf {
    env_or("FFMPEG", PathBuf::from("/usr/bin/ffmpeg"))
}

pub fn ffprobe_bin() -> PathBuf {
    env_or("FFPROBE", PathBuf::from("/usr/bin/ffprobe"))
}

pub fn nemo_bin() -> PathBuf {
    env_or(
        "NEMO_BIN",
        PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/root".into()))
            .join(".local/bin/nemo-speech"),
    )
}

fn path_executable(path: &Path) -> bool {
    if !path.exists() {
        return false;
    }
    match CString::new(path.to_string_lossy().as_bytes()) {
        Ok(c) => unsafe { libc::access(c.as_ptr(), libc::X_OK) == 0 },
        Err(_) => false,
    }
}

pub fn gpu_disponible() -> bool {
    if std::env::var("TRANSCRIPTOR_FORCE_CPU").ok().as_deref() == Some("1") {
        return false;
    }
    if !cfg!(feature = "cuda") {
        return false;
    }
    Path::new("/dev/nvidia0").exists()
        || Command::new("nvidia-smi")
            .arg("--query-gpu=name")
            .arg("--format=csv,noheader")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
}

fn info_path(path: &Path) -> Value {
    json!({
        "path": path.to_string_lossy(),
        "existe": path.exists(),
        "ejecutable": path_executable(path),
    })
}

pub fn verificar_entorno() -> Value {
    let estado_modelos = config::estado_modelos(None);
    let modelos_whisper = estado_modelos
        .pointer("/whisper_cpp/modelos")
        .cloned()
        .unwrap_or_else(|| json!([]));
    let self_exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("rs_sub_stt"));
    let ffmpeg = ffmpeg_bin();
    let nemo = nemo_bin();
    let gpu_disponible = gpu_disponible();
    let ok = ffmpeg.exists() && nemo.exists();
    json!({
        "ok": ok,
        "ffmpeg": info_path(&ffmpeg),
        "whisper_cli": {
            "path": self_exe.to_string_lossy(),
            "existe": true,
            "ejecutable": true,
            "backend": "whisper-rs",
        },
        "nemo_speech": info_path(&nemo),
        "separador": {
            "path": self_exe.to_string_lossy(),
            "existe": true,
            "ejecutable": false,
        },
        "whisper_modelos": modelos_whisper,
        "modelos": estado_modelos,
        "gpu": {
            "disponible": gpu_disponible,
            "python": "",
            "script": "",
            "backend": "whisper-rs",
        },
        "recluster": {
            "disponible": true,
            "script": self_exe.to_string_lossy(),
        },
        "jobs_dir": config::job_root().to_string_lossy(),
    })
}

const INTERNAL_FILES: [&str; 3] = ["hablantes.rttm", "hablantes_nemo.rttm", "revision.txt"];

pub fn mover_internos(job_dir: &Path, out_dir: &Path) {
    let internal = job_dir.join(".internal");
    let _ = fs::create_dir_all(&internal);
    for name in INTERNAL_FILES {
        let src = out_dir.join(name);
        if src.is_file() {
            let dst = internal.join(name);
            let _ = fs::rename(&src, &dst);
        }
    }
}

fn es_interno(rel: &str) -> bool {
    INTERNAL_FILES.contains(&rel)
}

fn copiar_recursivo(origen: &Path, destino: &Path) -> std::io::Result<()> {
    fs::create_dir_all(destino)?;
    for ent in fs::read_dir(origen)? {
        let ent = ent?;
        let p = ent.path();
        let dst = destino.join(ent.file_name());
        if p.is_dir() {
            copiar_recursivo(&p, &dst)?;
        } else if p.is_file() {
            fs::copy(&p, &dst)?;
        }
    }
    Ok(())
}

fn timestamp_compacto() -> String {
    unsafe {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as libc::time_t)
            .unwrap_or(0);
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&now, &mut tm);
        format!(
            "{:04}{:02}{:02}-{:02}{:02}{:02}",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec
        )
    }
}

fn limpiar_stem(filename: &str) -> String {
    let raw = Path::new(filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("resultado");
    let nombre: String = raw
        .chars()
        .map(|c| if c == '/' || c == '\\' || c == '\0' { '_' } else { c })
        .map(|c| if c.is_control() { '_' } else { c })
        .collect();
    let nombre = nombre.trim().to_string();
    if nombre.is_empty() || nombre == "." || nombre == ".." {
        "resultado".to_string()
    } else {
        nombre
    }
}

pub fn publicar_resultado(out_dir: &Path, filename: &str) -> Result<PathBuf, String> {
    let stem = limpiar_stem(filename);
    let ts = timestamp_compacto();
    let root = config::output_root();
    fs::create_dir_all(&root).map_err(|e| format!("No se pudo crear carpeta de salida: {e}"))?;
    let mut nombre = format!("{stem}__{ts}");
    let mut destino = root.join(&nombre);
    let mut i = 2;
    while destino.exists() {
        nombre = format!("{stem}__{ts}-{i}");
        destino = root.join(&nombre);
        i += 1;
    }
    copiar_recursivo(out_dir, &destino).map_err(|e| format!("No se pudo publicar resultado: {e}"))?;
    Ok(destino)
}

pub fn sincronizar_resultado(out_dir: &Path, destino: &Path) -> Result<(), String> {
    if destino.exists() {
        if destino.is_dir() {
            fs::remove_dir_all(destino).map_err(|e| e.to_string())?;
        } else {
            fs::remove_file(destino).map_err(|e| e.to_string())?;
        }
    }
    copiar_recursivo(out_dir, destino).map_err(|e| format!("No se pudo actualizar resultado: {e}"))?;
    Ok(())
}

fn run_cmd(
    cmd: &[String],
    log_path: &Path,
    cwd: Option<&Path>,
    env: Option<&[(String, String)]>,
) -> Result<(), String> {
    if let Ok(mut log) = fs::OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(log, "\n$ {}", cmd.join(" "));
    }
    let mut command = Command::new(&cmd[0]);
    command.args(&cmd[1..]);
    if let Some(c) = cwd {
        command.current_dir(c);
    }
    if let Some(vars) = env {
        for (k, v) in vars {
            command.env(k, v);
        }
    }
    let output = command
        .output()
        .map_err(|e| format!("No se pudo ejecutar {}: {e}", cmd[0]))?;
    let mut combinado = output.stdout;
    combinado.extend_from_slice(&output.stderr);
    let texto = String::from_utf8_lossy(&combinado);
    if let Ok(mut log) = fs::OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = log.write_all(&combinado);
    }
    if !output.status.success() {
        let cola: Vec<&str> = texto.lines().rev().take(14).collect();
        let mut cola: Vec<&str> = cola.into_iter().collect();
        cola.reverse();
        return Err(format!(
            "El comando fallo (codigo {}): {}\n{}",
            output.status.code().unwrap_or(-1),
            cmd.join(" "),
            cola.join("\n")
        ));
    }
    Ok(())
}

fn duracion_audio(path: &Path) -> Option<f64> {
    let out = Command::new(ffprobe_bin())
        .args([
            "-v",
            "quiet",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(path)
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse::<f64>().ok()
}

pub fn comprimir(carpeta: &Path, zip_destino: &Path) -> Result<(), String> {
    let mut archivos: Vec<PathBuf> = Vec::new();
    fn recorrer(dir: &Path, accum: &mut Vec<PathBuf>) -> std::io::Result<()> {
        for ent in fs::read_dir(dir)? {
            let ent = ent?;
            let p = ent.path();
            if p.is_dir() {
                recorrer(&p, accum)?;
            } else if p.is_file() {
                accum.push(p);
            }
        }
        Ok(())
    }
    recorrer(carpeta, &mut archivos).map_err(|e| e.to_string())?;
    let zip_abs = zip_destino.canonicalize().ok();
    archivos.retain(|p| {
        if p == zip_destino {
            return false;
        }
        if let Some(z) = &zip_abs {
            if p.canonicalize().ok().as_ref() == Some(z) {
                return false;
            }
        }
        true
    });
    let rel_de = |p: &Path| -> String {
        p.strip_prefix(carpeta)
            .unwrap_or(p)
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/")
    };
    archivos.sort_by_key(|p| rel_de(p));
    let file = fs::File::create(zip_destino).map_err(|e| e.to_string())?;
    let mut writer = zip::ZipWriter::new(file);
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    for archivo in archivos {
        let rel = rel_de(&archivo);
        if es_interno(&rel) {
            continue;
        }
        writer.start_file(rel, options).map_err(|e| e.to_string())?;
        let mut f = fs::File::open(&archivo).map_err(|e| e.to_string())?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        writer.write_all(&buf).map_err(|e| e.to_string())?;
    }
    writer.finish().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn listar_salidas(carpeta: &Path) -> Vec<FileEntry> {
    let mut archivos = Vec::new();
    fn recorrer(dir: &Path, base: &Path, accum: &mut Vec<(String, u64, bool)>) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                recorrer(&p, base, accum);
            } else if p.is_file() {
                let rel = p
                    .strip_prefix(base)
                    .unwrap_or(&p)
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                let size = p.metadata().map(|m| m.len()).unwrap_or(0);
                let is_zip = p.extension().and_then(|e| e.to_str()) == Some("zip");
                accum.push((rel, size, is_zip));
            }
        }
    }
    let mut accum = Vec::new();
    recorrer(carpeta, carpeta, &mut accum);
    accum.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, size, is_zip) in accum {
        if es_interno(&name) {
            continue;
        }
        archivos.push(FileEntry {
            name,
            size,
            kind: if is_zip { "zip".to_string() } else { "text".to_string() },
        });
    }
    archivos
}

pub fn adoptar_legacy() {
    let root = config::job_root();
    let Ok(rd) = fs::read_dir(&root) else { return };
    for ent in rd.flatten() {
        let carpeta = ent.path();
        if !carpeta.is_dir() || carpeta.join("job.json").exists() {
            continue;
        }
        let out = carpeta.join("out");
        if !out.is_dir() {
            continue;
        }
        let completo = out.join("resultado.zip").exists()
            || out.join("hablantes").join("revision.txt").exists()
            || out.join("diarizacion_info.txt").exists();
        if !completo {
            continue;
        }
        if !out.join("resultado.zip").exists() {
            let _ = comprimir(&out, &out.join("resultado.zip"));
        }
        let archivos = listar_salidas(&out);
        if archivos.is_empty() {
            continue;
        }
        let job_id = carpeta
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        let entrada = fs::read_dir(&carpeta)
            .ok()
            .and_then(|d| {
                d.flatten()
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .find(|n| n.starts_with("entrada."))
            });
        let mtime = carpeta
            .metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs_f64())
            .unwrap_or_else(now_ts);
        let estado = JobState {
            id: job_id,
            filename: entrada.unwrap_or_else(|| {
                carpeta
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_string()
            }),
            dir: carpeta.to_string_lossy().into_owned(),
            input_path: None,
            python: None,
            created_at: mtime,
            updated_at: now_ts(),
            status: "listo".to_string(),
            paso: "listo".to_string(),
            progreso: 100.0,
            mensaje: "Procesamiento completado (historico)".to_string(),
            eta_segundos: Some(0.0),
            options: crate::state::JobOptions {
                modelo: "?".to_string(),
                idioma: "?".to_string(),
                diarizar: true,
                offline: true,
                separado: true,
                reagrupar: true,
                n_hablantes: None,
                motor: "cpu".to_string(),
            },
            files: archivos,
            extra: {
                let mut m = serde_json::Map::new();
                m.insert("duracion".to_string(), Value::Null);
                m.insert("backend".to_string(), json!("cpu"));
                m
            },
        };
        let _ = crate::state::save_state_path(&carpeta.join("job.json"), &estado);
    }
}

struct Emisor {
    updater: Updater,
    last: Instant,
}

impl Emisor {
    fn new(job_id: &str) -> Self {
        Self {
            updater: Updater::new(job_id),
            last: Instant::now() - Duration::from_secs(10),
        }
    }

    fn emit<F: FnOnce(&mut JobState)>(&mut self, force: bool, f: F) {
        let ahora = Instant::now();
        if !force && ahora.duration_since(self.last).as_secs_f64() < 0.9 {
            return;
        }
        self.last = ahora;
        let ts = now_ts();
        self.updater.update(|s| {
            f(s);
            s.updated_at = ts;
        });
    }
}

fn set_paso(s: &mut JobState, paso: &str, progreso: f64, mensaje: &str) {
    s.set_field("paso", json!(paso));
    s.set_field("progreso", json!(progreso));
    s.set_field("mensaje", json!(mensaje));
}

fn transcribir(
    wav: &Path,
    base: &Path,
    modelo_path: &Path,
    idioma: &str,
    usar_gpu: bool,
    duracion: f64,
    motor_txt: &str,
    emisor: Arc<Mutex<Emisor>>,
    log_path: &Path,
) -> Result<(), String> {
    let mut reader = hound::WavReader::open(wav).map_err(|e| e.to_string())?;
    let spec = reader.spec();
    if spec.sample_rate != 16000 || spec.bits_per_sample != 16 {
        return Err("Se esperaba WAV PCM16 de 16 kHz.".to_string());
    }
    let samples: Vec<i16> = reader
        .samples::<i16>()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    let mut audio = vec![0.0f32; samples.len()];
    whisper_rs::convert_integer_to_float_audio(&samples, &mut audio)
        .map_err(|e| format!("convert audio: {e:?}"))?;
    if spec.channels > 1 {
        let mut mono = vec![0.0f32; audio.len() / spec.channels as usize];
        whisper_rs::convert_stereo_to_mono_audio(&audio, &mut mono)
            .map_err(|e| format!("convert mono: {e:?}"))?;
        audio = mono;
    }

    let mut ctx_params = WhisperContextParameters::default();
    ctx_params.use_gpu(usar_gpu);
    let ctx = WhisperContext::new_with_params(modelo_path, ctx_params)
    .map_err(|e| format!("No se pudo cargar el modelo {}: {e:?}", modelo_path.display()))?;
    let mut state = ctx
        .create_state()
        .map_err(|e| format!("No se pudo crear estado whisper: {e:?}"))?;

    let mut params = FullParams::new(SamplingStrategy::BeamSearch {
        beam_size: 5,
        patience: -1.0,
    });
    let hilos = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(10) as i32;
    params.set_n_threads(hilos);
    params.set_translate(false);
    params.set_no_context(true);
    params.set_language(if idioma == "auto" || idioma.is_empty() {
        None
    } else {
        Some(idioma)
    });
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);

    let em = emisor.clone();
    let msg = format!("Transcribiendo con {motor_txt}");
    let t_trans = Instant::now();
    params.set_progress_callback_safe(move |p: i32| {
        if duracion <= 0.0 {
            return;
        }
        let frac = (p as f64 / 100.0).clamp(0.0, 1.0);
        let progreso = 6.0 + frac * (85.0 - 6.0);
        let transcurrido = t_trans.elapsed().as_secs_f64();
        let eta = if frac > 0.02 && transcurrido > 1.0 {
            Some(transcurrido * (1.0 - frac) / frac)
        } else {
            None
        };
        if let Ok(mut e) = em.lock() {
            let m = msg.clone();
            e.emit(false, |s| {
                set_paso(s, "transcribiendo", progreso, &m);
                s.set_field("eta_segundos", json!(eta));
                s.set_field("audio_procesado", json!(frac * duracion));
                s.set_field("audio_total", json!(duracion));
            });
        }
    });
    let em_seg = emisor.clone();
    let msg_seg = format!("Transcribiendo con {motor_txt}");
    let t_seg = t_trans;
    params.set_segment_callback_safe(move |data: whisper_rs::SegmentCallbackData| {
        if duracion <= 0.0 {
            return;
        }
        let seg_end = data.end_timestamp as f64 / 100.0;
        let frac = (seg_end / duracion).clamp(0.0, 1.0);
        let progreso = 6.0 + frac * (85.0 - 6.0);
        let transcurrido = t_seg.elapsed().as_secs_f64();
        let eta = if frac > 0.02 && transcurrido > 1.0 {
            Some(transcurrido * (1.0 - frac) / frac)
        } else {
            None
        };
        if let Ok(mut e) = em_seg.lock() {
            let m = msg_seg.clone();
            e.emit(false, |s| {
                set_paso(s, "transcribiendo", progreso, &m);
                s.set_field("eta_segundos", json!(eta));
                s.set_field("audio_procesado", json!(frac * duracion));
                s.set_field("audio_total", json!(duracion));
            });
        }
    });

    state
        .full(params, &audio)
        .map_err(|e| format!("Error en whisper-rs: {e:?}"))?;

    let mut segmentos: Vec<(f64, f64, String)> = Vec::new();
    for seg in state.as_iter() {
        let texto = seg.to_str_lossy().map(|s| s.trim().to_string()).unwrap_or_default();
        let inicio = seg.start_timestamp() as f64 / 100.0;
        let fin = seg.end_timestamp() as f64 / 100.0;
        if !texto.is_empty() && fin > inicio {
            segmentos.push((inicio, fin, texto));
        }
    }

    let base_txt = base.to_string_lossy().into_owned();
    let mut srt = String::new();
    for (i, (inicio, fin, texto)) in segmentos.iter().enumerate() {
        srt.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            salidas::marca_srt(*inicio),
            salidas::marca_srt(*fin),
            texto
        ));
    }
    fs::write(format!("{base_txt}.srt"), srt).map_err(|e| e.to_string())?;
    let mut txt = String::new();
    for (_, _, texto) in &segmentos {
        txt.push_str(texto);
        txt.push('\n');
    }
    fs::write(format!("{base_txt}.txt"), txt).map_err(|e| e.to_string())?;
    let transcripcion: Vec<Value> = segmentos
        .iter()
        .map(|(inicio, fin, texto)| {
            json!({
                "offsets": {
                    "from": (inicio * 1000.0).round() as i64,
                    "to": (fin * 1000.0).round() as i64,
                },
                "text": format!(" {texto}"),
            })
        })
        .collect();
    let data = json!({"transcription": transcripcion});
    fs::write(
        format!("{base_txt}.json"),
        serde_json::to_string(&data).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    if let Ok(mut log) = fs::OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(
            log,
            "\n[whisper-rs] {} segmentos, modelo {}, backend {}",
            segmentos.len(),
            modelo_path.display(),
            if usar_gpu { "gpu" } else { "cpu" }
        );
    }
    Ok(())
}

fn normalizar_ids_rttm(path: &Path) {
    let Ok(texto) = fs::read_to_string(path) else { return };
    let lineas: Vec<&str> = texto.lines().collect();
    let mut ids: Vec<String> = Vec::new();
    for linea in &lineas {
        let p: Vec<&str> = linea.split_whitespace().collect();
        if p.len() >= 8 && p[0] == "SPEAKER" {
            ids.push(p[7].to_string());
        }
    }
    if ids.is_empty() {
        return;
    }
    let mut numeros = Vec::new();
    for sid in &ids {
        if let Some(rest) = sid.strip_prefix("speaker_") {
            if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(n) = rest.parse::<u32>() {
                    numeros.push(n);
                }
            }
        }
    }
    if numeros.is_empty() {
        return;
    }
    let max_n = *numeros.iter().max().unwrap_or(&0);
    let ancho = 2.max(max_n.to_string().len());
    let mut mapa: HashMap<String, String> = HashMap::new();
    let unicos: BTreeSet<String> = ids.iter().cloned().collect();
    for sid in unicos {
        if let Some(rest) = sid.strip_prefix("speaker_") {
            if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(n) = rest.parse::<u32>() {
                    mapa.insert(sid.clone(), format!("speaker_{n:0ancho$}"));
                }
            }
        }
    }
    if ids.iter().all(|sid| mapa.get(sid).map(|v| v == sid).unwrap_or(true)) {
        return;
    }
    let mut salida = Vec::with_capacity(lineas.len());
    for linea in lineas {
        let p: Vec<&str> = linea.split_whitespace().collect();
        if p.len() >= 8 && p[0] == "SPEAKER" {
            if let Some(nuevo) = mapa.get(p[7]) {
                let mut campos: Vec<String> = p.iter().map(|s| s.to_string()).collect();
                campos[7] = nuevo.clone();
                salida.push(campos.join(" "));
            } else {
                salida.push(linea.to_string());
            }
        } else {
            salida.push(linea.to_string());
        }
    }
    let _ = fs::write(path, salida.join("\n") + "\n");
}

pub fn process_job(job: &JobState, updater: &Updater) -> Result<(), String> {
    let job_dir = PathBuf::from(&job.dir);
    let entrada = job
        .input_path
        .as_ref()
        .map(PathBuf::from)
        .unwrap_or_else(|| job_dir.join("entrada"));
    let opciones = job.options.clone();
    let log_path = job_dir.join("pipeline.log");
    let out_dir = job_dir.join("out");
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let wav = job_dir.join("audio_16k.wav");

    let modelo = opciones.modelo.clone();
    let idioma = opciones.idioma.clone();
    let diarizar = opciones.diarizar;
    let offline = opciones.offline;
    let separado = opciones.separado;
    let reagrupar = opciones.reagrupar;
    let n_hablantes = opciones.n_hablantes.unwrap_or(0);
    let motor = opciones.motor.clone();

    let filename: String = if let Some(spec) = model_catalog::by_id(&modelo) {
        if spec.category != "transcription" {
            return Err(format!("Modelo no valido: {modelo}"));
        }
        spec.filename.to_string()
    } else if modelo.ends_with(".bin")
        && !modelo.ends_with(".partial")
        && !modelo.contains('/')
        && !modelo.contains('\\')
    {
        modelo.clone()
    } else {
        return Err(format!("Modelo no valido: {modelo}"));
    };
    if !idioma_valido(&idioma) {
        return Err(format!("Idioma no valido: {idioma}"));
    }
    let usar_gpu = match motor.as_str() {
        "gpu" => {
            if !gpu_disponible() {
                return Err("Se pidio GPU pero el entorno GPU no esta disponible.".to_string());
            }
            true
        }
        "auto" => gpu_disponible(),
        _ => false,
    };
    let settings = config::resolver(None);
    let whisper_models_dir = PathBuf::from(&settings.whisper_cpp_models_dir);
    let nemo_model = PathBuf::from(&settings.nemo_model);
    let wespeaker_model = PathBuf::from(&settings.wespeaker_model);

    let mut candidatos: Vec<String> = Vec::new();
    let forzar_f16 = std::env::var("TRANSCRIPTOR_GPU_F16").ok().as_deref() == Some("1");
    if usar_gpu && modelo == "large-v3" && !forzar_f16 {
        candidatos.push("ggml-large-v3-q5_0.bin".to_string());
    }
    candidatos.push(filename.clone());
    if modelo == "large-v3" {
        candidatos.push("ggml-large-v3-q5_0.bin".to_string());
    }
    let modelo_path = candidatos
        .iter()
        .map(|c| whisper_models_dir.join(c))
        .find(|p| p.is_file())
        .unwrap_or_else(|| whisper_models_dir.join(&filename));
    if !modelo_path.is_file() {
        return Err(format!(
            "No se encontro el modelo de Whisper: {} (configura la ruta en Ajustes o el directorio de modelos).",
            modelo_path.display()
        ));
    }

    let emisor = Arc::new(Mutex::new(Emisor::new(&job.id)));
    let t_inicio = now_ts();
    if let Ok(mut e) = emisor.lock() {
        e.emit(true, |s| {
            s.set_field("status", json!("procesando"));
            set_paso(s, "preparando", 1.0, "Preparando el trabajo");
            s.set_field("eta_segundos", Value::Null);
            s.set_field("started_at", json!(t_inicio));
        });
    }

    if let Ok(mut e) = emisor.lock() {
        e.emit(true, |s| {
            set_paso(
                s,
                "extrayendo_audio",
                2.0,
                "Extrayendo pista de audio a WAV 16 kHz mono",
            );
            s.set_field("eta_segundos", Value::Null);
        });
    }
    run_cmd(
        &[
            ffmpeg_bin().to_string_lossy().into_owned(),
            "-y".into(),
            "-i".into(),
            entrada.to_string_lossy().into_owned(),
            "-vn".into(),
            "-ac".into(),
            "1".into(),
            "-ar".into(),
            "16000".into(),
            "-c:a".into(),
            "pcm_s16le".into(),
            wav.to_string_lossy().into_owned(),
        ],
        &log_path,
        None,
        None,
    )?;

    let duracion = duracion_audio(&wav).or_else(|| {
        hound::WavReader::open(&wav)
            .ok()
            .map(|r| r.duration() as f64 / r.spec().sample_rate as f64)
    }).unwrap_or(0.0);

    let motor_txt = if usar_gpu {
        "GPU (whisper-rs)".to_string()
    } else {
        format!("CPU (whisper-rs, {modelo})")
    };
    if let Ok(mut e) = emisor.lock() {
        e.emit(true, |s| {
            set_paso(s, "transcribiendo", 6.0, &format!("Transcribiendo con {motor_txt}"));
            s.set_field("eta_segundos", Value::Null);
            s.set_field("duracion", json!(duracion));
            s.set_field("audio_total", json!(duracion));
            s.set_field("audio_procesado", json!(0.0));
            s.set_field("backend", json!(if usar_gpu { "gpu" } else { "cpu" }));
        });
    }
    let base = out_dir.join("transcripcion");
    transcribir(
        &wav,
        &base,
        &modelo_path,
        &idioma,
        usar_gpu,
        duracion,
        &motor_txt,
        emisor.clone(),
        &log_path,
    )?;
    let json_whisper = out_dir.join("transcripcion.json");
    if !json_whisper.exists() {
        return Err("La transcripcion no genero el archivo JSON esperado.".to_string());
    }
    if let Ok(mut e) = emisor.lock() {
        e.emit(true, |s| {
            s.set_field("progreso", json!(85.0));
            s.set_field("audio_procesado", json!(duracion));
            s.set_field("eta_segundos", Value::Null);
            s.set_field("mensaje", json!("Transcripcion completada"));
        });
    }

    let rttm_nemo = out_dir.join("hablantes_nemo.rttm");
    let rttm = out_dir.join("hablantes.rttm");
    let mut diarizacion_ok = false;
    let mut nota_diarizacion = String::new();

    if diarizar {
        let modo_offline = offline && duracion > 0.0 && duracion <= 330.0;
        let etiqueta_modo = if modo_offline { "offline" } else { "streaming" };
        let est_diar = (duracion * 0.05).max(10.0);
        if let Ok(mut e) = emisor.lock() {
            e.emit(true, |s| {
                set_paso(
                    s,
                    "diarizando",
                    85.0,
                    &format!("Identificando hablantes (NeMo-Speech, {etiqueta_modo})"),
                );
                s.set_field("eta_segundos", json!(est_diar + 15.0));
            });
        }
        let mut nemo_ok = false;
        if !nemo_model.is_file() {
            nota_diarizacion = format!(
                "Diarizacion omitida: Modelo de diarizacion no encontrado: {} (configura la ruta en Ajustes o el directorio de modelos).",
                nemo_model.display()
            );
        } else {
            let mut cmd = vec![
                nemo_bin().to_string_lossy().into_owned(),
                "diarize".into(),
                wav.to_string_lossy().into_owned(),
                "--model".into(),
                nemo_model.to_string_lossy().into_owned(),
                "--format".into(),
                "rttm".into(),
                "--output".into(),
                rttm_nemo.to_string_lossy().into_owned(),
            ];
            if modo_offline {
                cmd.push("--offline".into());
            }
            match run_cmd(&cmd, &log_path, None, None) {
                Ok(()) => {
                    if rttm_nemo.exists() {
                        nemo_ok = true;
                    } else {
                        nota_diarizacion = "Diarizacion omitida: NeMo no genero el RTTM esperado.".to_string();
                    }
                }
                Err(exc) => {
                    nota_diarizacion = format!("Diarizacion omitida: {exc}");
                }
            }
        }
        if nemo_ok {
            diarizacion_ok = true;
        } else if !nota_diarizacion.is_empty() {
            if let Ok(mut e) = emisor.lock() {
                e.emit(true, |s| {
                    s.set_field(
                        "mensaje",
                        json!("La diarizacion fallo; se continua solo con la transcripcion"),
                    );
                });
            }
        }
        if diarizacion_ok {
            if reagrupar {
                let n_seg = fs::read_to_string(&rttm_nemo)
                    .map(|t| t.lines().filter(|l| l.starts_with("SPEAKER")).count())
                    .unwrap_or(100);
                let msg_reg = format!(
                    "Reagrupando voces por embeddings (Wespeaker){}",
                    if n_hablantes >= 2 {
                        format!(", {n_hablantes} hablantes")
                    } else {
                        ", nº automatico".to_string()
                    }
                );
                if let Ok(mut e) = emisor.lock() {
                    e.emit(true, |s| {
                        set_paso(s, "diarizando", 87.0, &msg_reg);
                        s.set_field("eta_segundos", json!((n_seg as f64 * 0.08 + 10.0).max(15.0)));
                    });
                }
                let t_reg = Instant::now();
                let em = emisor.clone();
                let msg_cb = "Reagrupando voces por embeddings (Wespeaker)".to_string();
                let mut on_prog = move |hechos: usize, total: usize| {
                    let frac = if total > 0 { hechos as f64 / total as f64 } else { 0.0 };
                    let prog = 87.0 + frac * 5.0;
                    let transcurrido = t_reg.elapsed().as_secs_f64();
                    let eta = if frac > 0.03 {
                        Some(transcurrido * (1.0 - frac) / frac)
                    } else {
                        None
                    };
                    if let Ok(mut e) = em.lock() {
                        let m = msg_cb.clone();
                        e.emit(false, |s| {
                            set_paso(s, "diarizando", prog, &m);
                            s.set_field("eta_segundos", json!(eta));
                        });
                    }
                };
                match recluster::recluster(
                    &wav,
                    &rttm_nemo,
                    &rttm,
                    n_hablantes,
                    &wespeaker_model,
                    &mut on_prog,
                ) {
                    Ok(_) => {}
                    Err(exc) => {
                        let _ = fs::copy(&rttm_nemo, &rttm);
                        nota_diarizacion = format!(
                            "Reagrupacion omitida; se usa la salida de NeMo: {exc}"
                        );
                    }
                }
            } else {
                let _ = fs::copy(&rttm_nemo, &rttm);
            }
        }
        if let Ok(mut e) = emisor.lock() {
            e.emit(true, |s| {
                s.set_field("progreso", json!(93.0));
            });
        }
    }

    if diarizacion_ok {
        normalizar_ids_rttm(&rttm);
        if let Ok(mut e) = emisor.lock() {
            e.emit(true, |s| {
                set_paso(
                    s,
                    "uniendo",
                    93.0,
                    "Generando subtitulos y transcripcion por hablante",
                );
                s.set_field("eta_segundos", json!(10.0));
            });
        }
        let source = if usar_gpu {
            format!("Whisper whisper-rs {modelo} (GPU) + NeMo RTTM")
        } else {
            format!("Whisper whisper-rs {modelo} (CPU) + NeMo RTTM")
        };
        let resumen = salidas::generar(&json_whisper, &rttm, &out_dir, &source, separado, None)?;
        mover_internos(&job_dir, &out_dir);
        let mensaje_resumen = format!(
            "{} hablante(s), {} segmentos{}",
            resumen.hablantes,
            resumen.segmentos,
            if separado {
                format!(", {} SRT por hablante", resumen.archivos_por_hablante)
            } else {
                String::new()
            }
        );
        if let Ok(mut e) = emisor.lock() {
            e.emit(true, |s| {
                s.set_field("progreso", json!(97.0));
                s.set_field("mensaje", json!(mensaje_resumen));
            });
        }
    } else {
        if !diarizar {
            nota_diarizacion = "Diarizacion desactivada.".to_string();
        }
        let _ = fs::write(
            out_dir.join("diarizacion_info.txt"),
            format!("{nota_diarizacion}\n"),
        );
    }

    let hash_full = job
        .get("input_sha256")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let hash8 = job
        .get("input_hash")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let meta = json!({
        "filename": job.filename,
        "sha256": hash_full,
        "hash8": hash8,
        "job_id": job.id,
        "created_at": job.created_at,
        "backend": if usar_gpu { "gpu" } else { "cpu" },
        "modelo": modelo,
        "idioma": idioma,
        "duracion": duracion,
    });
    let _ = fs::write(
        out_dir.join("meta.json"),
        serde_json::to_string_pretty(&meta).unwrap_or_default(),
    );
    if let Ok(mut e) = emisor.lock() {
        e.emit(true, |s| {
            set_paso(s, "empaquetando", 97.0, "Empaquetando resultados");
            s.set_field("eta_segundos", json!(2.0));
        });
    }
    let zip_destino = out_dir.join("resultado.zip");
    if zip_destino.exists() {
        let _ = fs::remove_file(&zip_destino);
    }
    comprimir(&out_dir, &zip_destino)?;
    let resultado_dir = publicar_resultado(&out_dir, &job.filename)?;
    let archivos = listar_salidas(&out_dir);
    let fin = now_ts();
    if let Ok(mut e) = emisor.lock() {
        e.emit(true, |s| {
            s.set_field("status", json!("listo"));
            set_paso(s, "listo", 100.0, "Procesamiento completado");
            s.set_field("eta_segundos", json!(0.0));
            s.set_field("files", serde_json::to_value(&archivos).unwrap_or(json!([])));
            s.set_field("diarizacion", json!(diarizacion_ok));
            s.set_field("nota", json!(nota_diarizacion));
            s.set_field("duracion", json!(duracion));
            s.set_field("finalizado_at", json!(fin));
            s.set_field(
                "resultado_dir",
                json!(resultado_dir.to_string_lossy()),
            );
        });
    }
    let _ = updater;
    Ok(())
}
