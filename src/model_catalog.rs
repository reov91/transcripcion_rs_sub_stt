use crate::config;
use crate::state::now_ts;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

pub struct CatalogModel {
    pub id: &'static str,
    pub name: &'static str,
    pub category: &'static str,
    pub filename: &'static str,
    pub size: u64,
    pub description: &'static str,
    pub recommended: bool,
    pub url: &'static str,
}

const WHISPER_HOST: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/";

pub const CATALOG: &[CatalogModel] = &[
    CatalogModel {
        id: "tiny",
        name: "Whisper tiny",
        category: "transcription",
        filename: "ggml-tiny.bin",
        size: 77_691_713,
        description: "Ultra liviano (~78 MB). Rápido en CPU; menor precisión.",
        recommended: false,
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
    },
    CatalogModel {
        id: "base",
        name: "Whisper base",
        category: "transcription",
        filename: "ggml-base.bin",
        size: 147_951_465,
        description: "Liviano (~148 MB). Buen equilibrio para CPU básica.",
        recommended: false,
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
    },
    CatalogModel {
        id: "small",
        name: "Whisper small",
        category: "transcription",
        filename: "ggml-small.bin",
        size: 487_601_967,
        description: "Recomendado para CPU o GPU con poca VRAM (~488 MB).",
        recommended: true,
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
    },
    CatalogModel {
        id: "medium",
        name: "Whisper medium",
        category: "transcription",
        filename: "ggml-medium.bin",
        size: 1_533_763_059,
        description: "Más preciso que small (~1.5 GB).",
        recommended: false,
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin",
    },
    CatalogModel {
        id: "large-v3-turbo",
        name: "Whisper large-v3-turbo",
        category: "transcription",
        filename: "ggml-large-v3-turbo.bin",
        size: 1_624_555_275,
        description: "Recomendado en GPU: muy buena precisión y rápido (~1.6 GB).",
        recommended: true,
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin",
    },
    CatalogModel {
        id: "large-v3-q5_0",
        name: "Whisper large-v3 (q5_0)",
        category: "transcription",
        filename: "ggml-large-v3-q5_0.bin",
        size: 1_081_140_203,
        description: "Recomendado para GPU de 4 GB: máxima calidad cuantizada (~1.1 GB).",
        recommended: true,
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-q5_0.bin",
    },
    CatalogModel {
        id: "large-v3",
        name: "Whisper large-v3 (f16)",
        category: "transcription",
        filename: "ggml-large-v3.bin",
        size: 3_095_033_483,
        description: "Máxima calidad sin cuantizar (~3.1 GB). Requiere GPU con ≥6 GB.",
        recommended: false,
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin",
    },
    CatalogModel {
        id: "nemo",
        name: "NeMo Nemotron-3 Diarization (q8_0)",
        category: "diarization",
        filename: "Nemotron-3-Diarization.q8_0.gguf",
        size: 107_012_128,
        description: "Modelo de diarización de hablantes requerido por NeMo-Speech (~107 MB).",
        recommended: true,
        url: "https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/main/Nemotron-3-Diarization.q8_0.gguf",
    },
    CatalogModel {
        id: "wespeaker",
        name: "Wespeaker VoxCeleb ResNet34 (ONNX)",
        category: "embeddings",
        filename: "speaker-embedding.onnx",
        size: 26_530_309,
        description: "Embeddings de voz para reagrupar hablantes cuando NeMo no alcanza (~26 MB).",
        recommended: true,
        url: "https://huggingface.co/hbredin/wespeaker-voxceleb-resnet34-LM/resolve/main/speaker-embedding.onnx",
    },
];

static DESCARGAS: OnceLock<Mutex<HashMap<String, Value>>> = OnceLock::new();

fn descargas() -> &'static Mutex<HashMap<String, Value>> {
    DESCARGAS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn catalog() -> &'static [CatalogModel] {
    CATALOG
}

pub fn by_id(id: &str) -> Option<&'static CatalogModel> {
    CATALOG.iter().find(|m| m.id == id)
}

pub fn whisper_dir() -> PathBuf {
    PathBuf::from(config::resolver(None).whisper_cpp_models_dir)
}

pub fn models_base_dir() -> PathBuf {
    PathBuf::from(config::resolver(None).models_dir)
}

pub fn installed_path(spec: &CatalogModel) -> PathBuf {
    let s = config::resolver(None);
    match spec.category {
        "diarization" => PathBuf::from(&s.nemo_model),
        "embeddings" => {
            let p = PathBuf::from(&s.wespeaker_model);
            if p.is_dir() || !p.to_string_lossy().ends_with(".onnx") {
                p.join(spec.filename)
            } else {
                p
            }
        }
        _ => PathBuf::from(&s.whisper_cpp_models_dir).join(spec.filename),
    }
}

fn magic_format(path: &Path) -> Option<&'static str> {
    let mut f = fs::File::open(path).ok()?;
    let mut buf = [0u8; 4];
    f.read_exact(&mut buf).ok()?;
    if buf == [0x6c, 0x6d, 0x67, 0x67] {
        Some("ggml")
    } else if &buf == b"GGUF" {
        Some("gguf")
    } else {
        None
    }
}

fn es_modelo_whisper_local(name: &str) -> bool {
    name.ends_with(".bin")
        && !name.ends_with(".partial")
        && !name.starts_with("for-tests")
}

fn aux_installed_paths() -> Vec<PathBuf> {
    let s = config::resolver(None);
    vec![PathBuf::from(&s.nemo_model), installed_path(&by_id("wespeaker").unwrap())]
}

fn search_roots() -> Vec<PathBuf> {
    let mut roots = vec![models_base_dir(), whisper_dir()];
    if let Ok(extra) = std::env::var("TRANSCRIPTOR_MODEL_SEARCH_PATHS") {
        for p in extra.split(':') {
            let p = p.trim();
            if !p.is_empty() {
                roots.push(PathBuf::from(p));
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let hf = PathBuf::from(home).join(".cache").join("huggingface").join("hub");
        if hf.is_dir() {
            roots.push(hf);
        }
    }
    let mut vistos = HashSet::new();
    roots
        .into_iter()
        .filter(|p| p.is_dir() && vistos.insert(p.clone()))
        .collect()
}

fn escanear_dirs(root: &Path, depth: usize, out: &mut Vec<PathBuf>, limite: usize) {
    if out.len() >= limite || depth > 8 {
        return;
    }
    let Ok(rd) = fs::read_dir(root) else { return };
    for ent in rd.flatten() {
        if out.len() >= limite {
            return;
        }
        let p = ent.path();
        let Ok(meta) = fs::metadata(&p) else { continue };
        if meta.is_dir() {
            let name = ent.file_name().to_string_lossy().to_string();
            if matches!(name.as_str(), ".git" | "target" | "jobs" | "resultados" | "node_modules") {
                continue;
            }
            escanear_dirs(&p, depth + 1, out, limite);
        } else if meta.is_file() {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if name.ends_with(".bin") || name.ends_with(".gguf") {
                    out.push(p);
                }
            }
        }
    }
}

fn encontrar_existentes(modelos_paths: &HashSet<PathBuf>) -> Vec<Value> {
    let whisper = whisper_dir();
    let aux: HashSet<PathBuf> = aux_installed_paths()
        .into_iter()
        .filter_map(|p| p.canonicalize().ok())
        .collect();
    let mut roots = search_roots();
    roots.sort();
    let mut archivos = Vec::new();
    for root in &roots {
        escanear_dirs(root, 0, &mut archivos, 300);
    }
    let mut found = Vec::new();
    let mut vistos = HashSet::new();
    for p in archivos {
        let Ok(canon) = p.canonicalize() else { continue };
        if !vistos.insert(canon.clone()) {
            continue;
        }
        if canon.starts_with(whisper.canonicalize().unwrap_or_else(|_| whisper.clone())) {
            continue;
        }
        if aux.contains(&canon) {
            continue;
        }
        if let Some(known) = modelos_paths.get(&canon) {
            let _ = known;
            continue;
        }
        let Some(fmt) = magic_format(&canon) else { continue };
        let size = fs::metadata(&canon).map(|m| m.len()).unwrap_or(0);
        let filename = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("modelo")
            .to_string();
        found.push(json!({
            "path": canon.to_string_lossy(),
            "filename": filename,
            "size": size,
            "format": fmt,
            "compatible": fmt == "ggml",
            "category": if fmt == "ggml" { "transcription" } else { "other" },
            "source": canon.parent().map(|x| x.to_string_lossy().to_string()).unwrap_or_default(),
        }));
        if found.len() >= 100 {
            break;
        }
    }
    found.sort_by(|a, b| {
        a.get("filename")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .cmp(b.get("filename").and_then(|v| v.as_str()).unwrap_or(""))
    });
    found
}

pub fn listado() -> Value {
    let dir = whisper_dir();
    let mut files: Vec<(String, u64)> = Vec::new();
    if let Ok(rd) = fs::read_dir(&dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if let Some(name) = ent.file_name().to_str() {
                if p.is_file() && es_modelo_whisper_local(name) && magic_format(&p) == Some("ggml") {
                    let size = ent.metadata().map(|m| m.len()).unwrap_or(0);
                    files.push((name.to_string(), size));
                }
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut models: Vec<Value> = Vec::new();
    let mut conocidos: HashSet<String> = HashSet::new();
    let mut rutas_conocidas: HashSet<PathBuf> = HashSet::new();
    for spec in CATALOG {
        let path = installed_path(spec);
        let installed = path.is_file();
        if installed {
            if let Ok(c) = path.canonicalize() {
                rutas_conocidas.insert(c);
            }
        }
        if spec.category == "transcription" {
            conocidos.insert(spec.filename.to_string());
            if let Ok(c) = dir.join(spec.filename).canonicalize() {
                rutas_conocidas.insert(c);
            }
        }
        models.push(json!({
            "id": spec.id,
            "name": spec.name,
            "category": spec.category,
            "filename": spec.filename,
            "size": spec.size,
            "description": spec.description,
            "recommended": spec.recommended,
            "installed": installed,
            "local": false,
            "path": path.to_string_lossy(),
        }));
    }
    for (name, size) in files {
        if conocidos.contains(&name) {
            continue;
        }
        let id = name.clone();
        let stem = name
            .trim_start_matches("ggml-")
            .trim_end_matches(".bin");
        let path = dir.join(&name);
        if let Ok(c) = path.canonicalize() {
            rutas_conocidas.insert(c);
        }
        models.push(json!({
            "id": id,
            "name": format!("Local · {stem}"),
            "category": "transcription",
            "filename": name,
            "size": size,
            "description": "Modelo ggml de Whisper existente en la carpeta local.",
            "recommended": false,
            "installed": true,
            "local": true,
            "path": path.to_string_lossy(),
        }));
    }
    let found = encontrar_existentes(&rutas_conocidas);
    let dl: Vec<Value> = descargas()
        .lock()
        .ok()
        .map(|m| m.values().cloned().collect())
        .unwrap_or_default();
    let roots: Vec<String> = search_roots()
        .into_iter()
        .map(|p| p.to_string_lossy().to_string())
        .collect();
    json!({
        "models": models,
        "found": found,
        "downloads": dl,
        "models_dir": dir.to_string_lossy(),
        "search_paths": roots,
        "default_model": config::load_settings().default_model,
    })
}

fn set_descarga(id: &str, valor: Value) {
    if let Ok(mut map) = descargas().lock() {
        map.insert(id.to_string(), valor);
    }
}

pub fn start_download(id: &str) -> Result<Value, (u16, String)> {
    let Some(spec) = by_id(id) else {
        return Err((400, format!("Modelo desconocido: {id}")));
    };
    let destino = installed_path(spec);
    if destino.is_file() {
        return Ok(json!({
            "id": spec.id,
            "filename": spec.filename,
            "state": "listo",
            "bytes": spec.size,
            "total": spec.size,
        }));
    }
    let Some(dir) = destino.parent().map(|p| p.to_path_buf()) else {
        return Err((500, "Ruta de destino invalida.".to_string()));
    };
    fs::create_dir_all(&dir).map_err(|e| (500, format!("No se pudo crear carpeta de modelos: {e}")))?;
    {
        let Ok(mut map) = descargas().lock() else {
            return Err((500, "No se pudo bloquear estado de descargas.".to_string()));
        };
        if let Some(actual) = map.get(id) {
            if actual.get("state").and_then(|v| v.as_str()) == Some("descargando") {
                return Ok(actual.clone());
            }
        }
        map.insert(
            id.to_string(),
            json!({
                "id": spec.id,
                "name": spec.name,
                "category": spec.category,
                "filename": spec.filename,
                "state": "descargando",
                "bytes": 0,
                "total": spec.size,
                "error": Value::Null,
                "updated_at": now_ts(),
            }),
        );
    }

    let id_owned = spec.id.to_string();
    let name = spec.name.to_string();
    let category = spec.category.to_string();
    let filename = spec.filename.to_string();
    let expected = spec.size;
    let url = spec.url.to_string();
    let partial = dir.join(format!("{filename}.partial"));
    tokio::spawn(async move {
        let res = async {
            let client = reqwest::Client::builder()
                .user_agent("rs_sub_stt/0.1")
                .redirect(reqwest::redirect::Policy::limited(10))
                .build()
                .map_err(|e| format!("HTTP client: {e}"))?;
            let mut resp = client
                .get(&url)
                .send()
                .await
                .map_err(|e| format!("No se pudo conectar: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("El servidor respondio HTTP {}", resp.status()));
            }
            let mut file = tokio::fs::File::create(&partial)
                .await
                .map_err(|e| format!("No se pudo crear archivo: {e}"))?;
            let mut bytes: u64 = 0;
            let mut ultimo_aviso = std::time::Instant::now() - std::time::Duration::from_secs(2);
            loop {
                let chunk = resp
                    .chunk()
                    .await
                    .map_err(|e| format!("Error durante la descarga: {e}"))?;
                let Some(chunk) = chunk else { break };
                tokio::io::AsyncWriteExt::write_all(&mut file, &chunk)
                    .await
                    .map_err(|e| format!("Error escribiendo modelo: {e}"))?;
                bytes += chunk.len() as u64;
                if bytes > expected && expected > 0 {
                    return Err(format!(
                        "El archivo recibido supera el tamano esperado ({bytes} > {expected})."
                    ));
                }
                if ultimo_aviso.elapsed().as_secs_f64() >= 0.4 || bytes == expected {
                    ultimo_aviso = std::time::Instant::now();
                    set_descarga(
                        &id_owned,
                        json!({
                            "id": id_owned,
                            "name": name,
                            "category": category,
                            "filename": filename,
                            "state": "descargando",
                            "bytes": bytes,
                            "total": expected,
                            "error": Value::Null,
                            "updated_at": now_ts(),
                        }),
                    );
                }
            }
            tokio::io::AsyncWriteExt::flush(&mut file)
                .await
                .map_err(|e| e.to_string())?;
            drop(file);
            if expected > 0 && bytes != expected {
                return Err(format!("Descarga incompleta: {bytes} de {expected} bytes."));
            }
            tokio::fs::rename(&partial, &destino)
                .await
                .map_err(|e| format!("No se pudo guardar el modelo: {e}"))?;
            Ok::<u64, String>(bytes)
        }
        .await;

        match res {
            Ok(bytes) => set_descarga(
                &id_owned,
                json!({
                    "id": id_owned,
                    "name": name,
                    "category": category,
                    "filename": filename,
                    "state": "listo",
                    "bytes": bytes,
                    "total": expected,
                    "error": Value::Null,
                    "updated_at": now_ts(),
                }),
            ),
            Err(err) => {
                let _ = tokio::fs::remove_file(&partial).await;
                set_descarga(
                    &id_owned,
                    json!({
                        "id": id_owned,
                        "name": name,
                        "category": category,
                        "filename": filename,
                        "state": "error",
                        "bytes": 0,
                        "total": expected,
                        "error": err,
                        "updated_at": now_ts(),
                    }),
                );
            }
        }
    });

    Ok(json!({
        "id": spec.id,
        "name": spec.name,
        "category": spec.category,
        "filename": spec.filename,
        "state": "descargando",
        "bytes": 0,
        "total": spec.size,
    }))
}

pub fn safe_local_filename(name: &str) -> String {
    let base = name.rsplit('/').next().unwrap_or(name);
    let base = base.rsplit('\\').next().unwrap_or(base);
    let mut out: String = base
        .chars()
        .map(|c| if c.is_control() || c == '\0' { '_' } else { c })
        .collect();
    out = out.trim().to_string();
    if out.is_empty() {
        out = "modelo.bin".to_string();
    }
    if !out.ends_with(".bin") {
        out.push_str(".bin");
    }
    out
}

pub fn resolve_local_model(id: &str) -> Option<PathBuf> {
    let dir = whisper_dir();
    if let Some(spec) = by_id(id) {
        if spec.category != "transcription" {
            return None;
        }
        let p = dir.join(spec.filename);
        if p.is_file() {
            return Some(p);
        }
        return None;
    }
    if id.ends_with(".bin")
        && !id.ends_with(".partial")
        && !id.contains('/')
        && !id.contains('\\')
        && id != "."
        && id != ".."
    {
        let p = dir.join(id);
        if p.is_file() && magic_format(&p) == Some("ggml") {
            return Some(p);
        }
    }
    None
}

pub fn search_roots_public() -> Vec<PathBuf> {
    search_roots()
}

pub fn adopt_found(path_str: &str) -> Result<Value, (u16, String)> {
    let p = PathBuf::from(path_str);
    if !p.is_file() {
        return Err((404, "Archivo no encontrado.".to_string()));
    }
    let canon = p.canonicalize().map_err(|e| (400, e.to_string()))?;
    let permitido = search_roots_public().iter().any(|root| {
        root.canonicalize()
            .map(|r| canon.starts_with(&r))
            .unwrap_or(false)
    });
    if !permitido {
        return Err((400, "La ruta no esta dentro de las carpetas de busqueda.".to_string()));
    }
    if magic_format(&canon) != Some("ggml") {
        return Err((
            400,
            "Solo se pueden agregar modelos ggml compatibles con Whisper.".to_string(),
        ));
    }
    let filename = safe_local_filename(
        canon.file_name().and_then(|n| n.to_str()).unwrap_or("modelo.bin"),
    );
    let dest_dir = whisper_dir();
    fs::create_dir_all(&dest_dir).map_err(|e| (500, e.to_string()))?;
    let dest = dest_dir.join(&filename);
    if dest.exists() {
        return Err((409, format!("Ya existe un modelo con ese nombre: {filename}")));
    }
    if fs::hard_link(&canon, &dest).is_err() {
        fs::copy(&canon, &dest).map_err(|e| (500, format!("No se pudo copiar modelo: {e}")))?;
    }
    let size = fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
    Ok(json!({
        "ok": true,
        "id": filename,
        "name": format!("Local · {}", filename.trim_start_matches("ggml-").trim_end_matches(".bin")),
        "filename": filename,
        "size": size,
    }))
}
