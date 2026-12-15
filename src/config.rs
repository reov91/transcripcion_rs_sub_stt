use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

pub const CAMPOS: [&str; 6] = [
    "models_dir",
    "whisper_cpp_models_dir",
    "faster_whisper_model",
    "nemo_model",
    "wespeaker_model",
    "default_model",
];

const RELATIVOS: [(&str, &str); 4] = [
    ("whisper_cpp_models_dir", "whisper.cpp"),
    ("faster_whisper_model", "faster-whisper-large-v3"),
    ("nemo_model", "nemo/Nemotron-3-Diarization.q8_0.gguf"),
    ("wespeaker_model", "wespeaker"),
];

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Settings {
    #[serde(default)]
    pub models_dir: String,
    #[serde(default)]
    pub whisper_cpp_models_dir: String,
    #[serde(default)]
    pub faster_whisper_model: String,
    #[serde(default)]
    pub nemo_model: String,
    #[serde(default)]
    pub wespeaker_model: String,
    #[serde(default)]
    pub default_model: String,
}

pub fn web_root() -> PathBuf {
    if let Ok(v) = env::var("TRANSCRIPTOR_WEB_ROOT") {
        if !v.trim().is_empty() {
            return PathBuf::from(v);
        }
    }
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

pub fn job_root() -> PathBuf {
    match env::var("TRANSCRIPTOR_JOBS") {
        Ok(v) if !v.trim().is_empty() => PathBuf::from(v),
        _ => web_root().join("jobs"),
    }
}

pub fn output_root() -> PathBuf {
    match env::var("TRANSCRIPTOR_OUTPUT_DIR") {
        Ok(v) if !v.trim().is_empty() => expand_home(&v),
        _ => web_root().join("resultados"),
    }
}

pub fn settings_path() -> PathBuf {
    match env::var("TRANSCRIPTOR_SETTINGS") {
        Ok(v) if !v.trim().is_empty() => expand_home(&v),
        _ => web_root().join("config").join("settings.json"),
    }
}

fn expand_home(s: &str) -> PathBuf {
    if let Some(rest) = s.strip_prefix("~/") {
        if let Ok(home) = env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(s)
}

fn defaults() -> Settings {
    let env_dir = env::var("TRANSCRIPTOR_MODELS_DIR").ok().filter(|v| !v.trim().is_empty());
    let base = match env_dir {
        Some(v) => expand_home(&v),
        None => web_root().join("models"),
    };
    Settings {
        models_dir: base.to_string_lossy().into_owned(),
        ..Default::default()
    }
}

pub fn load_settings() -> Settings {
    let mut s = defaults();
    let p = settings_path();
    if let Ok(text) = fs::read_to_string(&p) {
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&text) {
            for k in CAMPOS {
                if let Some(Value::String(v)) = map.get(k) {
                    let v = v.trim().to_string();
                    match k {
                        "models_dir" => s.models_dir = v,
                        "whisper_cpp_models_dir" => s.whisper_cpp_models_dir = v,
                        "faster_whisper_model" => s.faster_whisper_model = v,
                        "nemo_model" => s.nemo_model = v,
                        "wespeaker_model" => s.wespeaker_model = v,
                        "default_model" => s.default_model = v,
                        _ => {}
                    }
                }
            }
        }
    }
    s
}

pub fn save_settings(cambios: &Map<String, Value>) -> Result<Settings, String> {
    let mut s = load_settings();
    for k in CAMPOS {
        if let Some(valor) = cambios.get(k) {
            let v = match valor {
                Value::Null => String::new(),
                Value::String(t) => t.trim().to_string(),
                _ => return Err(format!("El campo '{k}' debe ser texto.")),
            };
            if v.len() > 500 {
                return Err(format!("El campo '{k}' es demasiado largo."));
            }
            match k {
                "models_dir" => s.models_dir = v,
                "whisper_cpp_models_dir" => s.whisper_cpp_models_dir = v,
                "faster_whisper_model" => s.faster_whisper_model = v,
                "nemo_model" => s.nemo_model = v,
                "wespeaker_model" => s.wespeaker_model = v,
                "default_model" => s.default_model = v,
                _ => {}
            }
        }
    }
    let p = settings_path();
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = p.with_extension(format!(
        "{}.tmp",
        p.extension().and_then(|e| e.to_str()).unwrap_or("json")
    ));
    let text = serde_json::to_string_pretty(&s).map_err(|e| e.to_string())?;
    fs::write(&tmp, text).map_err(|e| e.to_string())?;
    fs::rename(&tmp, &p).map_err(|e| e.to_string())?;
    Ok(s)
}

pub fn resolver(settings: Option<&Settings>) -> Settings {
    let s = match settings {
        Some(s) => s.clone(),
        None => load_settings(),
    };
    let base_txt = if s.models_dir.trim().is_empty() {
        defaults().models_dir
    } else {
        s.models_dir.clone()
    };
    let base = expand_home(base_txt.trim());
    let mut out = Settings {
        models_dir: base.to_string_lossy().into_owned(),
        ..Default::default()
    };
    for (campo, rel) in RELATIVOS {
        let valor = match campo {
            "whisper_cpp_models_dir" => s.whisper_cpp_models_dir.trim(),
            "faster_whisper_model" => s.faster_whisper_model.trim(),
            "nemo_model" => s.nemo_model.trim(),
            "wespeaker_model" => s.wespeaker_model.trim(),
            _ => "",
        };
        let p = if valor.is_empty() {
            base.join(rel)
        } else {
            expand_home(valor)
        };
        match campo {
            "whisper_cpp_models_dir" => out.whisper_cpp_models_dir = p.to_string_lossy().into_owned(),
            "faster_whisper_model" => out.faster_whisper_model = p.to_string_lossy().into_owned(),
            "nemo_model" => out.nemo_model = p.to_string_lossy().into_owned(),
            "wespeaker_model" => out.wespeaker_model = p.to_string_lossy().into_owned(),
            _ => {}
        }
    }
    out
}

fn wespeaker_ok(path: &Path) -> bool {
    if path.is_dir() {
        return path.join("pytorch_model.bin").is_file()
            || path.join("speaker-embedding.onnx").is_file();
    }
    path.is_file()
        && matches!(
            path.file_name().and_then(|n| n.to_str()),
            Some("pytorch_model.bin") | Some("speaker-embedding.onnx")
        )
}

pub fn estado_modelos(settings: Option<&Settings>) -> Value {
    let p = resolver(settings);
    let wdir = PathBuf::from(&p.whisper_cpp_models_dir);
    let mut ggml: Vec<String> = Vec::new();
    if wdir.is_dir() {
        if let Ok(rd) = fs::read_dir(&wdir) {
            for ent in rd.flatten() {
                if let Some(name) = ent.file_name().to_str() {
                    if name.ends_with(".bin")
                        && !name.ends_with(".partial")
                        && !name.starts_with("for-tests")
                    {
                        ggml.push(name.to_string());
                    }
                }
            }
        }
    }
    ggml.sort();

    let fw = PathBuf::from(&p.faster_whisper_model);
    let fw_ok = fw.is_dir() && fw.join("model.bin").is_file() && fw.join("config.json").is_file();

    let nemo = PathBuf::from(&p.nemo_model);
    let nemo_ok = nemo.is_file() && nemo.metadata().map(|m| m.len() > 0).unwrap_or(false);
    let nemo_size = nemo.metadata().map(|m| m.len()).unwrap_or(0);

    let wesp = PathBuf::from(&p.wespeaker_model);
    let wesp_ok = wespeaker_ok(&wesp);
    let models_dir = PathBuf::from(&p.models_dir);

    json!({
        "models_dir": {"path": p.models_dir, "existe": models_dir.is_dir()},
        "whisper_cpp": {
            "path": p.whisper_cpp_models_dir,
            "existe": wdir.is_dir(),
            "modelos": ggml,
            "ok": !ggml.is_empty(),
        },
        "faster_whisper": {
            "path": p.faster_whisper_model,
            "existe": fw.is_dir(),
            "ok": fw_ok,
        },
        "nemo": {
            "path": p.nemo_model,
            "existe": nemo.is_file(),
            "ok": nemo_ok,
            "size": nemo_size,
        },
        "wespeaker": {
            "path": p.wespeaker_model,
            "existe": wesp.exists(),
            "ok": wesp_ok,
        },
        "ok": !ggml.is_empty() && nemo_ok && wesp_ok,
    })
}
