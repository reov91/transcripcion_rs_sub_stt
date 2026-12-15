use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};

fn default_true() -> bool {
    true
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct JobOptions {
    #[serde(default = "default_modelo")]
    pub modelo: String,
    #[serde(default = "default_idioma")]
    pub idioma: String,
    #[serde(default = "default_true")]
    pub diarizar: bool,
    #[serde(default = "default_true")]
    pub offline: bool,
    #[serde(default = "default_true")]
    pub separado: bool,
    #[serde(default = "default_true")]
    pub reagrupar: bool,
    #[serde(default)]
    pub n_hablantes: Option<i64>,
    #[serde(default = "default_motor")]
    pub motor: String,
}

fn default_modelo() -> String {
    "large-v3".to_string()
}
fn default_idioma() -> String {
    "auto".to_string()
}
fn default_motor() -> String {
    "auto".to_string()
}

impl Default for JobOptions {
    fn default() -> Self {
        Self {
            modelo: default_modelo(),
            idioma: default_idioma(),
            diarizar: true,
            offline: true,
            separado: true,
            reagrupar: true,
            n_hablantes: None,
            motor: default_motor(),
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct FileEntry {
    pub name: String,
    pub size: u64,
    pub kind: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct JobState {
    pub id: String,
    pub filename: String,
    pub dir: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python: Option<String>,
    pub created_at: f64,
    pub updated_at: f64,
    pub status: String,
    pub paso: String,
    pub progreso: f64,
    pub mensaje: String,
    pub eta_segundos: Option<f64>,
    #[serde(default)]
    pub options: JobOptions,
    #[serde(default)]
    pub files: Vec<FileEntry>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl JobState {
    pub fn set_field(&mut self, key: &str, val: Value) {
        match key {
            "id" => self.id = val.as_str().unwrap_or_default().to_string(),
            "filename" => self.filename = val.as_str().unwrap_or_default().to_string(),
            "dir" => self.dir = val.as_str().unwrap_or_default().to_string(),
            "input_path" => {
                self.input_path = val.as_str().filter(|s| !s.is_empty()).map(|s| s.to_string())
            }
            "python" => {
                self.python = val.as_str().filter(|s| !s.is_empty()).map(|s| s.to_string())
            }
            "created_at" => self.created_at = val.as_f64().unwrap_or(0.0),
            "updated_at" => self.updated_at = val.as_f64().unwrap_or(0.0),
            "status" => self.status = val.as_str().unwrap_or_default().to_string(),
            "paso" => self.paso = val.as_str().unwrap_or_default().to_string(),
            "progreso" => self.progreso = val.as_f64().unwrap_or(0.0),
            "mensaje" => self.mensaje = val.as_str().unwrap_or_default().to_string(),
            "eta_segundos" => self.eta_segundos = val.as_f64(),
            "files" => {
                self.files = serde_json::from_value(val).unwrap_or_default();
            }
            "options" => {
                self.options = serde_json::from_value(val).unwrap_or_default();
            }
            _ => {
                self.extra.insert(key.to_string(), val);
            }
        }
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.extra.get(key)
    }

    pub fn set_extra(&mut self, key: &str, val: Value) {
        self.extra.insert(key.to_string(), val);
    }

    pub fn publico(&self) -> Value {
        let started_at = self
            .extra
            .get("started_at")
            .or_else(|| self.extra.get("iniciado_at"))
            .cloned()
            .unwrap_or(Value::Null);
        let opt = |k: &str| self.extra.get(k).cloned().unwrap_or(Value::Null);
        json!({
            "id": self.id,
            "status": self.status,
            "paso": self.paso,
            "progreso": self.progreso,
            "mensaje": self.mensaje,
            "eta_segundos": self.eta_segundos,
            "filename": self.filename,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": started_at,
            "files": self.files,
            "error": opt("error"),
            "diarizacion": opt("diarizacion"),
            "nota": self.extra.get("nota").cloned().unwrap_or_else(|| json!("")),
            "duracion": opt("duracion"),
            "audio_procesado": opt("audio_procesado"),
            "audio_total": opt("audio_total"),
            "backend": opt("backend"),
            "options": self.options,
        })
    }
}

pub fn now_ts() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn job_dir(job_id: &str) -> PathBuf {
    crate::config::job_root().join(job_id)
}

pub fn job_json_path(job_id: &str) -> PathBuf {
    job_dir(job_id).join("job.json")
}

pub fn read_state_path(path: &Path) -> Option<JobState> {
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

pub fn read_state(job_id: &str) -> Option<JobState> {
    read_state_path(&job_json_path(job_id))
}

pub fn save_state_path(path: &Path, estado: &JobState) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let text = serde_json::to_string(estado)?;
    fs::write(&tmp, text)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

#[derive(Clone)]
pub struct Updater {
    pub path: PathBuf,
}

impl Updater {
    pub fn new(job_id: &str) -> Self {
        Self {
            path: job_json_path(job_id),
        }
    }

    pub fn update<F: FnOnce(&mut JobState)>(&self, f: F) {
        if let Some(mut estado) = read_state_path(&self.path) {
            f(&mut estado);
            let _ = save_state_path(&self.path, &estado);
        }
    }
}

pub fn nuevo_job_id() -> String {
    unsafe {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as libc::time_t)
            .unwrap_or(0);
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&now, &mut tm);
        let rnd: u32 = rand::random();
        format!(
            "{:04}{:02}{:02}-{:02}{:02}{:02}-{:06x}",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec,
            rnd & 0x00ff_ffff
        )
    }
}
