use crate::pipeline;
use crate::state::{job_json_path, now_ts, read_state_path, save_state_path, JobState};
use fs2::FileExt;
use std::fs::OpenOptions;
use std::io::Write;
use serde_json::{json, Value};

pub fn run(job_id: &str) -> i32 {
    let job_json = job_json_path(job_id);
    if !job_json.exists() {
        eprintln!("no existe {}", job_json.display());
        return 2;
    }
    let Some(mut estado) = read_state_path(&job_json) else {
        eprintln!("job.json invalido");
        return 2;
    };
    estado.set_field("pid", json!(unsafe { libc::getpid() } as i64));
    estado.set_field("dir", json!(crate::state::job_dir(job_id).to_string_lossy()));
    estado.updated_at = now_ts();
    let _ = save_state_path(&job_json, &estado);

    let job_root = crate::config::job_root();
    let _ = std::fs::create_dir_all(&job_root);
    let lock_path = job_root.join(".queue.lock");
    let lock = match OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
    {
        Ok(f) => f,
        Err(e) => {
            eprintln!("no se pudo abrir lock: {e}");
            return 1;
        }
    };
    if let Err(e) = FileExt::lock_exclusive(&lock) {
        eprintln!("no se pudo bloquear cola: {e}");
        return 1;
    }

    let estado = match read_state_path(&job_json) {
        Some(s) => s,
        None => return 0,
    };
    if estado.status == "listo" || estado.status == "error" {
        let _ = FileExt::unlock(&lock);
        return 0;
    }
    let mut estado = estado;
    let t = now_ts();
    estado.set_field("status", json!("procesando"));
    estado.set_field("paso", json!("iniciando"));
    estado.set_field("iniciado_at", json!(t));
    estado.updated_at = t;
    let _ = save_state_path(&job_json, &estado);

    let updater = crate::state::Updater::new(job_id);
    let resultado = pipeline::process_job(&estado, &updater);
    let code = match resultado {
        Ok(()) => 0,
        Err(exc) => {
            let log_path = crate::state::job_dir(job_id).join("pipeline.log");
            if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&log_path) {
                let _ = writeln!(f, "\nERROR: {exc}\n");
            }
            updater.update(|actual| {
                actual.set_field("status", json!("error"));
                actual.set_field("paso", json!("error"));
                actual.set_field("mensaje", json!(exc));
                actual.set_field("error", json!(exc));
                actual.set_field("eta_segundos", Value::Null);
            });
            1
        }
    };
    let _ = FileExt::unlock(&lock);
    code
}

pub fn _unused(_: &JobState) {}
