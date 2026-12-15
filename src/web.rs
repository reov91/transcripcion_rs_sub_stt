use crate::config;
use crate::pipeline;
use crate::salidas;
use crate::state::{
    job_dir, job_json_path, now_ts, nuevo_job_id, read_state, save_state_path, JobOptions, JobState,
};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Multipart, Path as AxPath};
use axum::http::{header, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use tokio::io::AsyncWriteExt;
use tokio_util::io::ReaderStream;
use tower_http::services::ServeDir;

fn err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({"error": msg.into()}))).into_response()
}

fn json_response(v: Value) -> Response {
    Json(v).into_response()
}

fn max_upload() -> usize {
    std::env::var("MAX_UPLOAD_BYTES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(5 * 1024 * 1024 * 1024)
}

fn pid_vivo(pid: i64) -> bool {
    if pid <= 0 {
        return false;
    }
    if let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) {
        if let Some(rest) = stat.rsplit_once(')').map(|(_, r)| r.trim()) {
            if rest.starts_with('Z') {
                return false;
            }
        }
    }
    let r = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if r == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

fn reconciliar(mut estado: JobState) -> JobState {
    if estado.status != "listo" && estado.status != "error" {
        let pid = estado.get("pid").and_then(|v| v.as_i64());
        let hay_pid = pid.is_some();
        if let Some(pid) = pid {
            if !pid_vivo(pid) {
                let t = now_ts();
                estado.set_field("status", json!("error"));
                estado.set_field("paso", json!("error"));
                estado.set_field(
                    "mensaje",
                    json!("El proceso se interrumpio (reinicio o cierre inesperado)."),
                );
                estado.set_field(
                    "error",
                    json!("Proceso trabajador no encontrado."),
                );
                estado.set_field("eta_segundos", Value::Null);
                estado.updated_at = t;
                let _ = save_state_path(&job_json_path(&estado.id), &estado);
            }
        } else if !hay_pid && now_ts() - estado.updated_at > 120.0 {
            let t = now_ts();
            estado.set_field("status", json!("error"));
            estado.set_field("paso", json!("error"));
            estado.set_field("mensaje", json!("El trabajo no arranco."));
            estado.set_field("error", json!("Proceso trabajador no encontrado."));
            estado.set_field("eta_segundos", Value::Null);
            estado.updated_at = t;
            let _ = save_state_path(&job_json_path(&estado.id), &estado);
        }
    }
    estado
}

fn todos_los_jobs() -> Vec<JobState> {
    let root = config::job_root();
    let mut jobs = Vec::new();
    if let Ok(rd) = fs::read_dir(&root) {
        for ent in rd.flatten() {
            let carpeta = ent.path();
            if !carpeta.is_dir() || !carpeta.join("job.json").exists() {
                continue;
            }
            let id = ent.file_name().to_string_lossy().into_owned();
            if let Some(estado) = read_state(&id) {
                jobs.push(reconciliar(estado));
            }
        }
    }
    jobs.sort_by(|a, b| {
        b.created_at
            .partial_cmp(&a.created_at)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    jobs
}

async fn index() -> Response {
    let path = config::web_root().join("templates").join("index.html");
    let template = match fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, format!("template: {e}")),
    };
    let modelos: Vec<&str> = crate::model_catalog::catalog()
        .iter()
        .filter(|m| m.category == "transcription")
        .map(|m| m.id)
        .collect();
    let mut idiomas: Vec<&str> = pipeline::IDIOMAS
        .iter()
        .copied()
        .filter(|i| *i != "auto")
        .collect();
    idiomas.sort_unstable();
    let env = minijinja::Environment::new();
    match env.render_str(
        &template,
        minijinja::context! {
            modelos => modelos,
            idiomas => idiomas,
        },
    ) {
        Ok(html) => Html(html).into_response(),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, format!("template: {e}")),
    }
}

async fn health() -> Response {
    json_response(pipeline::verificar_entorno())
}

async fn listar_modelos() -> Response {
    json_response(crate::model_catalog::listado())
}

async fn descargar_modelo(Json(body): Json<Value>) -> Response {
    let Some(id) = body.get("id").and_then(|v| v.as_str()) else {
        return err(StatusCode::BAD_REQUEST, "Falta el campo 'id'.");
    };
    match crate::model_catalog::start_download(id) {
        Ok(v) => json_response(v),
        Err((code, msg)) => err(
            StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST),
            msg,
        ),
    }
}

async fn adoptar_modelo(Json(body): Json<Value>) -> Response {
    let Some(path) = body.get("path").and_then(|v| v.as_str()) else {
        return err(StatusCode::BAD_REQUEST, "Falta el campo 'path'.");
    };
    match crate::model_catalog::adopt_found(path) {
        Ok(v) => json_response(v),
        Err((code, msg)) => err(
            StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST),
            msg,
        ),
    }
}

async fn importar_modelo_local(mut multipart: Multipart) -> Response {
    let dir = crate::model_catalog::whisper_dir();
    if let Err(e) = tokio::fs::create_dir_all(&dir).await {
        return err(StatusCode::INTERNAL_SERVER_ERROR, format!("carpeta modelos: {e}"));
    }
    let tmp_name = format!(".import-{}.partial", nuevo_job_id());
    let tmp_path = dir.join(&tmp_name);
    let mut nombre_final: Option<String> = None;
    let mut cabecera: Vec<u8> = Vec::new();
    let mut archivo_creado = false;

    loop {
        let field = match multipart.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => {
                let _ = tokio::fs::remove_file(&tmp_path).await;
                return err(StatusCode::BAD_REQUEST, format!("multipart: {e}"));
            }
        };
        let name = field.name().unwrap_or("").to_string();
        if name != "file" {
            let _ = field.bytes().await;
            continue;
        }
        let file_name = field.file_name().unwrap_or("").to_string();
        if file_name.is_empty() {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            return err(StatusCode::BAD_REQUEST, "Nombre de archivo vacio.");
        }
        nombre_final = Some(crate::model_catalog::safe_local_filename(&file_name));
        let mut archivo = match tokio::fs::File::create(&tmp_path).await {
            Ok(f) => f,
            Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, format!("archivo: {e}")),
        };
        archivo_creado = true;
        let mut field = field;
        let mut total: usize = 0;
        loop {
            match field.chunk().await {
                Ok(Some(chunk)) => {
                    total += chunk.len();
                    if total > max_upload() {
                        drop(archivo);
                        let _ = tokio::fs::remove_file(&tmp_path).await;
                        return err(
                            StatusCode::PAYLOAD_TOO_LARGE,
                            "El archivo supera el limite permitido.",
                        );
                    }
                    if cabecera.len() < 4 {
                        let need = 4 - cabecera.len();
                        let take = need.min(chunk.len());
                        cabecera.extend_from_slice(&chunk[..take]);
                    }
                    if let Err(e) = archivo.write_all(&chunk).await {
                        drop(archivo);
                        let _ = tokio::fs::remove_file(&tmp_path).await;
                        return err(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("Error escribiendo modelo: {e}"),
                        );
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    drop(archivo);
                    let _ = tokio::fs::remove_file(&tmp_path).await;
                    return err(StatusCode::BAD_REQUEST, format!("Error leyendo archivo: {e}"));
                }
            }
        }
        let _ = archivo.flush().await;
    }
    if !archivo_creado {
        return err(StatusCode::BAD_REQUEST, "Falta el archivo (campo 'file').");
    }
    if cabecera.as_slice() != [0x6c, 0x6d, 0x67, 0x67] {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        let extra = if cabecera.as_slice() == b"GGUF" {
            " (GGUF no es compatible con el motor Whisper whisper.cpp; se requiere un .bin ggml)"
        } else {
            ""
        };
        return err(
            StatusCode::BAD_REQUEST,
            format!("El archivo no es un modelo ggml de Whisper compatible{extra}."),
        );
    }
    let nombre = nombre_final.unwrap_or_else(|| "modelo.bin".to_string());
    let destino = dir.join(&nombre);
    if destino.exists() {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        return err(
            StatusCode::CONFLICT,
            format!("Ya existe un modelo con ese nombre: {nombre}"),
        );
    }
    if let Err(e) = tokio::fs::rename(&tmp_path, &destino).await {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        return err(StatusCode::INTERNAL_SERVER_ERROR, format!("No se pudo guardar: {e}"));
    }
    let size = fs::metadata(&destino).map(|m| m.len()).unwrap_or(0);
    json_response(json!({"ok": true, "id": nombre, "filename": nombre, "size": size}))
}

fn settings_payload(settings: &config::Settings) -> Value {
    let effective = config::resolver(Some(settings));
    json!({
        "settings": settings,
        "effective": {
            "models_dir": effective.models_dir,
            "whisper_cpp_models_dir": effective.whisper_cpp_models_dir,
            "faster_whisper_model": effective.faster_whisper_model,
            "nemo_model": effective.nemo_model,
            "wespeaker_model": effective.wespeaker_model,
        },
        "status": config::estado_modelos(Some(settings)),
        "settings_path": config::settings_path().to_string_lossy(),
    })
}

async fn obtener_settings() -> Response {
    let s = config::load_settings();
    json_response(settings_payload(&s))
}

async fn guardar_settings(Json(body): Json<Value>) -> Response {
    let Some(obj) = body.as_object() else {
        return err(
            StatusCode::BAD_REQUEST,
            "Se esperaba un objeto JSON con la configuracion.",
        );
    };
    match config::save_settings(obj) {
        Ok(s) => json_response(settings_payload(&s)),
        Err(e) => err(StatusCode::BAD_REQUEST, e),
    }
}

async fn listar_jobs() -> Response {
    let jobs: Vec<Value> = todos_los_jobs().iter().map(|j| j.publico()).collect();
    json_response(Value::Array(jobs))
}

fn parse_bool_form(v: Option<&String>, default: bool) -> bool {
    match v {
        None => default,
        Some(s) => !matches!(s.as_str(), "0" | "false" | "no" | ""),
    }
}

async fn crear_job(mut multipart: Multipart) -> Response {
    let job_id = nuevo_job_id();
    let jdir = job_dir(&job_id);
    let mut filename: Option<String> = None;
    let mut entrada_path: Option<PathBuf> = None;
    let mut input_sha256: Option<String> = None;
    let mut campos: HashMap<String, String> = HashMap::new();
    let mut error_subida: Option<Response> = None;

    loop {
        let field = match multipart.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => {
                error_subida = Some(err(StatusCode::BAD_REQUEST, format!("multipart: {e}")));
                break;
            }
        };
        let name = field.name().unwrap_or("").to_string();
        if name == "file" {
            let file_name = field.file_name().unwrap_or("").to_string();
            if file_name.is_empty() {
                error_subida = Some(err(StatusCode::BAD_REQUEST, "Nombre de archivo vacio."));
                break;
            }
            let nombre = file_name
                .rsplit('/')
                .next()
                .unwrap_or(&file_name)
                .to_string();
            let extension = Path::new(&nombre)
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| format!(".{}", e.to_lowercase()))
                .unwrap_or_default();
            if !extension.is_empty() && !pipeline::extension_permitida(&extension) {
                error_subida = Some(err(
                    StatusCode::BAD_REQUEST,
                    format!("Extension no admitida: {extension}"),
                ));
                break;
            }
            if let Err(e) = tokio::fs::create_dir_all(&jdir).await {
                error_subida = Some(err(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("No se pudo crear job dir: {e}"),
                ));
                break;
            }
            let destino = jdir.join(format!("entrada{extension}"));
            let mut archivo = match tokio::fs::File::create(&destino).await {
                Ok(f) => f,
                Err(e) => {
                    error_subida = Some(err(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("No se pudo crear archivo: {e}"),
                    ));
                    break;
                }
            };
            let mut field = field;
            let mut total: usize = 0;
            let mut fallo = None;
            let mut hasher = Sha256::new();
            loop {
                match field.chunk().await {
                    Ok(Some(chunk)) => {
                        total += chunk.len();
                        if total > max_upload() {
                            fallo = Some("El archivo supera el limite permitido.".to_string());
                            break;
                        }
                        hasher.update(&chunk);
                        if let Err(e) = archivo.write_all(&chunk).await {
                            fallo = Some(format!("Error escribiendo archivo: {e}"));
                            break;
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        fallo = Some(format!("Error leyendo archivo: {e}"));
                        break;
                    }
                }
            }
            if let Some(msg) = fallo {
                let code = if msg.contains("limite") {
                    StatusCode::PAYLOAD_TOO_LARGE
                } else {
                    StatusCode::BAD_REQUEST
                };
                error_subida = Some(err(code, msg));
                break;
            }
            let _ = archivo.flush().await;
            input_sha256 = Some(format!("{:x}", hasher.finalize()));
            filename = Some(nombre);
            entrada_path = Some(destino);
        } else {
            match field.text().await {
                Ok(t) => {
                    campos.insert(name, t);
                }
                Err(e) => {
                    error_subida = Some(err(
                        StatusCode::BAD_REQUEST,
                        format!("Error leyendo campo {name}: {e}"),
                    ));
                    break;
                }
            }
        }
    }

    if let Some(resp) = error_subida {
        let _ = fs::remove_dir_all(&jdir);
        return resp;
    }
    let Some(nombre) = filename else {
        return err(StatusCode::BAD_REQUEST, "Falta el archivo (campo 'file').");
    };
    let Some(entrada) = entrada_path else {
        return err(StatusCode::BAD_REQUEST, "Falta el archivo (campo 'file').");
    };

    let modelo = campos
        .get("modelo")
        .cloned()
        .unwrap_or_else(|| "large-v3".to_string());
    let idioma = campos
        .get("idioma")
        .cloned()
        .unwrap_or_else(|| "auto".to_string());
    let mut motor = campos
        .get("motor")
        .cloned()
        .unwrap_or_else(|| "auto".to_string());
    let diarizar = parse_bool_form(campos.get("diarizar"), true);
    let offline = parse_bool_form(campos.get("offline"), true);
    let separado = parse_bool_form(campos.get("separado"), true);
    let reagrupar = parse_bool_form(campos.get("reagrupar"), true);

    let mut n_hablantes: Option<i64> = None;
    if let Some(raw) = campos.get("n_hablantes") {
        let raw = raw.trim();
        if !raw.is_empty() {
            match raw.parse::<i64>() {
                Ok(n) if (2..=64).contains(&n) => n_hablantes = Some(n),
                Ok(_) => {
                    let _ = fs::remove_dir_all(&jdir);
                    return err(
                        StatusCode::BAD_REQUEST,
                        "El numero de hablantes debe estar entre 2 y 64.",
                    );
                }
                Err(_) => {
                    let _ = fs::remove_dir_all(&jdir);
                    return err(
                        StatusCode::BAD_REQUEST,
                        "El numero de hablantes debe ser un entero.",
                    );
                }
            }
        }
    }
    if !pipeline::modelo_valido(&modelo) {
        let _ = fs::remove_dir_all(&jdir);
        return err(StatusCode::BAD_REQUEST, format!("Modelo no valido: {modelo}"));
    }
    if !pipeline::idioma_valido(&idioma) {
        let _ = fs::remove_dir_all(&jdir);
        return err(StatusCode::BAD_REQUEST, format!("Idioma no valido: {idioma}"));
    }
    if !matches!(motor.as_str(), "auto" | "gpu" | "cpu") {
        let _ = fs::remove_dir_all(&jdir);
        return err(StatusCode::BAD_REQUEST, format!("Motor no valido: {motor}"));
    }
    if motor == "auto" {
        motor = if pipeline::gpu_disponible() {
            "gpu".to_string()
        } else {
            "cpu".to_string()
        };
    }
    let _ = fs::create_dir_all(&jdir);
    let t = now_ts();
    let hash_full = input_sha256.unwrap_or_default();
    let hash8: String = hash_full.chars().take(8).collect();
    let mut extra = serde_json::Map::new();
    extra.insert("input_sha256".to_string(), json!(hash_full));
    extra.insert("input_hash".to_string(), json!(hash8));
    let estado = JobState {
        id: job_id.clone(),
        filename: nombre,
        dir: jdir.to_string_lossy().into_owned(),
        input_path: Some(entrada.to_string_lossy().into_owned()),
        python: None,
        created_at: t,
        updated_at: t,
        status: "en_cola".to_string(),
        paso: "en_cola".to_string(),
        progreso: 0.0,
        mensaje: "En cola de procesamiento".to_string(),
        eta_segundos: None,
        options: JobOptions {
            modelo,
            idioma,
            diarizar,
            offline,
            separado,
            reagrupar,
            n_hablantes,
            motor,
        },
        files: Vec::new(),
        extra,
    };
    if let Err(e) = save_state_path(&job_json_path(&job_id), &estado) {
        let _ = fs::remove_dir_all(&jdir);
        return err(StatusCode::INTERNAL_SERVER_ERROR, format!("job.json: {e}"));
    }
    let exe = match std::env::current_exe() {
        Ok(e) => e,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, format!("exe: {e}")),
    };
    let out_path = jdir.join("worker.out");
    let out_file = match fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&out_path)
    {
        Ok(f) => f,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, format!("worker.out: {e}")),
    };
    let out_file2 = match out_file.try_clone() {
        Ok(f) => f,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, format!("worker.out: {e}")),
    };
    let mut cmd = Command::new(exe);
    cmd.arg("worker")
        .arg(&job_id)
        .current_dir(config::web_root())
        .stdin(Stdio::null())
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::from(out_file2));
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    match cmd.spawn() {
        Ok(mut child) => {
            let pid = child.id() as i64;
            std::thread::spawn(move || {
                let _ = child.wait();
            });
            let mut estado = read_state(&job_id).unwrap_or(estado);
            estado.set_field("pid", json!(pid));
            estado.updated_at = now_ts();
            let _ = save_state_path(&job_json_path(&job_id), &estado);
            (StatusCode::ACCEPTED, Json(estado.publico())).into_response()
        }
        Err(e) => {
            let updater = crate::state::Updater::new(&job_id);
            let msg = format!("No se pudo lanzar worker: {e}");
            updater.update(|s| {
                s.set_field("status", json!("error"));
                s.set_field("paso", json!("error"));
                s.set_field("mensaje", json!(msg));
                s.set_field("error", json!(msg));
            });
            err(StatusCode::INTERNAL_SERVER_ERROR, msg)
        }
    }
}

async fn estado_job(AxPath(job_id): AxPath<String>) -> Response {
    let Some(estado) = read_state(&job_id) else {
        return err(StatusCode::NOT_FOUND, "Job no encontrado.");
    };
    json_response(reconciliar(estado).publico())
}

fn hablantes_detectados(job_path: &Path, out_dir: &Path) -> Vec<String> {
    let internal = job_path.join(".internal").join("hablantes.rttm");
    let rttm = if internal.is_file() {
        internal
    } else {
        out_dir.join("hablantes.rttm")
    };
    let Ok(text) = fs::read_to_string(rttm) else {
        return Vec::new();
    };
    let mut ids: Vec<String> = Vec::new();
    for linea in text.lines() {
        let campos: Vec<&str> = linea.split_whitespace().collect();
        if campos.len() >= 8 && campos[0] == "SPEAKER" {
            let sid = campos[7].to_string();
            if !ids.contains(&sid) {
                ids.push(sid);
            }
        }
    }
    ids.sort();
    ids
}

async fn listar_hablantes(AxPath(job_id): AxPath<String>) -> Response {
    if read_state(&job_id).is_none() {
        return err(StatusCode::NOT_FOUND, "Job no encontrado.");
    }
    let out = job_dir(&job_id).join("out");
    let combined = out.join("transcripcion_con_hablantes.json");
    if !combined.exists() {
        return json_response(json!([]));
    }
    let Ok(text) = fs::read_to_string(&combined) else {
        return json_response(json!([]));
    };
    let Ok(data) = serde_json::from_str::<Value>(&text) else {
        return json_response(json!([]));
    };
    let mut conteo: HashMap<String, i64> = HashMap::new();
    let mut duracion: HashMap<String, f64> = HashMap::new();
    let mut nombres: HashMap<String, String> = HashMap::new();
    if let Some(segs) = data.get("segments").and_then(|v| v.as_array()) {
        for seg in segs {
            let Some(sid) = seg.get("speaker_id").and_then(|v| v.as_str()) else {
                continue;
            };
            if sid.is_empty() {
                continue;
            }
            *conteo.entry(sid.to_string()).or_insert(0) += 1;
            let start = seg.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let end = seg.get("end").and_then(|v| v.as_f64()).unwrap_or(0.0);
            *duracion.entry(sid.to_string()).or_insert(0.0) += (end - start).max(0.0);
            let nombre = seg
                .get("speaker")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .unwrap_or(sid);
            nombres.insert(sid.to_string(), nombre.to_string());
        }
    }
    let mut filas: Vec<(String, i64, f64)> = conteo
        .into_iter()
        .map(|(sid, n)| {
            let d = duracion.get(&sid).copied().unwrap_or(0.0);
            (sid, n, d)
        })
        .collect();
    filas.sort_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let out_json: Vec<Value> = filas
        .into_iter()
        .map(|(sid, n, d)| {
            let name = nombres.get(&sid).cloned().unwrap_or_else(|| sid.clone());
            json!({
                "id": sid,
                "name": name,
                "segmentos": n,
                "duracion": (d * 10.0).round() / 10.0,
            })
        })
        .collect();
    json_response(Value::Array(out_json))
}

async fn renombrar_hablantes(
    AxPath(job_id): AxPath<String>,
    body: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Some(mut estado) = read_state(&job_id) else {
        return err(StatusCode::NOT_FOUND, "Job no encontrado.");
    };
    if estado.status != "listo" {
        return err(
            StatusCode::BAD_REQUEST,
            "Solo se pueden renombrar trabajos finalizados.",
        );
    }
    let body = match body {
        Ok(Json(v)) => v,
        Err(_) => Value::Null,
    };
    let Some(mapping_val) = body.get("mapping").and_then(|v| v.as_object()) else {
        return err(StatusCode::BAD_REQUEST, "Falta el campo 'mapping'.");
    };
    let jdir = job_dir(&job_id);
    let out = jdir.join("out");
    let json_whisper = out.join("transcripcion.json");
    let internal = jdir.join(".internal");
    let rttm = if internal.join("hablantes.rttm").is_file() {
        internal.join("hablantes.rttm")
    } else {
        out.join("hablantes.rttm")
    };
    if !json_whisper.exists() || !rttm.exists() {
        return err(
            StatusCode::BAD_REQUEST,
            "El trabajo no tiene resultados con hablantes.",
        );
    }
    let ids = hablantes_detectados(&jdir, &out);
    let mut mapping: BTreeMap<String, String> = BTreeMap::new();
    for sid in &ids {
        let valor = mapping_val.get(sid).cloned().unwrap_or_else(|| json!(sid));
        let s = match valor {
            Value::String(s) => s,
            Value::Null => sid.clone(),
            other => other.to_string(),
        };
        let mut v: String = s.trim().chars().take(60).collect();
        if v.is_empty() {
            v = sid.clone();
        }
        mapping.insert(sid.clone(), v);
    }
    let mut source = "Whisper + NeMo RTTM".to_string();
    let combined = out.join("transcripcion_con_hablantes.json");
    if let Ok(text) = fs::read_to_string(&combined) {
        if let Ok(v) = serde_json::from_str::<Value>(&text) {
            if let Some(s) = v.get("source").and_then(|v| v.as_str()) {
                if !s.is_empty() {
                    source = s.to_string();
                }
            }
        }
    }
    let separado = estado.options.separado;
    if let Err(e) = salidas::generar(
        &json_whisper,
        &rttm,
        &out,
        &source,
        separado,
        Some(&mapping),
    ) {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    pipeline::mover_internos(&jdir, &out);
    let _ = fs::write(
        jdir.join("speaker_mapping.json"),
        serde_json::to_string(&mapping).unwrap_or_default(),
    );
    let zip_destino = out.join("resultado.zip");
    if zip_destino.exists() {
        let _ = fs::remove_file(&zip_destino);
    }
    if let Err(e) = pipeline::comprimir(&out, &zip_destino) {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    let archivos = pipeline::listar_salidas(&out);
    let destino_existente = estado
        .get("resultado_dir")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let resultado_dir = match destino_existente {
        Some(p) => {
            if let Err(e) = pipeline::sincronizar_resultado(&out, &p) {
                return err(StatusCode::INTERNAL_SERVER_ERROR, e);
            }
            p
        }
        None => match pipeline::publicar_resultado(&out, &estado.filename) {
            Ok(p) => p,
            Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
        },
    };
    estado.set_field("files", serde_json::to_value(&archivos).unwrap_or(json!([])));
    estado.set_field(
        "resultado_dir",
        json!(resultado_dir.to_string_lossy()),
    );
    estado.set_field(
        "speaker_mapping",
        serde_json::to_value(&mapping).unwrap_or(json!({})),
    );
    estado.updated_at = now_ts();
    let _ = save_state_path(&job_json_path(&job_id), &estado);
    json_response(json!({"ok": true, "mapping": mapping, "job": estado.publico()}))
}

fn archivo_seguro(job_id: &str, relpath: &str) -> Result<PathBuf, Response> {
    let out_dir = job_dir(job_id).join("out");
    let Ok(out_canon) = out_dir.canonicalize() else {
        return Err(err(StatusCode::NOT_FOUND, "No encontrado."));
    };
    let destino = out_dir.join(relpath);
    let Ok(dest_canon) = destino.canonicalize() else {
        return Err(err(StatusCode::NOT_FOUND, "No encontrado."));
    };
    if !dest_canon.starts_with(&out_canon) || !dest_canon.is_file() {
        return Err(err(StatusCode::NOT_FOUND, "No encontrado."));
    }
    Ok(dest_canon)
}

fn content_type(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase()
        .as_str()
    {
        "srt" | "txt" | "rttm" | "ass" | "md" => "text/plain; charset=utf-8",
        "json" => "application/json",
        "zip" => "application/zip",
        "wav" => "audio/wav",
        _ => "application/octet-stream",
    }
}

fn download_name_for(path: &Path, name: &str) -> String {
    let _ = path;
    name.replace('"', "_")
}

async fn enviar_archivo(path: &Path, download_name: &str) -> Response {
    let file = match tokio::fs::File::open(path).await {
        Ok(f) => f,
        Err(_) => return err(StatusCode::NOT_FOUND, "No encontrado."),
    };
    let stream = ReaderStream::new(file);
    let ct = content_type(path);
    let disp = format!(
        "attachment; filename=\"{}\"",
        download_name_for(path, download_name)
    );
    match Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, ct)
        .header(header::CONTENT_DISPOSITION, disp)
        .body(Body::from_stream(stream))
    {
        Ok(r) => r,
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn descargar_archivo(AxPath((job_id, relpath)): AxPath<(String, String)>) -> Response {
    if read_state(&job_id).is_none() {
        return err(StatusCode::NOT_FOUND, "Job no encontrado.");
    }
    match archivo_seguro(&job_id, &relpath) {
        Ok(destino) => {
            let name = Path::new(&relpath)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("archivo")
                .to_string();
            enviar_archivo(&destino, &name).await
        }
        Err(r) => r,
    }
}

async fn descargar_zip(AxPath(job_id): AxPath<String>) -> Response {
    let Some(estado) = read_state(&job_id) else {
        return err(StatusCode::NOT_FOUND, "Job no encontrado.");
    };
    match archivo_seguro(&job_id, "resultado.zip") {
        Ok(destino) => {
            let stem = Path::new(&estado.filename)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("transcripcion");
            let name = format!("{stem}_transcripcion.zip");
            enviar_archivo(&destino, &name).await
        }
        Err(r) => r,
    }
}

pub async fn serve() -> anyhow::Result<()> {
    let job_root = config::job_root();
    fs::create_dir_all(&job_root)?;
    pipeline::adoptar_legacy();
    let web_root = config::web_root();
    let static_dir = web_root.join("static");
    let max = max_upload();
    let app = Router::new()
        .route("/", get(index))
        .route("/api/health", get(health))
        .route("/api/models", get(listar_modelos))
        .route("/api/models/download", post(descargar_modelo))
        .route("/api/models/import", post(importar_modelo_local))
        .route("/api/models/adopt", post(adoptar_modelo))
        .route("/api/settings", get(obtener_settings).post(guardar_settings))
        .route("/api/jobs", get(listar_jobs).post(crear_job))
        .route("/api/jobs/{id}", get(estado_job))
        .route("/api/jobs/{id}/speakers", get(listar_hablantes))
        .route("/api/jobs/{id}/renombrar", post(renombrar_hablantes))
        .route("/api/jobs/{id}/files/{*relpath}", get(descargar_archivo))
        .route("/api/jobs/{id}/zip", get(descargar_zip))
        .nest_service("/static", ServeDir::new(static_dir))
        .layer(DefaultBodyLimit::max(max));
    let host = std::env::var("HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let port = std::env::var("PORT")
        .ok()
        .and_then(|v| v.parse::<u16>().ok())
        .unwrap_or(8000);
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("rs_sub_stt web en http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

