# rs_sub_stt

Transcriptor local de audio y video a texto y subtítulos con separación de hablantes, escrito en Rust y empaquetado en Docker.

El objetivo del proyecto es ofrecer una herramienta local, privada y fácil de levantar para convertir grabaciones en transcripciones y subtítulos utilizables, sin depender de servicios en la nube y sin obligar a incluir modelos pesados dentro del código o de la imagen.

## Qué hace

- Sube un audio o video desde una interfaz web local.
- Extrae el audio a WAV 16 kHz mono con `ffmpeg`.
- Transcribe con **Whisper** usando [`whisper-rs`](https://crates.io/crates/whisper-rs) y aceleración **CUDA**.
- Detecta turnos de hablantes con **NeMo-Speech** (`Nemotron-3-Diarization`).
- Reagrupa voces con embeddings **Wespeaker** en ONNX (`tract-onnx`) para manejar más de 8 hablantes o mejorar la separación.
- Cruza transcripción y hablantes para generar:
  - `subtitulos_con_hablantes.srt` y `.ass`
  - `transcripcion.txt`, `transcripcion.srt`, `transcripcion.json`
  - `transcripcion_con_hablantes.txt` y `.json`
  - un SRT por hablante en `hablantes/`
  - `resultado.zip`
  - `meta.json` con nombre original, SHA-256 y datos del trabajo
- Publica los resultados finales en `resultados/<nombre_video>__<timestamp>/`, conservando historial de ejecuciones.
- Permite renombrar hablantes y regenerar las salidas sin volver a procesar el audio.

## Gestión de modelos

Los modelos no se incluyen en el repositorio ni en la imagen Docker. Se administran desde **Ajustes → Modelos**:

- **Transcripción (Whisper ggml)**: `tiny`, `base`, `small`, `medium`, `large-v3-turbo`, `large-v3-q5_0` y `large-v3` (f16). Descarga directa desde el repositorio oficial `ggerganov/whisper.cpp` de Hugging Face.
- **Diarización**: NeMo `Nemotron-3-Diarization.q8_0.gguf`, descargable desde `nvidia/Nemotron-3-Diarization`.
- **Embeddings**: Wespeaker `speaker-embedding.onnx`, descargable desde `hbredin/wespeaker-voxceleb-resnet34-LM`.

También permite:

- importar un archivo local `.bin` (se valida que sea un modelo ggml compatible con Whisper);
- detectar modelos existentes en la carpeta de modelos, en el caché de Hugging Face y en rutas adicionales configuradas con `TRANSCRIPTOR_MODEL_SEARCH_PATHS`;
- buscar y filtrar modelos por nombre, archivo o ruta;
- marcar el modelo predeterminado de transcripción con **“Usándose”**;
- descargar los modelos auxiliares de diarización y embeddings desde la misma interfaz.

La diarización es independiente del modelo de transcripción elegido, pero el flujo necesita una transcripción para producir el resultado final. Si NeMo falta o falla, el trabajo continúa solo con transcripción; si Wespeaker falta o falla, se usa la salida de NeMo sin reagrupar.

## Requisitos

- Docker y Docker Compose.
- GPU NVIDIA con driver y NVIDIA Container Toolkit.
- Internet solo para construir la imagen (descarga de NeMo-Speech y dependencias de Rust) y para descargar modelos desde la web. El procesamiento y los archivos quedan en tu equipo.

La imagen actual se compila con CUDA para `sm_75` por defecto (GTX 1650). Para otra arquitectura:

```bash
CUDA_ARCH=86 docker compose up -d --build
```

## Inicio rápido

```bash
git clone https://github.com/reov91/transcripcion_rs_sub_stt.git
cd transcripcion_rs_sub_stt
docker compose up -d --build
```

Abre `http://127.0.0.1:8000`.

1. Ve a **Ajustes → Modelos**.
2. Descarga los modelos recomendados: un modelo Whisper (`large-v3-turbo` por defecto; `small` para CPU o poca VRAM; `large-v3-q5_0` para GPU de 4 GB), NeMo y Wespeaker.
3. Pulsa **Usar** en el modelo de transcripción que quieras dejar como predeterminado.
4. Ve a **Nueva transcripción**, sube un audio o video y procesa.

También puedes copiar modelos ya existentes en `models/whisper.cpp/` o importarlos desde la web.

## Volúmenes y persistencia

El archivo `docker-compose.yml` monta estas carpetas del host dentro del contenedor:

| Host | Contenedor | Uso |
| --- | --- | --- |
| `./models` | `/app/rs_sub_stt/models` | Modelos descargados/importados |
| `./jobs` | `/app/rs_sub_stt/jobs` | Estado y archivos de trabajos |
| `./resultados` | `/app/rs_sub_stt/resultados` | Resultados finales publicados |
| `./docker-data/config` | `/app/rs_sub_stt/config` | `settings.json` persistente |

Estas carpetas están en `.gitignore`; no se suben al repositorio.

## Variables de entorno

| Variable | Uso |
| --- | --- |
| `RS_SUB_STT_PORT` | Puerto local publicado (por defecto `8000`) |
| `MODELS_HOST_PATH` | Carpeta del host montada como modelos |
| `RESULTS_HOST_PATH` | Carpeta del host para resultados |
| `CUDA_ARCH` | Arquitectura CUDA de compilación (por defecto `75`) |
| `NEMO_VERSION` | Versión de NeMo-Speech descargada en el build (por defecto `0.3.0`) |
| `TRANSCRIPTOR_MODEL_SEARCH_PATHS` | Rutas separadas por `:` para buscar modelos existentes dentro del contenedor |
| `TRANSCRIPTOR_GPU_F16` | `1` fuerza `large-v3` f16 en GPU en vez de preferir `q5_0` |
| `MAX_UPLOAD_BYTES` | Tamaño máximo de subida (por defecto 5 GB) |

La configuración de rutas de modelos y el modelo predeterminado se guardan en `settings.json` desde la pestaña **Ajustes**.

## Estructura del proyecto

```text
Cargo.toml / Cargo.lock       Proyecto Rust
src/                          Servidor axum, worker, pipeline, catálogo de modelos
templates/ static/            Interfaz web
config/settings.json          Configuración por defecto
Dockerfile                    Build multi-stage Rust+CUDA y runtime distroless
docker-compose.yml            Servicio, puertos, volúmenes y GPU
LICENSE                       Licencia MIT
```

## Tecnología

- **Rust** (`axum`, `tokio`, `serde`)
- **whisper-rs** (whisper.cpp + CUDA) para transcripción
- **NeMo-Speech.cpp** para diarización
- **tract-onnx** para embeddings Wespeaker y clustering en Rust
- `ffmpeg` estático para audio
- Runtime Docker **distroless** (Debian 12, sin shell ni paquetes innecesarios)

## Licencia

MIT. Ver [`LICENSE`](LICENSE).
