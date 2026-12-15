const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const ORDEN_PASOS = ["extrayendo_audio", "transcribiendo", "diarizando", "uniendo", "empaquetando"];
const TERMINALES = ["listo", "error"];

const state = {
  job: null,
  previewFile: null,
  resultadoJobId: null,
  modelosData: null,
  modelosTimer: null,
  hayDescargas: false,
};

let vistaToken = 0;
let pollTimeout = null;

// ---------------------------------------------------------------------------
// Utilidades
// ---------------------------------------------------------------------------
const fmtTamano = (bytes) => {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
};

const fmtDuracion = (seg) => {
  if (seg == null) return "";
  seg = Math.round(seg);
  if (seg < 60) return `${seg} s`;
  const h = Math.floor(seg / 3600);
  const m = Math.floor((seg % 3600) / 60);
  const s = seg % 60;
  if (h > 0) return `${h} h ${m} min`;
  return `${m} min ${s.toString().padStart(2, "0")} s`;
};

const fmtHMS = (seg) => {
  if (seg == null) return "--:--";
  seg = Math.max(0, Math.round(seg));
  const h = Math.floor(seg / 3600);
  const m = Math.floor((seg % 3600) / 60);
  const s = seg % 60;
  const mm = m.toString().padStart(2, "0");
  const ss = s.toString().padStart(2, "0");
  return h > 0 ? `${h}:${mm}:${ss}` : `${m}:${ss}`;
};

const fmtFecha = (ts) => {
  if (!ts) return "";
  return new Date(ts * 1000).toLocaleString();
};

const escapeHtml = (s) => String(s == null ? "" : s)
  .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
  .replace(/"/g, "&quot;").replace(/'/g, "&#39;");

const iconoArchivo = (nombre) => {
  const n = nombre.toLowerCase();
  if (n.endsWith(".zip")) return "🗜";
  if (n.endsWith(".srt")) return "💬";
  if (n.endsWith(".txt")) return "📄";
  if (n.endsWith(".json")) return "{}";
  if (n.endsWith(".rttm")) return "🎙";
  if (n.endsWith(".ass")) return "🎨";
  return "📄";
};

const fileUrl = (jobId, name) =>
  `/api/jobs/${jobId}/files/${encodeURIComponent(name).replace(/%2F/g, "/")}`;

const esActivo = (job) => job && !TERMINALES.includes(job.status);

async function fetchJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}


const rankArchivo = (name) => {
  const orden = [
    "subtitulos_con_hablantes.srt",
    "transcripcion_con_hablantes.txt",
    "transcripcion_con_hablantes.json",
    "subtitulos_con_hablantes.ass",
    "revision.txt",
    "transcripcion.srt",
    "transcripcion.txt",
    "transcripcion.json",
  ];
  const i = orden.indexOf(name);
  if (i >= 0) return i;
  if (name.startsWith("hablantes/")) return 100;
  return 50;
};

// ---------------------------------------------------------------------------
// Entorno
// ---------------------------------------------------------------------------
async function comprobarEntorno() {
  const pill = $("#estado-entorno");
  try {
    const d = await fetchJSON("/api/health");
    const faltan = [];
    if (!d.ffmpeg.existe) faltan.push("ffmpeg");
    if (!d.whisper_cli.existe) faltan.push("whisper-cli");
    if (!d.nemo_speech.existe) faltan.push("nemo-speech");
    if (!d.separador.existe) faltan.push("separador integrado");
    const gpu = !!(d.gpu && d.gpu.disponible);
    const modelosOk = !d.modelos || d.modelos.ok !== false;
    if (faltan.length === 0 && modelosOk) {
      pill.textContent = gpu ? "GPU · modelos OK" : "CPU · modelos OK";
      pill.className = "pastilla pastilla-ok";
    } else if (faltan.length > 0) {
      pill.textContent = `Faltan: ${faltan.join(", ")}`;
      pill.className = "pastilla pastilla-error";
    } else {
      pill.textContent = "Modelos incompletos (Ajustes)";
      pill.className = "pastilla pastilla-error";
    }
    $("#motor-nota").textContent = gpu
      ? "GPU detectada (whisper-rs CUDA)."
      : "GPU no disponible; se usará CPU.";
  } catch (e) {
    pill.textContent = "Sin conexión";
    pill.className = "pastilla pastilla-error";
  }
}

// ---------------------------------------------------------------------------
// Modelos de transcripcion (catalogo + descarga)
// ---------------------------------------------------------------------------
async function cargarModelosSelector() {
  const sel = $("#modelo");
  if (!sel) return null;
  try {
    const data = await fetchJSON("/api/models");
    state.modelosData = data;
    const instalados = (data.models || []).filter(
      (m) => m.installed && m.category === "transcription"
    );
    const anterior = sel.value;
    sel.innerHTML = "";
    if (instalados.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Sin modelos instalados (ve a Ajustes para descargar)";
      opt.disabled = true;
      opt.selected = true;
      sel.appendChild(opt);
      return data;
    }
    const preferidos = ["large-v3-turbo", "large-v3-q5_0", "large-v3", "small"];
    const guardado = data.default_model || "";
    const elegido = (instalados.find((m) => m.id === guardado) || {}).id
      || (instalados.find((m) => m.id === anterior) || {}).id
      || preferidos.find((id) => instalados.some((m) => m.id === id))
      || instalados[0].id;
    for (const m of instalados) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.recommended ? "★ " : ""}${m.name} · ${fmtTamano(m.size)}`;
      if (m.id === elegido) opt.selected = true;
      sel.appendChild(opt);
    }
    return data;
  } catch (e) {
    return null;
  }
}

function modeloAcciones(m, dl, hayDescargaRef) {
  if (dl && dl.state === "descargando") {
    hayDescargaRef.value = true;
    const pct = dl.total ? Math.min(100, (dl.bytes / dl.total) * 100) : 0;
    return `<div class="modelo-progreso">
      <div class="barra"><div class="barra-relleno" style="width:${pct.toFixed(1)}%"></div></div>
      <span class="modelo-meta">${fmtTamano(dl.bytes)} / ${fmtTamano(dl.total)} (${pct.toFixed(0)}%)</span>
    </div>`;
  }
  if (m.installed && m.category === "transcription") {
    return `<button class="boton boton-secundario boton-auto btn-usar-modelo" data-id="${escapeHtml(m.id)}">Usar</button>`;
  }
  if (m.installed) return "";
  if (dl && dl.state === "error") {
    return `<span class="modelo-error">${escapeHtml(dl.error || "Error")}</span>
      <button class="boton boton-secundario boton-auto btn-descargar-modelo" data-id="${escapeHtml(m.id)}">Reintentar</button>`;
  }
  return `<button class="boton boton-secundario boton-auto btn-descargar-modelo" data-id="${escapeHtml(m.id)}">Descargar</button>`;
}

function renderModelosDisponibles(data) {
  const cont = $("#lista-modelos");
  if (!cont) return;
  const dirEl = $("#modelos-dir");
  if (dirEl) dirEl.textContent = (data && data.models_dir) || "";
  const rutasEl = $("#modelos-rutas");
  if (rutasEl) rutasEl.textContent = ((data && data.search_paths) || []).join(" · ");
  if (!data) {
    cont.innerHTML = '<p class="subtitulo">No se pudo cargar la lista de modelos.</p>';
    return;
  }
  const q = ($("#buscar-modelos")?.value || "").trim().toLowerCase();
  const match = (...partes) => !q || partes.some((p) => String(p || "").toLowerCase().includes(q));
  const downloadsById = {};
  for (const d of data.downloads || []) downloadsById[d.id] = d;
  const modeloActivo = ($("#modelo") && $("#modelo").value) || data.default_model || "";
  cont.innerHTML = "";
  const hayDescargaRef = { value: false };
  let mostrados = 0;
  const categorias = [
    ["transcription", "Transcripción (Whisper ggml)"],
    ["diarization", "Diarización"],
    ["embeddings", "Embeddings"],
  ];
  for (const [cat, label] of categorias) {
    const items = (data.models || []).filter(
      (m) => m.category === cat
        && match(m.id, m.name, m.filename, m.description, m.path)
    );
    if (!items.length) continue;
    const h = document.createElement("div");
    h.className = "modelos-categoria";
    h.textContent = label;
    cont.appendChild(h);
    for (const m of items) {
      const dl = downloadsById[m.id];
      const row = document.createElement("div");
      row.className = "modelo-fila";
      const badges = [];
      if (m.recommended) badges.push('<span class="pastilla pastilla-ok">Recomendado</span>');
      if (m.local) badges.push('<span class="pastilla pastilla-neutra">Local</span>');
      if (m.installed) badges.push('<span class="pastilla pastilla-ok">Instalado</span>');
      const enUso = m.installed && (
        (m.category === "transcription" && m.id === modeloActivo)
        || m.category === "diarization"
        || m.category === "embeddings"
      );
      if (enUso) badges.push('<span class="pastilla pastilla-uso">Usándose</span>');
      row.innerHTML = `
        <div class="modelo-info">
          <div class="modelo-nombre">${escapeHtml(m.name)} ${badges.join(" ")}</div>
          <div class="modelo-desc">${escapeHtml(m.description || "")}</div>
          <div class="modelo-meta">${escapeHtml(m.filename)} · ${fmtTamano(m.size)}${m.path ? " · " + escapeHtml(m.path) : ""}</div>
        </div>
        <div class="modelo-acciones">${modeloAcciones(m, dl, hayDescargaRef)}</div>`;
      cont.appendChild(row);
      mostrados++;
    }
  }
  const found = (data.found || []).filter((f) => match(f.filename, f.path, f.format));
  if (found.length) {
    const h = document.createElement("div");
    h.className = "modelos-categoria";
    h.textContent = "Encontrados en el equipo";
    cont.appendChild(h);
    for (const f of found) {
      const row = document.createElement("div");
      row.className = "modelo-fila";
      const badge = f.compatible
        ? '<span class="pastilla pastilla-ok">Compatible</span>'
        : '<span class="pastilla pastilla-error">No compatible con Whisper</span>';
      const desc = f.compatible
        ? `Modelo ${f.format.toUpperCase()} compatible con whisper.cpp.`
        : `Formato ${String(f.format || "").toUpperCase()} detectado; este motor solo usa ggml de Whisper.`;
      const accion = f.compatible
        ? `<button class="boton boton-secundario boton-auto btn-adoptar-modelo" data-path="${escapeHtml(f.path)}">Agregar</button>`
        : "";
      row.innerHTML = `
        <div class="modelo-info">
          <div class="modelo-nombre">${escapeHtml(f.filename)} ${badge}</div>
          <div class="modelo-desc">${escapeHtml(desc)}</div>
          <div class="modelo-meta">${fmtTamano(f.size)} · ${escapeHtml(f.path)}</div>
        </div>
        <div class="modelo-acciones">${accion}</div>`;
      cont.appendChild(row);
      mostrados++;
    }
  }
  if (mostrados === 0) {
    const p = document.createElement("p");
    p.className = "modelos-vacio";
    p.textContent = q ? "Sin coincidencias para la búsqueda." : "No hay modelos disponibles.";
    cont.appendChild(p);
  }
  state.hayDescargas = hayDescargaRef.value;
  if (state.hayDescargas && !state.modelosTimer) {
    state.modelosTimer = setTimeout(async () => {
      state.modelosTimer = null;
      await refrescarListaModelos();
    }, 800);
  }
}

async function recargarTodoModelos() {
  try {
    const data = await fetchJSON("/api/models");
    state.modelosData = data;
    renderModelosDisponibles(data);
  } catch (e) { /* silencioso */ }
  await cargarModelosSelector();
  comprobarEntorno();
  try {
    const d = await fetchJSON("/api/settings");
    renderEstadoModelos(d.status, d.settings_path);
  } catch (e) { /* silencioso */ }
}

async function refrescarListaModelos() {
  try {
    const data = await fetchJSON("/api/models");
    state.modelosData = data;
    const habiaDescarga = state.hayDescargas;
    renderModelosDisponibles(data);
    if (habiaDescarga && !state.hayDescargas) {
      await recargarTodoModelos();
    }
  } catch (e) { /* silencioso */ }
}

async function guardarModeloPredeterminado(id) {
  if (!id) return;
  try {
    await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ default_model: id }),
    });
    if (state.modelosData) state.modelosData.default_model = id;
  } catch (e) { /* silencioso */ }
}

function inicializarModelos() {
  const cont = $("#lista-modelos");
  if (!cont) return;
  const search = $("#buscar-modelos");
  if (search) {
    search.addEventListener("input", () => renderModelosDisponibles(state.modelosData));
  }
  const selModelo = $("#modelo");
  if (selModelo) {
    selModelo.addEventListener("change", async () => {
      await guardarModeloPredeterminado(selModelo.value);
      if (state.modelosData) renderModelosDisponibles(state.modelosData);
    });
  }
  const btnLocal = $("#btn-importar-modelo-local");
  const inputLocal = $("#archivo-modelo-local");
  if (btnLocal && inputLocal) {
    btnLocal.addEventListener("click", () => inputLocal.click());
    inputLocal.addEventListener("change", async () => {
      const file = inputLocal.files && inputLocal.files[0];
      if (!file) return;
      const msg = $("#modelos-msg");
      if (msg) msg.textContent = `Subiendo ${file.name}…`;
      btnLocal.disabled = true;
      const fd = new FormData();
      fd.append("file", file);
      try {
        const r = await fetch("/api/models/import", { method: "POST", body: fd });
        const data = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
        if (msg) msg.textContent = `Modelo agregado: ${data.filename || file.name}`;
        await recargarTodoModelos();
      } catch (e) {
        if (msg) msg.textContent = "Error: " + e.message;
      } finally {
        btnLocal.disabled = false;
        inputLocal.value = "";
      }
    });
  }
  cont.addEventListener("click", async (ev) => {
    const btnDl = ev.target.closest(".btn-descargar-modelo");
    if (btnDl) {
      const id = btnDl.dataset.id;
      btnDl.disabled = true;
      btnDl.textContent = "Iniciando…";
      try {
        const r = await fetch("/api/models/download", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id }),
        });
        if (!r.ok) {
          const err = await r.json().catch(() => ({}));
          throw new Error(err.error || `HTTP ${r.status}`);
        }
        await refrescarListaModelos();
      } catch (e) {
        alert("No se pudo descargar: " + e.message);
        await refrescarListaModelos();
      }
      return;
    }
    const btnUsar = ev.target.closest(".btn-usar-modelo");
    if (btnUsar) {
      const sel = $("#modelo");
      if (sel) sel.value = btnUsar.dataset.id;
      await guardarModeloPredeterminado(btnUsar.dataset.id);
      if (state.modelosData) renderModelosDisponibles(state.modelosData);
      location.hash = "#/nueva";
      return;
    }
    const btnAdopt = ev.target.closest(".btn-adoptar-modelo");
    if (btnAdopt) {
      const path = btnAdopt.dataset.path;
      const msg = $("#modelos-msg");
      btnAdopt.disabled = true;
      try {
        const r = await fetch("/api/models/adopt", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path }),
        });
        const data = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
        if (msg) msg.textContent = `Agregado: ${data.filename || ""}`;
        await recargarTodoModelos();
      } catch (e) {
        if (msg) msg.textContent = "Error: " + e.message;
        await refrescarListaModelos();
      }
      return;
    }
  });
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------
function parseHash() {
  const h = location.hash.replace(/^#\/?/, "");
  if (h.startsWith("job/")) return { view: "detalle", id: h.slice(4) };
  if (h.startsWith("trabajos")) return { view: "trabajos" };
  if (h.startsWith("ajustes")) return { view: "ajustes" };
  if (h.startsWith("info")) return { view: "info" };
  return { view: "nueva" };
}

function detenerPoll() {
  if (pollTimeout) {
    clearTimeout(pollTimeout);
    pollTimeout = null;
  }
}

function router() {
  vistaToken++;
  detenerPoll();
  state.job = null;
  state.resultadoJobId = null;
  const token = vistaToken;
  const r = parseHash();

  $$(".vista").forEach((v) => v.classList.add("oculto"));
  const seccion = $(`#vista-${r.view}`);
  if (seccion) seccion.classList.remove("oculto");

  const navActiva = r.view === "detalle" ? "trabajos" : r.view;
  $$(".nav a").forEach((a) => a.classList.toggle("activo", a.dataset.nav === navActiva));

  if (r.view === "trabajos") renderTrabajos(token);
  if (r.view === "detalle") abrirDetalle(r.id, token);
  if (r.view === "ajustes") cargarAjustes();
  window.scrollTo(0, 0);
}

// ---------------------------------------------------------------------------
// Nueva transcripción
// ---------------------------------------------------------------------------
function mostrarArchivo(file) {
  $("#nombre-archivo").textContent = file ? `${file.name} · ${fmtTamano(file.size)}` : "";
}

function inicializarFormulario() {
  const inputArchivo = $("#archivo");
  const zona = $("#zona-soltar");

  inputArchivo.addEventListener("change", () => mostrarArchivo(inputArchivo.files[0]));

  ["dragenter", "dragover"].forEach((ev) =>
    zona.addEventListener(ev, (e) => {
      e.preventDefault();
      zona.classList.add("arrastrando");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    zona.addEventListener(ev, (e) => {
      e.preventDefault();
      zona.classList.remove("arrastrando");
    })
  );
  zona.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files[0];
    if (file) {
      inputArchivo.files = e.dataTransfer.files;
      mostrarArchivo(file);
    }
  });

  $("#form-subida").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("#btn-procesar");
    if (!inputArchivo.files || !inputArchivo.files[0]) {
      alert("Elige primero un archivo de audio o video.");
      return;
    }
    btn.disabled = true;
    btn.textContent = "Subiendo…";

    const datos = new FormData($("#form-subida"));
    datos.set("diarizar", $("#diarizar").checked ? "1" : "0");
    datos.set("offline", $("#offline").checked ? "1" : "0");
    datos.set("separado", $("#separado").checked ? "1" : "0");
    datos.set("reagrupar", $("#reagrupar").checked ? "1" : "0");
    const nHab = $("#n_hablantes").value.trim();
    if (nHab) datos.set("n_hablantes", nHab);
    else datos.delete("n_hablantes");

    try {
      const r = await fetch("/api/jobs", { method: "POST", body: datos });
      if (!r.ok) {
        const err = await r.json().catch(() => ({}));
        throw new Error(err.error || `Error ${r.status}`);
      }
      const job = await r.json();
      inputArchivo.value = "";
      mostrarArchivo(null);
      location.hash = `#/job/${job.id}`;
    } catch (err) {
      alert("No se pudo iniciar: " + err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Transcribir";
    }
  });
}

// ---------------------------------------------------------------------------
// Vista: trabajos
// ---------------------------------------------------------------------------
async function renderTrabajos(token) {
  if (token !== vistaToken) return;
  const cont = $("#lista-trabajos");
  const vacio = $("#trabajos-vacio");

  let jobs;
  try {
    jobs = await fetchJSON("/api/jobs");
  } catch (e) {
    cont.innerHTML = `<div class="tarjeta vacio">No se pudo cargar la lista de trabajos.</div>`;
    return;
  }
  if (token !== vistaToken) return;

  cont.innerHTML = "";
  if (jobs.length === 0) {
    vacio.classList.remove("oculto");
    return;
  }
  vacio.classList.add("oculto");

  for (const job of jobs) cont.appendChild(tarjetaTrabajo(job));

  if (jobs.some(esActivo) && token === vistaToken) {
    pollTimeout = setTimeout(() => renderTrabajos(token), 2500);
  }
}

function tarjetaTrabajo(job) {
  const a = document.createElement("a");
  a.className = "trabajo-card";
  a.href = `#/job/${job.id}`;

  const textos = { en_cola: "En cola", procesando: "Procesando", listo: "Listo", error: "Error" };
  const clase = job.status === "listo" ? "pastilla-ok"
    : job.status === "error" ? "pastilla-error" : "pastilla-proceso";

  const pct = Math.max(0, Math.min(100, job.progreso || 0));
  const opts = job.options || {};
  const meta = [
    fmtFecha(job.created_at),
    opts.motor ? `motor: ${opts.motor}` : null,
    opts.modelo && opts.modelo !== "?" ? `modelo: ${opts.modelo}` : null,
    job.duracion ? `duración: ${fmtDuracion(job.duracion)}` : null,
  ].filter(Boolean).join(" · ");

  const progreso = esActivo(job)
    ? `<div class="mini-barra"><div style="width:${pct}%"></div></div>`
    : "";
  const pctTxt = esActivo(job) ? `<span class="trabajo-pct">${pct.toFixed(0)} %</span>` : "";

  a.innerHTML = `
    <div class="trabajo-info">
      <div class="trabajo-nombre">${escapeHtml(job.filename)}</div>
      <div class="trabajo-meta">${escapeHtml(meta)}</div>
      ${progreso}
      ${esActivo(job) && job.mensaje ? `<div class="trabajo-mensaje">${escapeHtml(job.mensaje)}</div>` : ""}
    </div>
    <div class="trabajo-derecha">
      <span class="pastilla ${clase}">${textos[job.status] || escapeHtml(job.status)}</span>
      ${pctTxt}
      <span class="trabajo-flecha">→</span>
    </div>`;
  return a;
}

// ---------------------------------------------------------------------------
// Vista: detalle
// ---------------------------------------------------------------------------
function abrirDetalle(id, token) {
  state.job = null;
  state.resultadoJobId = null;
  state.previewFile = null;
  $("#job-titulo").textContent = "Cargando…";
  $("#job-detalle").textContent = "";
  $("#job-error").classList.add("oculto");
  $("#resultado").classList.add("oculto");
  $("#card-hablantes").classList.add("oculto");
  $("#hablantes-msg").textContent = "";
  cargarDetalle(id, token);
}

async function cargarDetalle(id, token) {
  if (token !== vistaToken) return;
  let job;
  try {
    job = await fetchJSON(`/api/jobs/${id}`);
  } catch (e) {
    $("#job-titulo").textContent = "Trabajo no encontrado";
    $("#job-detalle").textContent = "Puede que se haya eliminado.";
    return;
  }
  if (token !== vistaToken) return;
  state.job = job;
  pintarDetalle(job);

  if (esActivo(job) && token === vistaToken) {
    pollTimeout = setTimeout(() => cargarDetalle(id, token), 1000);
  }
}

function pintarPasos(paso, status, diarizar) {
  const idx = ORDEN_PASOS.indexOf(paso);
  $$("#pasos li").forEach((li) => {
    li.className = "";
    const p = li.dataset.paso;
    if (p === "diarizando" && diarizar === false) {
      li.classList.add("omitido");
      return;
    }
    const i = ORDEN_PASOS.indexOf(p);
    if (status === "listo") li.classList.add("completo");
    else if (idx >= 0 && i < idx) li.classList.add("completo");
    else if (i === idx) li.classList.add("activo");
  });
}

function pintarDetalle(job) {
  const opts = job.options || {};
  $("#job-titulo").textContent = job.filename || "Trabajo";
  const detalle = [];
  if (opts.motor) detalle.push(`Motor: ${opts.motor}`);
  if (opts.modelo) detalle.push(`Modelo: ${opts.modelo}`);
  if (opts.idioma) detalle.push(`Idioma: ${opts.idioma}`);
  if (job.duracion) detalle.push(`Duración: ${fmtDuracion(job.duracion)}`);
  if (job.backend) detalle.push(`Backend: ${job.backend}`);
  if (opts.diarizar !== false) {
    detalle.push(opts.reagrupar === false ? "voces: NeMo" : (opts.n_hablantes ? `hablantes: ${opts.n_hablantes}` : "hablantes: auto"));
  }
  $("#job-detalle").textContent = detalle.join(" · ");

  const pct = Math.max(0, Math.min(100, job.progreso || 0));
  $("#barra-progreso").style.width = pct + "%";
  $("#job-porcentaje").textContent = `${pct.toFixed(pct < 10 ? 1 : 0)} %`;

  if (job.audio_total) {
    const proc = job.audio_procesado || 0;
    const pctAudio = Math.round((proc / job.audio_total) * 100);
    $("#job-audio").textContent = `Audio: ${fmtHMS(proc)} / ${fmtHMS(job.audio_total)} (${pctAudio} %)`;
  } else {
    $("#job-audio").textContent = "";
  }

  $("#job-mensaje").textContent = job.mensaje || "";

  const pill = $("#job-estado");
  const textos = { en_cola: "En cola", procesando: "Procesando", listo: "Listo", error: "Error" };
  pill.textContent = textos[job.status] || job.status;
  pill.className = "pastilla " + (
    job.status === "listo" ? "pastilla-ok" :
    job.status === "error" ? "pastilla-error" : "pastilla-proceso"
  );

  pintarPasos(job.paso, job.status, opts.diarizar !== false);

  if (job.status === "error") {
    const pre = $("#job-error");
    pre.textContent = job.error || "Error desconocido";
    pre.classList.remove("oculto");
  } else {
    $("#job-error").classList.add("oculto");
  }

  if (job.status === "listo") {
    if (state.resultadoJobId !== job.id) {
      state.resultadoJobId = job.id;
      renderResultados(job);
      cargarHablantes(job.id);
    }
  } else {
    $("#resultado").classList.add("oculto");
    $("#card-hablantes").classList.add("oculto");
  }

  actualizarEtaLocal();
}

function actualizarEtaLocal() {
  const r = parseHash();
  if (r.view !== "detalle" || !state.job) return;
  const job = state.job;
  const el = $("#job-eta");
  if (job.status === "listo") {
    el.textContent = "✔ Completado";
    return;
  }
  if (job.status === "error") {
    el.textContent = "";
    return;
  }
  if (job.eta_segundos == null) {
    el.textContent = job.status === "en_cola" ? "⏳ En espera" : "⏱ Calculando…";
    return;
  }
  const desfase = (Date.now() / 1000) - (job.updated_at || Date.now() / 1000);
  const restante = Math.max(0, job.eta_segundos - desfase);
  const transcurrido = job.started_at ? (Date.now() / 1000) - job.started_at : null;
  let txt = `⏱ Restante ≈ ${fmtDuracion(restante)}`;
  if (transcurrido && transcurrido > 3) txt += ` · transcurrido ${fmtDuracion(transcurrido)}`;
  el.textContent = txt;
}


// ---------------------------------------------------------------------------
// Ajustes de modelos
// ---------------------------------------------------------------------------
function renderEstadoModelos(status, settingsPath) {
  const cont = $("#estado-modelos");
  if (!cont || !status) return;
  cont.innerHTML = "";
  const items = [
    ["Directorio base", !!status.models_dir?.existe, status.models_dir?.path || ""],
    ["whisper.cpp", !!status.whisper_cpp?.ok,
      (status.whisper_cpp?.path || "") +
        (status.whisper_cpp?.modelos?.length ? ` · ${status.whisper_cpp.modelos.length} modelo(s)` : "")],
    ["NeMo diarización", !!status.nemo?.ok, status.nemo?.path || ""],
    ["Wespeaker", !!status.wespeaker?.ok, status.wespeaker?.path || ""],
  ];
  for (const [nombre, ok, detalle] of items) {
    const row = document.createElement("div");
    row.className = "estado-fila";
    row.innerHTML = `
      <span class="estado-nombre">${escapeHtml(nombre)}</span>
      <span class="pastilla ${ok ? "pastilla-ok" : "pastilla-error"}">${ok ? "OK" : "Falta"}</span>
      <span class="estado-ruta">${escapeHtml(detalle)}</span>`;
    cont.appendChild(row);
  }
  $("#ajustes-ruta").textContent = settingsPath ? `Configuración guardada en: ${settingsPath}` : "";
}

async function cargarAjustes() {
  const msg = $("#ajustes-msg");
  msg.textContent = "";
  try {
    const d = await fetchJSON("/api/settings");
    const s = d.settings || {};
    $("#set-models-dir").value = s.models_dir || "";
    $("#set-whisper-cpp").value = s.whisper_cpp_models_dir || "";
    $("#set-nemo-model").value = s.nemo_model || "";
    $("#set-wespeaker").value = s.wespeaker_model || "";
    renderEstadoModelos(d.status, d.settings_path);
  } catch (e) {
    msg.textContent = "No se pudo cargar la configuración.";
  }
  try {
    const modelos = await fetchJSON("/api/models");
    state.modelosData = modelos;
    renderModelosDisponibles(modelos);
  } catch (e) {
    renderModelosDisponibles(null);
  }
}

async function guardarAjustes(ev) {
  ev.preventDefault();
  const btn = $("#btn-guardar-ajustes");
  const msg = $("#ajustes-msg");
  const body = {
    models_dir: $("#set-models-dir").value,
    whisper_cpp_models_dir: $("#set-whisper-cpp").value,
    nemo_model: $("#set-nemo-model").value,
    wespeaker_model: $("#set-wespeaker").value,
  };
  btn.disabled = true;
  msg.textContent = "Guardando…";
  try {
    const r = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${r.status}`);
    }
    const d = await r.json();
    renderEstadoModelos(d.status, d.settings_path);
    msg.textContent = d.status?.ok
      ? "Guardado. Todos los modelos están disponibles."
      : "Guardado, pero faltan modelos o rutas por revisar.";
    comprobarEntorno();
    cargarModelosSelector();
    refrescarListaModelos();
  } catch (e) {
    msg.textContent = "Error: " + e.message;
  } finally {
    btn.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Renombrar hablantes
// ---------------------------------------------------------------------------
async function cargarHablantes(jobId) {
  const card = $("#card-hablantes");
  const cont = $("#lista-hablantes");
  try {
    const filas = await fetchJSON(`/api/jobs/${jobId}/speakers`);
    if (!Array.isArray(filas) || filas.length === 0) {
      card.classList.add("oculto");
      return;
    }
    card.classList.remove("oculto");
    cont.innerHTML = "";
    for (const f of filas) {
      const row = document.createElement("div");
      row.className = "hablante-fila";
      row.innerHTML = `
        <span class="hablante-id">${escapeHtml(f.id)}</span>
        <input class="hablante-input" data-id="${escapeHtml(f.id)}"
               value="${escapeHtml(f.name)}" maxlength="60" autocomplete="off">
        <span class="hablante-meta">${fmtDuracion(f.duracion)} · ${f.segmentos} seg.</span>`;
      cont.appendChild(row);
    }
  } catch (e) {
    card.classList.add("oculto");
  }
}

async function guardarNombres() {
  const job = state.job;
  if (!job) return;
  const btn = $("#btn-guardar-hablantes");
  const msg = $("#hablantes-msg");
  const mapping = {};
  $$("#lista-hablantes input.hablante-input").forEach((inp) => {
    mapping[inp.dataset.id] = inp.value;
  });
  btn.disabled = true;
  btn.textContent = "Guardando…";
  msg.textContent = "Regenerando archivos…";
  try {
    const r = await fetch(`/api/jobs/${job.id}/renombrar`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mapping }),
    });
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${r.status}`);
    }
    const data = await r.json();
    state.job = data.job || job;
    state.resultadoJobId = null;
    pintarDetalle(state.job);
    msg.textContent = "Nombres guardados y archivos regenerados.";
  } catch (e) {
    msg.textContent = "Error: " + e.message;
  } finally {
    btn.disabled = false;
    btn.textContent = "Guardar nombres";
  }
}

// ---------------------------------------------------------------------------
// Resultados + vista previa
// ---------------------------------------------------------------------------
function renderResultados(job) {
  const res = $("#resultado");
  res.classList.remove("oculto");
  $("#btn-zip").href = `/api/jobs/${job.id}/zip`;

  const nota = $("#nota-diarizacion");
  if (job.nota && job.status === "listo" && job.nota.startsWith("Diarizacion")) {
    nota.textContent = "⚠ " + job.nota;
    nota.classList.remove("oculto");
  } else {
    nota.classList.add("oculto");
  }

  const archivos = (job.files || [])
    .filter((f) => f.kind !== "zip")
    .sort((a, b) => {
      const d = rankArchivo(a.name) - rankArchivo(b.name);
      return d !== 0 ? d : a.name.localeCompare(b.name);
    });

  const lista = $("#lista-archivos");
  lista.innerHTML = "";
  for (const f of archivos) {
    const li = document.createElement("li");
    li.className = "archivo-item";
    li.dataset.name = f.name;
    const url = fileUrl(job.id, f.name);
    li.innerHTML = `
      <span class="archivo-nombre">
        <span class="icono">${iconoArchivo(f.name)}</span>
        <span class="archivo-ruta">${escapeHtml(f.name)}</span>
      </span>
      <span class="archivo-acciones">
        <span class="tamano">${fmtTamano(f.size)}</span>
        <a class="archivo-dl" href="${url}" title="Descargar" download>⬇</a>
      </span>`;
    li.addEventListener("click", (ev) => {
      if (ev.target.closest("a")) return;
      seleccionarArchivo(job.id, f, li);
    });
    lista.appendChild(li);
  }

  const preferido = archivos.find((f) => f.name === "subtitulos_con_hablantes.srt")
    || archivos.find((f) => f.name === "transcripcion.srt")
    || archivos[0];
  if (preferido) {
    const li = lista.querySelector(`li[data-name="${CSS.escape(preferido.name)}"]`);
    seleccionarArchivo(job.id, preferido, li);
  } else {
    $("#preview-contenido").textContent = "Sin archivos para previsualizar.";
  }
}

async function seleccionarArchivo(jobId, f, li) {
  $$("#lista-archivos li").forEach((x) => x.classList.remove("seleccionado"));
  if (li) li.classList.add("seleccionado");
  state.previewFile = f.name;

  $("#preview-nombre").textContent = f.name;
  const dl = $("#preview-download");
  dl.href = fileUrl(jobId, f.name);
  dl.download = f.name.split("/").pop();
  dl.classList.remove("oculto");

  const cont = $("#preview-contenido");
  if (f.kind === "zip" || f.name.endsWith(".zip")) {
    cont.textContent = "Archivo comprimido. Usa el botón Descargar o el botón superior (.zip).";
    return;
  }
  cont.textContent = "Cargando…";
  try {
    const r = await fetch(fileUrl(jobId, f.name));
    if (!r.ok) throw new Error();
    let t = await r.text();
    if (t.length > 400000) t = t.slice(0, 400000) + "\n\n… (vista previa truncada) …";
    if (state.previewFile === f.name) cont.textContent = t;
  } catch (e) {
    if (state.previewFile === f.name) cont.textContent = "No se pudo cargar la vista previa.";
  }
}

// ---------------------------------------------------------------------------
// Arranque
// ---------------------------------------------------------------------------
async function init() {
  inicializarFormulario();
  inicializarModelos();
  $("#btn-guardar-hablantes").addEventListener("click", guardarNombres);
  $("#form-ajustes").addEventListener("submit", guardarAjustes);
  await comprobarEntorno();
  await cargarModelosSelector();

  if (!location.hash) {
    let hash = "#/nueva";
    try {
      const jobs = await fetchJSON("/api/jobs");
      const activo = jobs.find(esActivo);
      if (activo) hash = `#/job/${activo.id}`;
    } catch (e) { /* silencioso */ }
    history.replaceState(null, "", hash);
  }

  window.addEventListener("hashchange", router);
  setInterval(actualizarEtaLocal, 1000);
  router();
}

init();
