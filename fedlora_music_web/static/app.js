const state = {
  overview: null,
  activeRun: null,
  audioMap: new Map(),
  playingVariant: null,
  selectedBundles: [],
};

const $ = (id) => document.getElementById(id);

function toast(msg, kind = "info") {
  const region = $("toast-region");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  region.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  const contentType = res.headers.get("content-type") || "";
  const body = contentType.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const detail = typeof body === "object" && body !== null ? body.detail : body;
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return body;
}

function setKv(dlEl, pairs) {
  dlEl.innerHTML = "";
  for (const [k, v] of pairs) {
    const dt = document.createElement("dt");
    dt.textContent = k;
    const dd = document.createElement("dd");
    dd.textContent = v == null ? "—" : String(v);
    dlEl.append(dt, dd);
  }
}

// -- Tabs & Workspace Drawer -------------------------------------------------

function initTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab").forEach((t) => {
        const on = t.dataset.tab === target;
        t.classList.toggle("active", on);
        t.setAttribute("aria-selected", String(on));
      });
      document.querySelectorAll(".panel").forEach((p) => {
        p.classList.toggle("active", p.id === `panel-${target}`);
      });
    });
  });

  $("btn-workspace-toggle").addEventListener("click", () => {
    const drawer = $("workspace-drawer");
    const open = drawer.hidden;
    drawer.hidden = !open;
    $("btn-workspace-toggle").setAttribute("aria-expanded", String(open));
  });
}

// -- Render Overview ---------------------------------------------------------

function renderOverview(data) {
  state.overview = data;

  const hw = data.hardware;
  $("hw-badge").textContent = `${hw.vendor} · ${hw.precision} · ${hw.os}`;
  $("model-badge").textContent = `Model: ${data.model.key}`;

  const eps = data.privacy.epsilon_spent;
  const budget = data.privacy.epsilon_budget;
  $("eps-chip").textContent = `ε ${eps.toFixed(2)} / ${budget.toFixed(1)}`;

  // Workspace inputs
  const sel = $("ws-backend");
  sel.innerHTML = "";
  for (const b of data.available_backends) {
    const opt = document.createElement("option");
    opt.value = b;
    opt.textContent = b;
    opt.selected = b === data.workspace.model_backend;
    sel.appendChild(opt);
  }
  $("ws-variant").value = data.workspace.model_variant || "";
  $("ws-model-root").value = data.workspace.model_root || "";
  $("ws-client-dir").value = data.workspace.client_dir || "";
  $("ws-server-dir").value = data.workspace.server_output_dir || "";

  // Privacy gauge
  const ratio = Math.max(0, Math.min(1, data.privacy.budget_ratio));
  const arcLen = 301.6;
  const arc = $("gauge-arc");
  arc.style.strokeDashoffset = String(arcLen * (1 - ratio));
  arc.style.stroke = ratio >= 1 ? "#b42318" : ratio >= 0.75 ? "#ad5c16" : "#1d6b52";
  $("gauge-eps").textContent = eps.toFixed(2);
  $("gauge-cap").textContent = `of ${budget.toFixed(1)} ε budget`;
  $("stat-releases").textContent = String(data.privacy.releases);
  $("stat-delta").textContent = String(data.privacy.delta);
  $("stat-fp").textContent = data.model.fingerprint ? data.model.fingerprint.slice(0, 14) : "unavailable";

  const btag = $("budget-tag");
  if (data.privacy.budget_exhausted) {
    btag.textContent = "Budget exhausted";
    btag.className = "status-tag err";
  } else if (ratio >= 0.75) {
    btag.textContent = "Near budget limit";
    btag.className = "status-tag warn";
  } else {
    btag.textContent = "Within budget";
    btag.className = "status-tag ok";
  }

  // Policy form
  $("pol-eps").value = data.policy.epsilon_budget;
  $("pol-sigma").value = data.policy.min_noise_multiplier;
  $("pol-delta").value = data.policy.max_dp_delta;
  $("pol-clip").value = data.policy.clip_norm;
  $("pol-backends").value = data.policy.allowed_backends.join(",");

  // Share defaults
  if (!$("share-sigma").dataset.touched) {
    $("share-sigma").value = data.policy.min_noise_multiplier;
  }
  if (!$("share-clip").dataset.touched) {
    $("share-clip").value = data.policy.clip_norm;
  }

  // Adapter readiness pills in Studio
  const pills = $("studio-adapter-pills");
  pills.innerHTML = "";
  const badges = [
    ["base", true],
    ["global", data.adapters.has_local_global],
    ["personal", data.adapters.has_personal],
    ["fused", data.adapters.has_fused],
  ];
  for (const [label, ready] of badges) {
    const sp = document.createElement("span");
    sp.className = `status-tag ${ready ? "ok" : ""}`;
    sp.textContent = ready ? `${label}: ready` : `${label}: untrained`;
    pills.appendChild(sp);
  }

  // Federation status
  const ftag = $("fed-status-tag");
  const joined = data.federation.joined;
  ftag.textContent = joined ? `Joined (${data.federation.superlink})` : "Not joined";
  ftag.className = `status-tag ${joined ? "ok" : ""}`;
  $("btn-join-fed").disabled = joined;
  $("btn-leave-fed").disabled = !joined;
  if (data.federation.public_key) {
    const pv = $("pubkey-view");
    pv.hidden = false;
    pv.textContent = data.federation.public_key;
  }
  const isToy = data.workspace.model_backend === "toy";
  $("btn-demo-round").disabled = !isToy;
  $("btn-studio-demo-round").disabled = !isToy;

  // Rounds table
  const tbody = $("rounds-tbody");
  tbody.innerHTML = "";
  if (!data.rounds.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="muted">No rounds recorded yet.</td></tr>';
  } else {
    for (const r of [...data.rounds].reverse()) {
      const tr = document.createElement("tr");
      const cells = [
        r.round ?? "-",
        typeof r.loss === "number" ? r.loss.toFixed(4) : "-",
        typeof r.pre_clip_norm === "number" ? r.pre_clip_norm.toFixed(4) : "-",
        r.noise_multiplier ?? "-",
        typeof r.epsilon === "number" ? r.epsilon.toFixed(3) : "-",
        typeof r.elapsed_s === "number" ? `${r.elapsed_s.toFixed(2)}s` : "-",
      ];
      for (const c of cells) {
        const td = document.createElement("td");
        td.textContent = String(c);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
  }

  renderStudioHistory(data.studio_runs || []);
}

async function refreshAll() {
  const data = await api("/api/overview");
  renderOverview(data);
  await refreshSharePreview();
  await refreshLogs();
}

async function refreshLogs() {
  try {
    const data = await api("/api/federation/logs");
    $("activity-log").textContent = data.lines.length ? data.lines.join("\n") : "Ready.";
  } catch {
    // ignore transient poll error
  }
}

// -- Safe Weight Sharing -----------------------------------------------------

async function refreshSharePreview() {
  try {
    const payload = {
      source: $("share-source").value,
      sigma: parseFloat($("share-sigma").value),
      clip_norm: parseFloat($("share-clip").value),
    };
    const prev = await api("/api/share/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const st = $("prev-status");
    st.textContent = prev.allowed ? "Approved — style isolated" : "Blocked";
    st.style.color = prev.allowed ? "#1d6b52" : "#b42318";
    $("prev-eps-before").textContent = prev.ledger.epsilon_before.toFixed(3);
    $("prev-eps-after").textContent = prev.ledger.epsilon_after.toFixed(3);
    $("prev-eps-cost").textContent = `+${prev.ledger.epsilon_cost.toFixed(3)}`;
    $("prev-copy").textContent = prev.copy_check
      ? `max ${Number(prev.copy_check.max_similarity || 0).toFixed(2)}`
      : "No local eval";
    const reasonEl = $("prev-reason");
    if (prev.reason) {
      reasonEl.hidden = false;
      reasonEl.textContent = prev.reason;
    } else {
      reasonEl.hidden = true;
    }
    $("btn-share-export").disabled = !prev.allowed;
  } catch (err) {
    $("prev-status").textContent = err.message;
    $("btn-share-export").disabled = true;
  }
}

function initSharing() {
  $("share-sigma").addEventListener("input", () => {
    $("share-sigma").dataset.touched = "1";
    refreshSharePreview();
  });
  $("share-clip").addEventListener("input", () => {
    $("share-clip").dataset.touched = "1";
    refreshSharePreview();
  });
  $("share-source").addEventListener("change", refreshSharePreview);
  $("btn-share-preview").addEventListener("click", refreshSharePreview);

  $("share-export-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("btn-share-export");
    btn.disabled = true;
    try {
      const res = await api("/api/share/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source: $("share-source").value,
          adapter_kind: "global",
          sigma: parseFloat($("share-sigma").value),
          clip_norm: parseFloat($("share-clip").value),
        }),
      });
      const m = res.manifest;
      $("export-receipt").hidden = false;
      const dl = $("export-download-link");
      dl.href = res.download_url;
      dl.download = res.filename;
      setKv($("export-receipt-kv"), [
        ["Bundle file", res.filename],
        ["Bundle SHA-256", m.bundle_sha256],
        ["Model", m.model_key],
        ["Personal weights", "FALSE (verified 0 personal tensors)"],
        ["Global tensors", `${m.style_leakage_audit.global_tensor_count} (${m.style_leakage_audit.total_parameters} params)`],
        ["DP mechanism", m.privacy_receipt.mechanism],
        ["ε before → after", `${m.privacy_receipt.epsilon_before.toFixed(3)} → ${m.privacy_receipt.epsilon_after.toFixed(3)}`],
      ]);
      toast("Exported style-safe DP global bundle", "ok");
      await refreshAll();
    } catch (err) {
      toast(err.message, "err");
      await refreshSharePreview();
    } finally {
      btn.disabled = false;
    }
  });

  // Bundle upload dropzone
  const dz = $("bundle-dropzone");
  const fileIn = $("bundle-files");
  const setFiles = (fileList) => {
    state.selectedBundles = Array.from(fileList || []);
    $("bundle-file-list").textContent = state.selectedBundles.length
      ? state.selectedBundles.map((f) => f.name).join(", ")
      : "No bundles selected";
  };
  fileIn.addEventListener("change", () => setFiles(fileIn.files));
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    setFiles(e.dataTransfer.files);
  });

  $("btn-verify-bundle").addEventListener("click", async () => {
    if (!state.selectedBundles.length) {
      toast("Select at least one .tar.gz bundle first", "err");
      return;
    }
    const fd = new FormData();
    fd.append("bundle", state.selectedBundles[0]);
    try {
      const res = await api("/api/share/verify", { method: "POST", body: fd });
      $("verify-receipt").hidden = false;
      $("verify-receipt-title").textContent = res.compatible
        ? "Verified Safe Global Bundle (Compatible)"
        : "Verified Safe Global Bundle (Model Mismatch)";
      setKv($("verify-receipt-kv"), [
        ["File", res.uploaded_filename],
        ["Bundle SHA-256", res.bundle_sha256],
        ["Model", res.model_key],
        ["Compatible", res.compatible ? "YES" : "NO"],
        ["Personal weights", "FALSE (0 personal tensors)"],
        ["Global tensors", `${res.style_leakage_audit.global_tensor_count}`],
      ]);
      toast("Bundle passed SHA-256 and style-isolation audit", "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btn-merge-bundles").addEventListener("click", async () => {
    if (!state.selectedBundles.length) {
      toast("Select 1 or more peer .tar.gz bundles to merge", "err");
      return;
    }
    const fd = new FormData();
    for (const f of state.selectedBundles) {
      fd.append("bundles", f);
    }
    fd.append("install_to_client", $("merge-install").checked ? "true" : "false");
    try {
      const res = await api("/api/share/merge", { method: "POST", body: fd });
      $("verify-receipt").hidden = false;
      $("verify-receipt-title").textContent = `Merged ${res.peer_count} Peer Bundle(s) via Uniform FedAvg`;
      setKv($("verify-receipt-kv"), [
        ["Peers merged", res.peer_count],
        ["Aggregation", res.aggregation],
        ["Output SHA-256", res.output_sha256],
        ["Installed locally", res.installed_to_client ? "YES" : "NO"],
        ["Re-fused with style", res.re_fused_with_personal ? "YES" : "NO (no personal adapter yet)"],
      ]);
      toast(`Merged ${res.peer_count} global bundle(s) safely`, "ok");
      await refreshAll();
    } catch (err) {
      toast(err.message, "err");
    }
  });
}

// -- A/B Listening Studio & Canvas Waveform ----------------------------------

async function drawWaveform(canvas, audioUrl, progress = 0) {
  const ctx = canvas.getContext("2d");
  const w = (canvas.width = canvas.clientWidth * (window.devicePixelRatio || 1));
  const h = (canvas.height = canvas.clientHeight * (window.devicePixelRatio || 1));
  ctx.clearRect(0, 0, w, h);

  let peaks = canvas._peaks;
  if (!peaks) {
    try {
      const resp = await fetch(audioUrl);
      const buf = await resp.arrayBuffer();
      const ac = new (window.AudioContext || window.webkitAudioContext)();
      const decoded = await ac.decodeAudioData(buf);
      const chan = decoded.getChannelData(0);
      const bars = 64;
      const step = Math.max(1, Math.floor(chan.length / bars));
      peaks = [];
      for (let i = 0; i < bars; i++) {
        let max = 0;
        const start = i * step;
        const end = Math.min(chan.length, start + step);
        for (let j = start; j < end; j++) {
          const v = Math.abs(chan[j]);
          if (v > max) max = v;
        }
        peaks.push(max);
      }
      await ac.close();
    } catch {
      peaks = Array.from({ length: 64 }, () => 0.25);
    }
    canvas._peaks = peaks;
  }

  const barW = w / peaks.length;
  const mid = h / 2;
  for (let i = 0; i < peaks.length; i++) {
    const frac = i / peaks.length;
    const bh = Math.max(4, peaks[i] * h * 0.85);
    ctx.fillStyle = frac <= progress ? "#1d6b52" : "#c4bba8";
    ctx.fillRect(i * barW + 1, mid - bh / 2, Math.max(1, barW - 2), bh);
  }
}

function stopAllAudio() {
  for (const entry of state.audioMap.values()) {
    entry.audio.pause();
    entry.card.classList.remove("playing");
    entry.playBtn.textContent = "Play";
  }
  state.playingVariant = null;
}

function playVariant(variant, syncTime = null) {
  const entry = state.audioMap.get(variant);
  if (!entry) return;
  const wasSame = state.playingVariant === variant && !entry.audio.paused;
  const currentTime =
    syncTime !== null
      ? syncTime
      : state.playingVariant && state.audioMap.has(state.playingVariant)
        ? state.audioMap.get(state.playingVariant).audio.currentTime
        : null;

  stopAllAudio();
  if (wasSame) return;

  if (currentTime !== null && Number.isFinite(entry.audio.duration) && currentTime < entry.audio.duration) {
    entry.audio.currentTime = currentTime;
  }
  entry.audio.play();
  entry.card.classList.add("playing");
  entry.playBtn.textContent = "Pause";
  state.playingVariant = variant;
}

function renderActiveRun(run) {
  stopAllAudio();
  state.activeRun = run;
  state.audioMap.clear();

  const deck = $("ab-player-deck");
  deck.hidden = false;
  $("ab-title").textContent = `A/B Comparison — "${run.caption}"`;
  $("ab-meta").textContent = `${run.model_key} · seed ${run.seed} · ${run.duration}s · scale ${run.adapter_scale}`;

  const skippedEl = $("ab-skipped");
  const skippedKeys = Object.keys(run.skipped || {});
  if (skippedKeys.length) {
    skippedEl.hidden = false;
    skippedEl.textContent = `Skipped (${skippedKeys.join(", ")}): ${run.skipped[skippedKeys[0]]}`;
  } else {
    skippedEl.hidden = true;
  }

  const switcher = $("ab-switcher");
  const grid = $("ab-grid");
  switcher.innerHTML = "";
  grid.innerHTML = "";

  for (const clip of run.clips) {
    // Quick A/B switch button
    const sbtn = document.createElement("button");
    sbtn.type = "button";
    sbtn.className = "btn btn-subtle btn-sm mono";
    sbtn.textContent = `Listen: ${clip.variant}`;
    sbtn.addEventListener("click", () => playVariant(clip.variant));
    switcher.appendChild(sbtn);

    // Clip card
    const card = document.createElement("div");
    card.className = "clip-card";
    const head = document.createElement("div");
    head.className = "clip-head";
    head.innerHTML = `<span class="variant-name">${clip.variant}</span><span class="muted mono">${(clip.size_bytes / 1024).toFixed(1)} KB</span>`;

    const canvas = document.createElement("canvas");
    canvas.className = "wave-canvas";
    const audio = new Audio(clip.audio_url);
    audio.preload = "metadata";

    const controls = document.createElement("div");
    controls.className = "clip-controls";
    const playBtn = document.createElement("button");
    playBtn.type = "button";
    playBtn.className = "btn btn-primary btn-sm";
    playBtn.textContent = "Play";
    const timeEl = document.createElement("span");
    timeEl.className = "muted mono";
    timeEl.textContent = "0.0s";
    const dlLink = document.createElement("a");
    dlLink.className = "btn btn-subtle btn-sm";
    dlLink.href = clip.audio_url;
    dlLink.download = `${clip.variant}-${clip.filename}`;
    dlLink.textContent = "Save";

    controls.append(playBtn, timeEl, dlLink);
    card.append(head, canvas, controls);
    grid.appendChild(card);

    state.audioMap.set(clip.variant, { audio, card, canvas, playBtn, timeEl });

    playBtn.addEventListener("click", () => playVariant(clip.variant, 0));
    canvas.addEventListener("click", (e) => {
      const rect = canvas.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      if (Number.isFinite(audio.duration)) {
        playVariant(clip.variant, frac * audio.duration);
      }
    });
    audio.addEventListener("timeupdate", () => {
      const prog = audio.duration ? audio.currentTime / audio.duration : 0;
      timeEl.textContent = `${audio.currentTime.toFixed(1)}s`;
      drawWaveform(canvas, clip.audio_url, prog);
    });
    audio.addEventListener("ended", () => {
      card.classList.remove("playing");
      playBtn.textContent = "Play";
      state.playingVariant = null;
      drawWaveform(canvas, clip.audio_url, 0);
    });
    drawWaveform(canvas, clip.audio_url, 0);
  }
}

function renderStudioHistory(runs) {
  const list = $("studio-history");
  list.innerHTML = "";
  if (!runs.length) {
    list.innerHTML = '<p class="muted">No studio clips generated yet.</p>';
    return;
  }
  for (const run of runs) {
    const row = document.createElement("div");
    row.className = "session-item";
    const info = document.createElement("div");
    const variants = (run.clips || []).map((c) => c.variant).join(", ");
    info.innerHTML = `<strong>${run.caption}</strong><div class="muted mono">${run.run_id} · variants: ${variants || "none"} · seed ${run.seed}</div>`;
    const loadBtn = document.createElement("button");
    loadBtn.type = "button";
    loadBtn.className = "btn btn-subtle btn-sm";
    loadBtn.textContent = "Load in A/B player";
    loadBtn.addEventListener("click", () => renderActiveRun(run));
    row.append(info, loadBtn);
    list.appendChild(row);
  }
}

function initStudio() {
  $("st-scale").addEventListener("input", () => {
    $("st-scale-val").textContent = Number($("st-scale").value).toFixed(1);
  });

  $("studio-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const variants = Array.from(document.querySelectorAll('input[name="variant"]:checked')).map(
      (el) => el.value
    );
    if (!variants.length) {
      toast("Select at least one variant to generate", "err");
      return;
    }
    const btn = $("btn-generate-ab");
    btn.disabled = true;
    btn.textContent = "Generating…";
    try {
      const run = await api("/api/studio/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          caption: $("st-caption").value,
          lyrics: $("st-lyrics").value,
          duration: parseFloat($("st-duration").value),
          seed: parseInt($("st-seed").value, 10),
          adapter_scale: parseFloat($("st-scale").value),
          variants,
        }),
      });
      renderActiveRun(run);
      toast(`Generated ${run.clips.length} clip(s)`, "ok");
      await refreshAll();
    } catch (err) {
      toast(err.message, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "Generate A/B Comparison";
    }
  });
}

// -- Workspace, Policy & Federation Controls ---------------------------------

async function triggerDemoRound(btn) {
  btn.disabled = true;
  const orig = btn.textContent;
  btn.textContent = "Running round…";
  try {
    const res = await api("/api/demo/round", { method: "POST" });
    renderOverview(res.overview);
    await refreshSharePreview();
    await refreshLogs();
    toast(`Completed local toy DP round #${res.round} (ε=${res.epsilon.toFixed(2)})`, "ok");
  } catch (err) {
    toast(err.message, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = orig;
  }
}

function initControls() {
  $("btn-refresh").addEventListener("click", () => refreshAll().catch((e) => toast(e.message, "err")));
  $("btn-refresh-logs").addEventListener("click", refreshLogs);

  $("workspace-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const data = await api("/api/workspace", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_backend: $("ws-backend").value,
          model_variant: $("ws-variant").value,
          model_root: $("ws-model-root").value,
          client_dir: $("ws-client-dir").value,
          server_output_dir: $("ws-server-dir").value,
        }),
      });
      renderOverview(data);
      await refreshSharePreview();
      toast("Workspace updated", "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("policy-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await api("/api/policy", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          epsilon_budget: parseFloat($("pol-eps").value),
          min_noise_multiplier: parseFloat($("pol-sigma").value),
          max_dp_delta: parseFloat($("pol-delta").value),
          clip_norm: parseFloat($("pol-clip").value),
          allowed_backends: $("pol-backends")
            .value.split(",")
            .map((s) => s.trim())
            .filter(Boolean),
        }),
      });
      toast("Saved client policy to node_config.toml", "ok");
      await refreshAll();
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btn-ensure-identity").addEventListener("click", async () => {
    try {
      const res = await api("/api/federation/identity", { method: "POST" });
      $("pubkey-view").hidden = false;
      $("pubkey-view").textContent = res.public_key;
      toast("ECDSA P-384 identity key ready (0600)", "ok");
      await refreshAll();
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btn-demo-round").addEventListener("click", () => triggerDemoRound($("btn-demo-round")));
  $("btn-studio-demo-round").addEventListener("click", () =>
    triggerDemoRound($("btn-studio-demo-round"))
  );

  $("join-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await api("/api/federation/join", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          superlink: $("fed-superlink").value.trim(),
          ca_cert: $("fed-ca").value.trim(),
          insecure: $("fed-insecure").checked,
          runtime_port: parseInt($("fed-port").value, 10),
        }),
      });
      toast("Joined federation via flower-supernode", "ok");
      await refreshAll();
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btn-leave-fed").addEventListener("click", async () => {
    try {
      await api("/api/federation/leave", { method: "POST" });
      toast("Left federation", "ok");
      await refreshAll();
    } catch (err) {
      toast(err.message, "err");
    }
  });
}

// -- Boot --------------------------------------------------------------------

initTabs();
initSharing();
initStudio();
initControls();
refreshAll().catch((err) => toast(err.message, "err"));
setInterval(() => {
  if (!document.hidden) {
    refreshLogs();
  }
}, 5000);
