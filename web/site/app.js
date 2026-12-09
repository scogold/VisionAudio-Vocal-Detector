"use strict";
// Vocal Detector web UI. Plain JS, no build step. Talks to web/modal_web.py (see config.js).
(() => {
  const CFG = window.VD_CONFIG || {};
  const API = (CFG.api || "").replace(/\/$/, "");
  const POLL_MS = (CFG.pollSeconds || 5) * 1000;
  let LIMITS = { max_upload_mb: 300, max_clip_s: 300 };

  const $ = (id) => document.getElementById(id);
  const el = (tag, props = {}, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === "style") Object.assign(n.style, v);
      else if (k === "class") n.className = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v);
    }
    for (const c of kids) n.append(c);
    return n;
  };
  const fmt = (t, dec = 1) => {
    if (!isFinite(t)) return "–";
    const s = Math.max(0, t), m = Math.floor(s / 60);
    return `${m}:${(s - m * 60).toFixed(dec).padStart(dec ? 3 + dec : 2, "0")}`;
  };

  const PALETTE = ["#7aa2ff", "#ffb55c", "#5fd3a6", "#ff7ab8", "#c792ff", "#ffd95c", "#5cd6ff", "#ff8f6b",
                   "#a6e05c", "#e0a6ff", "#6be0d0", "#f2a3a3"];
  const SPECIAL = { unknown: "#c9cfdd", crowd: "#8b93a7" };

  // ---------------------------------------------------------------- player abstraction
  // A player maps clip time (the result's seconds) to the underlying media time via `offset`.
  let player = null;   // {kind, getTime(), seek(t, play), aspect, destroy()}
  let objectUrl = null;

  function localPlayer(url, offset) {
    const v = $("video");
    v.hidden = false;
    v.src = url;
    return {
      kind: "local",
      getTime: () => v.currentTime - offset,
      seek: (t, play) => { v.currentTime = Math.max(0, t + offset); if (play) v.play().catch(() => {}); },
      aspect: () => (v.videoWidth && v.videoHeight ? v.videoWidth / v.videoHeight : null),
      destroy: () => { v.pause(); v.removeAttribute("src"); v.load(); v.hidden = true; },
    };
  }

  let ytApi = null;
  function loadYouTubeApi() {
    if (ytApi) return ytApi;
    ytApi = new Promise((resolve, reject) => {
      window.onYouTubeIframeAPIReady = () => resolve(window.YT);
      const s = el("script", { src: "https://www.youtube.com/iframe_api" });
      s.onerror = () => reject(new Error("Couldn't load the YouTube player."));
      document.head.append(s);
    });
    return ytApi;
  }

  async function youtubePlayer(videoId, offset) {
    const YT = await loadYouTubeApi();
    const holder = $("yt");
    holder.hidden = false;
    const target = el("div");
    holder.replaceChildren(target);
    let p = null, ready = false;
    await new Promise((resolve) => {
      p = new YT.Player(target, {
        videoId, width: "100%", height: "100%",
        playerVars: { start: Math.floor(offset), playsinline: 1, rel: 0, modestbranding: 1 },
        events: {
          onReady: () => { ready = true; resolve(); },
          onError: () => {
            holder.replaceChildren(el("p", { class: "yt-err", style: { padding: "20px" } },
              "This video can't be embedded here. ",
              el("a", { href: `https://www.youtube.com/watch?v=${videoId}&t=${Math.floor(offset)}s`, target: "_blank", rel: "noopener" }, "Watch it on YouTube"),
              " (clip starts at the linked time)."));
            resolve();
          },
        },
      });
    });
    return {
      kind: "youtube",
      getTime: () => (ready && p.getCurrentTime ? p.getCurrentTime() - offset : 0),
      seek: (t, play) => { if (!ready) return; p.seekTo(offset + Math.max(0, t), true); if (play) p.playVideo(); },
      aspect: () => null,
      destroy: () => { try { p.destroy(); } catch (e) { /* already gone */ } holder.replaceChildren(); holder.hidden = true; },
    };
  }

  // ---------------------------------------------------------------- result rendering
  let R = null;          // current result
  let lanes = [];        // [{id, color, el}]
  let colorOf = {};
  let rows = [];         // [{seg, tr}]
  let duration = 0;

  function prepare(result) {
    const segs = (result.segments || []).filter((s) => s.end > s.start).sort((a, b) => a.start - b.start || a.end - b.end);
    const sungBy = {};
    for (const s of segs) sungBy[s.person] = (sungBy[s.person] || 0) + (s.label === "speech" ? 0.001 : 1) * (s.end - s.start);
    const ids = Object.keys(sungBy).sort((a, b) => {
      const sp = (x) => (x === "unknown" || x === "crowd" ? 1 : 0);
      return sp(a) - sp(b) || sungBy[b] - sungBy[a];
    });
    colorOf = {};
    ids.forEach((id, i) => { colorOf[id] = SPECIAL[id] || PALETTE[i % PALETTE.length]; });
    const perf = Object.fromEntries((result.performers || []).map((p) => [p.id, p]));
    duration = (result.video && result.video.duration_s) || Math.max(0, ...segs.map((s) => s.end));
    return { segs, ids, perf, sungBy };
  }

  function personLabel(id, perf) {
    if (id === "unknown") return "unknown";
    if (id === "crowd") return "crowd";
    const p = perf[id];
    return p && p.stage_position && p.stage_position !== "unknown" ? `${id} · ${p.stage_position}` : id;
  }
  function what(s) {
    if (s.label === "speech") return "speech";
    if (s.label === "crowd_sing") return "crowd singing";
    return s.role && s.role !== "unknown" ? `sing (${s.role})` : "sing";
  }
  function segStyle(s) {
    const c = colorOf[s.person];
    if (s.label === "speech") return {};
    if (s.role === "harmony") return { background: `repeating-linear-gradient(135deg, ${c} 0 3px, transparent 3px 6px)`, border: `1px solid ${c}` };
    return { background: c };
  }

  function renderResult(result, title) {
    R = result;
    const { segs, ids, perf, sungBy } = prepare(result);
    R._segs = segs; R._perf = perf;
    $("results").hidden = false;
    $("result-title").textContent = title;

    // timeline
    const tl = $("timeline");
    tl.replaceChildren();
    lanes = [];
    for (const id of ids) {
      const track = el("div", { class: "lane-track", role: "slider", tabindex: "0", "aria-label": `Timeline for ${id}`,
                                "aria-valuemin": "0", "aria-valuemax": String(Math.round(duration)) });
      for (const s of segs.filter((x) => x.person === id)) {
        track.append(el("div", {
          class: `seg ${s.label === "speech" ? "speech" : s.role || ""}`,
          title: `${fmt(s.start)}–${fmt(s.end)} ${what(s)}`,
          style: { left: `${(100 * s.start) / duration}%`, width: `${(100 * (s.end - s.start)) / duration}%`, ...segStyle(s) },
        }));
      }
      const p = perf[id];
      const name = el("div", { class: "lane-name", title: p ? p.desc : id },
        el("i", { class: "dot", style: { background: colorOf[id] } }), id,
        el("span", { class: "pos" }, personLabel(id, perf).slice(id.length)));
      const lane = el("div", { class: "lane" }, name, track);
      tl.append(lane);
      lanes.push({ id, track });
    }
    const axis = el("div", { class: "axis" }, el("div"));
    const at = el("div", { class: "axis-track" });
    const step = duration > 600 ? 120 : duration > 240 ? 60 : duration > 90 ? 30 : duration > 30 ? 10 : 5;
    for (let t = 0; t <= duration; t += step) at.append(el("span", { style: { left: `${(100 * t) / duration}%` } }, fmt(t, 0)));
    axis.append(at);
    tl.append(axis);
    const head = el("div", { class: "playhead", id: "playhead" });
    tl.append(head);
    for (const { track } of lanes) {
      track.addEventListener("click", (e) => {
        const r = track.getBoundingClientRect();
        if (player) player.seek(((e.clientX - r.left) / r.width) * duration, false);
      });
      track.addEventListener("keydown", (e) => {
        if (!player) return;
        const d = e.key === "ArrowRight" ? 5 : e.key === "ArrowLeft" ? -5 : 0;
        if (d) { player.seek(Math.min(duration, Math.max(0, player.getTime() + d)), false); e.preventDefault(); }
      });
    }

    // table
    const body = $("seg-body");
    body.replaceChildren();
    rows = segs.map((s) => {
      const tr = el("tr", { tabindex: "0" },
        el("td", { class: "mono" }, fmt(s.start)), el("td", { class: "mono" }, fmt(s.end)),
        el("td", {}, el("span", { style: { display: "inline-flex", alignItems: "center", gap: "6px" } },
          el("i", { class: "dot", style: { background: colorOf[s.person] } }), personLabel(s.person, perf))),
        el("td", {}, what(s)),
        el("td", {}, s.confidence != null ? s.confidence.toFixed(2) : "–"),
        el("td", {}, s.on_screen || "–"));
      const go = () => player && player.seek(s.start, true);
      tr.addEventListener("click", go);
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { go(); e.preventDefault(); } });
      body.append(tr);
      return { seg: s, tr };
    });
    $("seg-count").textContent = String(segs.length);

    // summary
    const sing = segs.filter((s) => s.label === "sing");
    const sungTotal = union(sing).toFixed(0);
    const singers = ids.filter((id) => id !== "unknown" && id !== "crowd" && sing.some((s) => s.person === id));
    const speech = union(segs.filter((s) => s.label === "speech"));
    const rt = result.generator && result.generator.params && result.generator.params.runtime_s;
    $("summary").textContent =
      `Singing in ${sungTotal} s of ${duration.toFixed(0)} s, by ${singers.length} detected performer${singers.length === 1 ? "" : "s"}` +
      `${speech ? `; ${speech.toFixed(0)} s of speech` : ""}.` + (rt ? ` Processed in ${rt.toFixed(0)} s on the GPU.` : "");

    $("results").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  }

  function union(segs) {
    const iv = segs.map((s) => [s.start, s.end]).sort((a, b) => a[0] - b[0]);
    let tot = 0, cs = -1, ce = -1;
    for (const [a, b] of iv) {
      if (a > ce) { if (ce > cs) tot += ce - cs; cs = a; ce = b; } else ce = Math.max(ce, b);
    }
    if (ce > cs) tot += ce - cs;
    return tot;
  }

  // ---------------------------------------------------------------- per-frame updates
  let lastNowKey = "";
  function tick() {
    requestAnimationFrame(tick);
    if (!R || !player) return;
    const t = player.getTime();
    const head = $("playhead");
    if (head && lanes.length) {
      const tr = lanes[0].track, tl = $("timeline");
      const x = tr.offsetLeft + tr.offsetWidth * Math.min(1, Math.max(0, t / duration));
      head.style.left = `${x}px`;
      head.style.display = t >= 0 && t <= duration ? "" : "none";
    }
    $("now-time").textContent = fmt(t);
    const active = R._segs.filter((s) => s.start <= t && t < s.end);
    const key = active.map((s) => s.id).join(",");
    if (key !== lastNowKey) {
      lastNowKey = key;
      const ul = $("now-list");
      ul.replaceChildren(...(active.length ? active.map((s) => el("li", {},
        el("i", { class: "dot", style: { background: colorOf[s.person] } }),
        `${personLabel(s.person, R._perf)}: ${what(s)}`)) : [el("li", { class: "muted" }, "No vocals")]));
      const ids = new Set(active.map((s) => s.id));
      for (const { seg, tr } of rows) tr.classList.toggle("active", ids.has(seg.id));
    }
    drawOverlay(active);
  }

  function drawOverlay(active) {
    const c = $("overlay"), stage = $("stage");
    const dpr = window.devicePixelRatio || 1;
    const W = stage.clientWidth, H = stage.clientHeight;
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    const g = c.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    if (!R) return;
    // where the picture sits inside the 16:9 stage (letterboxed, object-fit: contain)
    const v = R.video || {};
    const ar = (player && player.aspect()) || (v.width && v.height ? v.width / v.height : 16 / 9);
    let cw = W, ch = W / ar;
    if (ch > H) { ch = H; cw = H * ar; }
    const cx = (W - cw) / 2, cy = (H - ch) / 2;
    g.font = "600 13px Inter, system-ui, sans-serif";
    for (const s of active) {
      if (!s.bbox || s.label === "speech") continue;
      const [x, y, w, h] = s.bbox;
      const px = cx + x * cw, py = cy + y * ch, pw = w * cw, ph = h * ch;
      const col = colorOf[s.person];
      g.lineWidth = s.role === "harmony" ? 2 : 3;
      g.setLineDash(s.role === "harmony" ? [6, 4] : []);
      g.strokeStyle = col;
      g.strokeRect(px, py, pw, ph);
      g.setLineDash([]);
      const label = `${s.person} ${s.role === "harmony" ? "harmony" : "singing"}`;
      const tw = g.measureText(label).width + 10;
      const ly = py > 20 ? py - 20 : py + ph;
      g.fillStyle = col;
      g.fillRect(px, ly, tw, 20);
      g.fillStyle = "#0a0f1f";
      g.fillText(label, px + 5, ly + 14);
    }
  }

  async function show(result, title, makePlayer) {
    if (player) player.destroy();
    player = null;
    renderResult(result, title);
    player = await makePlayer();
  }

  // ---------------------------------------------------------------- demos
  async function loadDemos() {
    const ul = $("demos");
    try {
      const list = await (await fetch("demos/index.json", { cache: "no-cache" })).json();
      for (const d of list) {
        const b = el("button", {}, d.title, el("span", {}, "5 min"));
        b.addEventListener("click", async () => {
          b.disabled = true;
          try {
            const res = await (await fetch(`demos/${d.id}.json`, { cache: "no-cache" })).json();
            await show(res, `Example: ${d.title}`, () => youtubePlayer(d.youtube_id, d.start));
          } catch (e) {
            setStatus(`<span class="err">Couldn't load that example: ${esc(e.message)}</span>`);
          } finally { b.disabled = false; }
        });
        ul.append(el("li", {}, b));
      }
    } catch (e) {
      ul.append(el("li", { class: "muted" }, "Examples unavailable."));
    }
  }

  // ---------------------------------------------------------------- upload + job
  let file = null, fileDuration = null;
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const setStatus = (html) => { $("status").innerHTML = html; };

  function pickFile(f) {
    if (!f) return;
    file = f; fileDuration = null;
    $("drop-text").textContent = `${f.name} (${(f.size / 1048576).toFixed(0)} MB)`;
    setStatus("");
    if (f.size > LIMITS.max_upload_mb * 1048576) {
      setStatus(`<span class="err">That file is ${(f.size / 1048576).toFixed(0)} MB; the limit is ${LIMITS.max_upload_mb} MB. Trim or compress it first.</span>`);
      $("run").disabled = true; $("trim").hidden = true;
      return;
    }
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(f);
    const probe = document.createElement("video");
    probe.preload = "metadata";
    probe.onloadedmetadata = () => {
      fileDuration = probe.duration;
      $("start").value = "0";
      $("end").value = Math.min(fileDuration, LIMITS.max_clip_s).toFixed(1);
      validateTrim();
    };
    probe.onerror = () => { $("end").value = ""; validateTrim(); };
    probe.src = objectUrl;
    $("trim").hidden = false;
    validateTrim();
  }

  function trimValues() {
    const s = parseFloat($("start").value) || 0;
    const eRaw = parseFloat($("end").value);
    const e = isFinite(eRaw) ? eRaw : fileDuration;
    return { s, e };
  }

  function validateTrim() {
    const note = $("trim-note");
    const { s, e } = trimValues();
    let msg = "", ok = !!file;
    if (fileDuration == null && !isFinite(parseFloat($("end").value))) {
      msg = "Your browser can't preview this format; set an end time (max 5 min after start) and the server will check it.";
      ok = false;
    } else if (!(e > s)) { msg = "End must be after start."; ok = false; }
    else if (e - s > LIMITS.max_clip_s + 0.05) { msg = `That's ${fmt(e - s, 0)}; the limit is ${fmt(LIMITS.max_clip_s, 0)}. Shorten the range.`; ok = false; }
    else if (e - s < 3) { msg = "Pick at least 3 seconds."; ok = false; }
    else {
      msg = `Will analyze ${fmt(s, 1)}–${fmt(e, 1)} (${(e - s).toFixed(0)} s)` +
        (fileDuration && fileDuration > LIMITS.max_clip_s + 0.05 ? `. The full video is ${fmt(fileDuration, 0)}, so it's capped at 5 minutes; move the range to pick a different part.` : ".");
    }
    note.textContent = msg;
    note.classList.toggle("bad", !ok && !!file);
    $("run").disabled = !ok;
  }

  function upload(form, onProgress) {
    return new Promise((resolve, reject) => {
      const x = new XMLHttpRequest();
      x.open("POST", `${API}/jobs`);
      x.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
      x.onload = () => {
        let body = null;
        try { body = JSON.parse(x.responseText); } catch (e) { /* not JSON */ }
        if (x.status >= 200 && x.status < 300 && body && body.job_id) resolve(body);
        else reject(new Error((body && body.detail) || `Upload failed (HTTP ${x.status}).`));
      };
      x.onerror = () => reject(new Error("Network error while uploading. Check your connection and try again."));
      x.send(form);
    });
  }

  async function run() {
    if (!file) return;
    const { s, e } = trimValues();
    const trimmed = s > 0 || (fileDuration ? e < fileDuration - 0.05 : true);
    const form = new FormData();
    form.append("file", file, file.name);
    if (trimmed) { form.append("start", s.toFixed(2)); form.append("end", e.toFixed(2)); }
    $("run").disabled = true;
    setStatus(`Uploading… <div class="bar"><i id="pbar"></i></div>`);
    let job;
    try {
      job = await upload(form, (f) => { const b = $("pbar"); if (b) b.style.width = `${(100 * f).toFixed(0)}%`; });
    } catch (err) {
      setStatus(`<span class="err">${esc(err.message)}</span>`);
      validateTrim(); refreshQuota();
      return;
    }
    refreshQuota();
    const t0 = Date.now();
    const offset = trimmed ? s : 0;
    const url = objectUrl;
    for (;;) {
      const el_ = Math.round((Date.now() - t0) / 1000);
      setStatus(`Analyzing ${Math.round(job.clip_s)} s of video… ${fmt(el_, 0)} elapsed` +
        `<div class="bar indet"><i></i></div><span class="small muted">Separating vocals, reading pitch, finding faces. ` +
        `Keep this tab open; the result appears here.</span>`);
      await new Promise((r) => setTimeout(r, POLL_MS));
      let st;
      try {
        const r = await fetch(`${API}/jobs/${encodeURIComponent(job.job_id)}`);
        st = await r.json();
        if (!r.ok) throw new Error(st.detail || `HTTP ${r.status}`);
      } catch (err) {
        if (Date.now() - t0 > 40 * 60 * 1000) { setStatus(`<span class="err">Lost track of the job: ${esc(err.message)}</span>`); break; }
        continue; // transient; keep polling
      }
      if (st.status === "running") continue;
      if (st.status === "error") { setStatus(`<span class="err">The detector failed on this video: ${esc(st.error)}</span>`); break; }
      setStatus(`Done in ${fmt((Date.now() - t0) / 1000, 0)}.`);
      st.result.clip_id = file.name.replace(/\.[^.]+$/, "");
      await show(st.result, `Your video: ${file.name}`, async () => {
        const p = localPlayer(url, offset);
        p.seek(0, false);
        return p;
      });
      break;
    }
    validateTrim();
  }

  async function refreshQuota() {
    const q = $("quota");
    if (!API) { q.textContent = "backend not configured."; return; }
    try {
      const L = await (await fetch(`${API}/limits`)).json();
      LIMITS = L;
      document.querySelectorAll("[data-limit]").forEach((n) => {
        const k = n.dataset.limit;
        n.textContent = k === "max_clip_s" ? `${Math.round(L[k] / 60)} minutes` : String(L[k]);
      });
      q.textContent = `${L.jobs_today} of ${L.max_jobs_per_day} jobs used today (UTC), ${L.max_jobs_per_ip_per_day} per visitor, ` +
        `${L.active_jobs} of ${L.max_active_jobs} GPU slots busy.`;
    } catch (e) {
      q.textContent = "couldn't reach the backend right now; examples still work.";
    }
  }

  // ---------------------------------------------------------------- wiring
  $("file").addEventListener("change", (e) => pickFile(e.target.files[0]));
  const drop = $("drop");
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); pickFile(e.dataTransfer.files[0]); });
  $("start").addEventListener("input", validateTrim);
  $("end").addEventListener("input", validateTrim);
  $("run").addEventListener("click", run);
  $("download").addEventListener("click", () => {
    if (!R) return;
    const { _segs, _perf, ...clean } = R;
    const a = el("a", { href: URL.createObjectURL(new Blob([JSON.stringify(clean, null, 1)], { type: "application/json" })),
                        download: `${(clean.clip_id || "result").replace(/[^\w.-]/g, "_")}.vocals.json` });
    document.body.append(a); a.click(); a.remove();
  });

  loadDemos();
  refreshQuota();
  requestAnimationFrame(tick);
})();
