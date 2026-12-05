const $ = (id) => document.getElementById(id);
const audio = $("audio");
const LINE = 60;

let picked = null;   // {sample} or {blob, name}
let result = null;
let selected = -1;
let stopAt = null;
let claimIdx = -1;

const fmt = (t) => (t == null ? "?" : t.toFixed(1) + " s");
const pct = (v) => Math.round(v * 100) + "%";

async function loadSamples() {
  const list = await (await fetch("/api/samples")).json();
  const box = $("samples");
  const q = new URLSearchParams(location.search);
  for (const s of list) {
    const b = document.createElement("button");
    b.dataset.file = s.file;
    b.type = "button";
    b.setAttribute("aria-pressed", "false");
    b.innerHTML = `${s.title}<small>${s.note}</small>`;
    b.onclick = () => {
      box.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", "false"));
      b.setAttribute("aria-pressed", "true");
      pick({ sample: s.file, name: s.file }, "/samples/" + s.file);
      $("model").value = s.model;
    };
    box.appendChild(b);
  }
  // ?sample=x.wav&model=small.en&run  loads and checks straight away
  if (q.get("sample")) {
    box.querySelector(`[data-file="${q.get("sample")}"]`)?.click();
    if (q.get("model")) $("model").value = q.get("model");
    if (q.has("run")) $("go").click();
  }
}

function pick(p, url) {
  picked = p;
  audio.src = url;
  $("picked").textContent = p.name;
  $("go").disabled = false;
}

$("file").onchange = (e) => {
  const f = e.target.files[0];
  if (!f) return;
  $("samples").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", "false"));
  pick({ blob: f, name: f.name }, URL.createObjectURL(f));
};

let rec = null;
$("rec").onclick = async () => {
  if (rec) {
    rec.stop();
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    setStatus("Microphone blocked: " + err.message, true);
    return;
  }
  const chunks = [];
  rec = new MediaRecorder(stream);
  rec.ondataavailable = (e) => chunks.push(e.data);
  rec.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());
    const blob = new Blob(chunks, { type: rec.mimeType });
    rec = null;
    $("rec").textContent = "Record";
    $("rec").classList.remove("live");
    pick({ blob, name: "recording." + (blob.type.includes("mp4") ? "m4a" : "webm") }, URL.createObjectURL(blob));
  };
  rec.start();
  $("rec").textContent = "Stop";
  $("rec").classList.add("live");
  setStatus("Recording. Leave a few long pauses.");
};

document.querySelectorAll('input[name="src"]').forEach((r) => {
  r.onchange = () => {
    const paste = document.querySelector('input[name="src"]:checked').value === "paste";
    $("paste").disabled = !paste;
    $("model").disabled = paste;
  };
});

function setStatus(msg, err) {
  $("status").textContent = msg;
  $("status").classList.toggle("err", !!err);
}

$("go").onclick = async () => {
  if (!picked) return;
  const paste = document.querySelector('input[name="src"]:checked').value === "paste";
  const text = $("paste").value.trim();
  if (paste && !text) {
    setStatus("Paste a transcript first, or switch to Whisper.", true);
    return;
  }
  const fd = new FormData();
  if (picked.blob) fd.append("audio", picked.blob, picked.name);
  else fd.append("sample", picked.sample);
  fd.append("model", $("model").value);
  if (paste) fd.append("transcript", text);

  $("go").disabled = true;
  const t0 = performance.now();
  const what = paste ? "Aligning your transcript" : `Transcribing with Whisper ${$("model").value}, then aligning`;
  const tick = setInterval(() => setStatus(`${what}… ${((performance.now() - t0) / 1000).toFixed(0)} s`), 250);
  try {
    const res = await fetch("/api/check", { method: "POST", body: fd });
    const body = await res.json();
    if (!res.ok) throw new Error(body.detail || res.statusText);
    result = body;
    render();
    setStatus(`Done in ${((performance.now() - t0) / 1000).toFixed(1)} s.`);
    if (!paste) $("paste").value = body.transcript;
  } catch (err) {
    setStatus("Failed: " + err.message, true);
  } finally {
    clearInterval(tick);
    $("go").disabled = false;
  }
};

function render() {
  const r = result;
  selected = -1;
  claimIdx = -1;
  $("empty").hidden = true;
  $("strip").hidden = false;
  $("page").hidden = false;
  $("loupe").hidden = true;
  const t = r.timings;
  $("run").textContent = `${r.name} · ${r.duration.toFixed(1)} s · transcript: ${r.source} · whisper ${t.transcribe}s, acoustic ${t.acoustic}s, voice ${t.vad}s, align ${t.align}s`;

  const n = r.words.filter((w) => w.verdict === "unheard").length;
  const u = r.words.filter((w) => w.verdict === "unclear").length;
  $("summary").innerHTML = n
    ? `<b>${n} of ${r.words.length} words</b> have nothing in the audio behind them, in ${r.claims.length} place${r.claims.length > 1 ? "s" : ""}.` +
      (u ? ` ${u} more are unclear.` : "")
    : `<span class="ok">Every word lines up with sound in the audio.</span>` + (u ? ` ${u} unclear.` : "");

  renderLines();
  drawAxis();
  draw();
  if (r.claims.length) {
    claimIdx = 0;
    selectWord(r.claims[0].first, false);
  }
}

function renderLines() {
  const r = result;
  const lines = [];
  let cur = [];
  let len = 0;
  r.words.forEach((w, i) => {
    const l = w.word.length + (cur.length ? 1 : 0);
    if (len + l > LINE && cur.length) {
      lines.push(cur);
      cur = [];
      len = 0;
    }
    cur.push(i);
    len += w.word.length + (cur.length > 1 ? 1 : 0);
  });
  if (cur.length) lines.push(cur);

  const claimAt = {};
  r.claims.forEach((c, k) => {
    const li = lines.findIndex((l) => l.includes(c.first));
    (claimAt[li] = claimAt[li] || []).push(k);
  });

  const box = $("lines");
  box.innerHTML = "";
  document.querySelectorAll(".sheet > .note").forEach((n) => n.remove());
  lines.forEach((idxs, li) => {
    const row = document.createElement("div");
    row.className = "line";
    const num = document.createElement("span");
    num.className = "n";
    num.textContent = li + 1;
    const txt = document.createElement("span");
    txt.className = "t";
    idxs.forEach((i, j) => {
      const w = r.words[i];
      const s = document.createElement("span");
      s.className = "w " + w.verdict;
      s.dataset.i = i;
      s.textContent = w.word;
      s.tabIndex = 0;
      s.onclick = () => selectWord(i, true);
      s.onkeydown = (e) => {
        if (e.key === "Enter") selectWord(i, true);
      };
      if (j) txt.appendChild(document.createTextNode(" "));
      txt.appendChild(s);
    });
    const m = document.createElement("span");
    m.className = "m";
    row.append(num, txt, m);
    box.appendChild(row);
    for (const k of claimAt[li] || []) {
      const c = r.claims[k];
      const b = document.createElement("button");
      b.type = "button";
      b.className = "note";
      b.dataset.line = li;
      const heard = c.heard ? `audio there says "${c.heard.toLowerCase()}"` : "audio there has no words";
      b.textContent = `strike: no voice behind "${trim(c.text)}" (${fmt(c.start)}–${fmt(c.end)}, voice ${pct(c.speech)}); ${heard}`;
      b.onclick = () => playClaim(k);
      if (window.matchMedia("(max-width: 860px)").matches) box.appendChild(b);
      else box.parentElement.appendChild(b);
    }
  });
  placeNotes();
}

// margin notes sit beside their line, pushed down when they'd overlap the one above
function placeNotes() {
  const sheet = document.querySelector(".sheet");
  const rows = $("lines").children;
  let bottom = 0;
  sheet.querySelectorAll(":scope > .note").forEach((n) => {
    const row = rows[+n.dataset.line];
    const m = row.querySelector(".m");
    n.style.left = m.offsetLeft + "px";
    n.style.width = m.offsetWidth + "px";
    const top = Math.max(row.offsetTop + 6, bottom + 8);
    n.style.top = top + "px";
    bottom = top + n.offsetHeight;
  });
  const need = bottom + 28;
  sheet.style.minHeight = need > sheet.scrollHeight ? need + "px" : "";
}

function trim(s) {
  return s.length > 48 ? s.slice(0, 45) + "…" : s;
}

function selectWord(i, play) {
  selected = i;
  document.querySelectorAll(".w.sel").forEach((e) => e.classList.remove("sel"));
  const el = document.querySelector(`.w[data-i="${i}"]`);
  if (el) el.classList.add("sel");
  showLoupe(result.words[i]);
  draw();
  const w = result.words[i];
  if (play && w.start != null) playSpan(w.start, w.end);
}

function showLoupe(w) {
  const box = $("loupe");
  box.hidden = false;
  const bars = [...w.spelled]
    .map((ch, k) => {
      const v = w.letters[k] ?? 0;
      return `<span class="bar ${v < 0.25 ? "low" : ""}" title="${ch} ${pct(v)}"><i style="height:${Math.max(2, v * 30)}px"></i><b>${ch}</b></span>`;
    })
    .join("");
  const verdicts = {
    heard: "letters found in the audio",
    unclear: "speech is there, spelling doesn't match well",
    unheard: w.skipped ? "aligner found nowhere in the audio for it" : "placed on audio with no voice",
    unscored: "nothing to pronounce, not scored",
  };
  box.innerHTML = `
    <div><div class="word ${w.verdict}">${esc(w.word)}</div><div>${verdicts[w.verdict]}</div></div>
    <div class="bars" aria-label="evidence per letter">${bars}</div>
    <dl>
      <dt>where</dt><dd>${fmt(w.start)}–${fmt(w.end)}</dd>
      <dt>letters heard</dt><dd>${w.support == null ? "–" : pct(w.support)}</dd>
      <dt>voice there</dt><dd>${w.speech == null ? "–" : pct(w.speech)}</dd>
      <dt>model heard</dt><dd>${w.heard ? esc(w.heard.toLowerCase()) : "nothing"}</dd>
    </dl>`;
}

function esc(s) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function playSpan(a, b) {
  audio.currentTime = Math.max(0, a - 0.15);
  stopAt = b + 0.15;
  audio.play();
}

function playClaim(k) {
  claimIdx = k;
  const c = result.claims[k];
  selectWord(c.first, false);
  if (c.start != null) playSpan(c.start, c.end);
}

audio.addEventListener("play", loop);
function loop() {
  if (stopAt != null && audio.currentTime >= stopAt) {
    audio.pause();
    stopAt = null;
  }
  markPlaying();
  draw();
  if (!audio.paused) requestAnimationFrame(loop);
}

function markPlaying() {
  if (!result) return;
  const t = audio.currentTime;
  document.querySelectorAll(".w.playing").forEach((e) => e.classList.remove("playing"));
  if (audio.paused) return;
  result.words.forEach((w, i) => {
    if (w.verdict !== "unheard" && w.start != null && t >= w.start && t < w.end) {
      document.querySelector(`.w[data-i="${i}"]`)?.classList.add("playing");
    }
  });
}

const COL = { heard: "#1f1d1a", unclear: "#8a8378", unheard: "#b3261e", unscored: "#d8d0c0" };

function draw() {
  if (!result) return;
  const cv = $("wave");
  const dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth;
  const H = cv.clientHeight;
  cv.width = W * dpr;
  cv.height = H * dpr;
  const g = cv.getContext("2d");
  g.scale(dpr, dpr);
  const r = result;
  const D = r.duration;
  const x = (t) => (t / D) * W;

  const waveH = 86;
  const vadY = waveH + 6;
  const laneY = vadY + 20;

  // struck regions get a wash across the full height so you can see where the claim lives
  for (const c of r.claims) {
    if (c.start == null) continue;
    g.fillStyle = "rgba(179,38,30,0.10)";
    g.fillRect(x(c.start), 0, Math.max(2, x(c.end) - x(c.start)), H);
  }

  const { lo, hi } = r.peaks;
  const n = lo.length;
  g.fillStyle = "#5b564e";
  for (let i = 0; i < n; i++) {
    const px = (i / n) * W;
    const y0 = waveH / 2 - hi[i] * (waveH / 2) * 0.95;
    const y1 = waveH / 2 - lo[i] * (waveH / 2) * 0.95;
    g.fillRect(px, y0, Math.max(1, W / n), Math.max(1, y1 - y0));
  }

  const step = r.vad_step;
  r.vad.forEach((p, i) => {
    g.fillStyle = `rgba(47,93,138,${p})`;
    g.fillRect(x(i * step) + 0, vadY, Math.max(1, x(step)) + 0.5, 14);
  });
  g.font = "11px 'Courier Prime', monospace";
  const lw = g.measureText("voice").width + 6;
  g.fillStyle = "#fbf9f4";
  g.fillRect(W - lw - 2, vadY, lw, 14);
  g.fillStyle = "#5b564e";
  g.fillText("voice", W - lw + 1, vadY + 11);

  r.words.forEach((w, i) => {
    if (w.start == null) return;
    const a = x(w.start);
    const b = Math.max(a + 2, x(w.end));
    const y = laneY + (w.skipped ? 18 : 0);
    g.fillStyle = COL[w.verdict];
    if (w.verdict === "unheard") {
      g.strokeStyle = COL.unheard;
      g.lineWidth = 1;
      g.strokeRect(a + 0.5, y + 0.5, b - a - 1, 14);
      g.save();
      g.beginPath();
      g.rect(a, y, b - a, 15);
      g.clip();
      for (let k = a - 15; k < b; k += 5) {
        g.beginPath();
        g.moveTo(k, y + 15);
        g.lineTo(k + 15, y);
        g.stroke();
      }
      g.restore();
    } else {
      g.fillRect(a, y, b - a, 14);
    }
    if (i === selected) {
      g.strokeStyle = "#2f5d8a";
      g.lineWidth = 2;
      g.strokeRect(a - 1, y - 1, b - a + 2, 16);
    }
  });

  const px = x(audio.currentTime || 0);
  g.fillStyle = "#2f5d8a";
  g.fillRect(px, 0, 1.5, H);
}

function drawAxis() {
  const ax = $("axis");
  ax.innerHTML = "";
  const D = result.duration;
  const every = D > 120 ? 20 : D > 40 ? 5 : 2;
  for (let t = 0; t <= D; t += every) {
    const s = document.createElement("span");
    s.style.left = (t / D) * 100 + "%";
    s.textContent = t + "s";
    ax.appendChild(s);
  }
}

$("wave").onclick = (e) => {
  if (!result) return;
  const rect = e.target.getBoundingClientRect();
  const t = ((e.clientX - rect.left) / rect.width) * result.duration;
  const hit = result.words.findIndex((w) => w.start != null && t >= w.start && t <= w.end);
  if (hit >= 0) selectWord(hit, true);
  else {
    audio.currentTime = t;
    stopAt = null;
    audio.play();
  }
};

document.addEventListener("keydown", (e) => {
  if (!result || e.target.matches("textarea, input, select")) return;
  if (e.key === " ") {
    e.preventDefault();
    if (audio.paused) {
      stopAt = null;
      audio.play();
    } else audio.pause();
  } else if (e.key === "n" || e.key === "p") {
    const n = result.claims.length;
    if (!n) return;
    claimIdx = e.key === "n" ? (claimIdx + 1) % n : (claimIdx - 1 + n) % n;
    playClaim(claimIdx);
  }
});

window.addEventListener("resize", () => {
  draw();
  if (result) renderLines();
});
loadSamples();
