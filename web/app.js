const $ = (id) => document.getElementById(id);
const audio = $("audio");

let picked = null; // {sample, name, note} or {blob, name}
let source = "whisper";
let result = null;
let selected = -1;
let stopAt = null;
let flagIdx = -1;
let whisperText = "", whisperSegments = null;

const sec = (t) => (t == null ? "?" : t.toFixed(1) + "s");
const pct = (v) => Math.round(v * 100) + "%";
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const query = new URLSearchParams(location.search);

async function loadModels() {
  const have = await (await fetch("/api/models")).json();
  for (const o of [...$("model").options]) if (!have.includes(o.value)) o.remove();
}

// numbers from eval/primock/HELDOUT.md, Whisper tiny on 42 consultations never used for tuning
async function loadInfo() {
  const info = await (await fetch("/api/info")).json();
  $("howSecond").hidden = !info.second_opinion;
  const [caught, alarms] = info.second_opinion ? [9, 6] : [6, 7];
  $("howClinic").textContent =
    `On 42 mock consultations with real doctors and actor patients (PriMock57, 6.2 hours) that were never used to tune it, Whisper tiny made up 10 passages. ` +
    `This demo's settings catch ${caught} of them, with about ${alarms} false alarms per hour of talk.` +
    // eval/primock/BASELINES.md
    ` The obvious shortcut, running a second speech recognizer and striking every word it didn't also write, catches 9 or 10 of them too, but raises 26 false alarms an hour even when it only strikes runs of 3 or more words, and 329 when it strikes single words.` +
    (info.second_opinion ? ` Genuine conversation is harder: on 56 real, unscripted recordings (Santa Barbara Corpus, 21.8 hours, busy rooms and two real medical visits) it caught 8 of 14 made-up passages in a hand-checked sample, with about 12 false alarms an hour.` : "");
}

fetch("/api/warm").catch(() => {});

async function loadSamples() {
  const list = await (await fetch("/api/samples")).json();
  const box = $("samples");
  for (const s of list) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "sample";
    b.dataset.file = s.file;
    b.setAttribute("aria-pressed", "false");
    b.innerHTML = `<b>${esc(s.short)}</b><span>${esc(s.note)}</span>`;
    b.onclick = () => {
      pressSample(b);
      pick({ sample: s.file, name: s.short, saved: s.saved }, "/samples/" + s.file);
      $("model").value = s.model;
    };
    box.appendChild(b);
  }
  // ?sample=x.wav&model=small.en&run[&check][&flag=0]
  // run stops at Whisper's transcript; run&check goes on to the check
  if (query.get("sample")) {
    start(query.get("sample"), query.get("model"), query.has("run"), query.has("check"));
  }
}

let autoCheck = false;
let showFlag = false;

function start(file, model, run, check) {
  $("samples").querySelector(`[data-file="${file}"]`)?.click();
  if (model) $("model").value = model;
  autoCheck = check;
  if (run) $("go").click();
}

$("try").onclick = () => {
  showFlag = true;
  $("try").disabled = true;
  document.querySelector('[data-src="whisper"]').click();
  start("child_dose.wav", "tiny.en", true, true);
};

function pressSample(b) {
  $("samples").querySelectorAll(".sample").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
}

function pick(p, url) {
  picked = p;
  audio.src = url;
  $("picked").classList.add("on");
  $("pickedName").textContent = p.name;
  $("pickedNote").textContent = p.note || "";
  $("go").disabled = false;
  setStatus("");
}

$("preview").onclick = () => {
  if (audio.paused) {
    stopAt = null;
    audio.play();
  } else audio.pause();
};
audio.addEventListener("play", () => ($("preview").innerHTML = "&#10074;&#10074;"));
audio.addEventListener("pause", () => ($("preview").innerHTML = "&#9654;"));

$("file").onchange = (e) => {
  const f = e.target.files[0];
  if (!f) return;
  pressSample(null);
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
    setStatus("Couldn't use the microphone: " + err.message, true);
    return;
  }
  const chunks = [];
  rec = new MediaRecorder(stream);
  rec.ondataavailable = (e) => chunks.push(e.data);
  rec.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());
    const blob = new Blob(chunks, { type: rec.mimeType });
    rec = null;
    $("rec").textContent = "record yourself";
    $("rec").classList.remove("live");
    pressSample(null);
    const ext = blob.type.includes("mp4") ? "m4a" : "webm";
    pick({ blob, name: "Your recording", note: "" }, URL.createObjectURL(blob));
    picked.file = "recording." + ext;
  };
  rec.start();
  $("rec").textContent = "stop recording";
  $("rec").classList.add("live");
  setStatus("Recording. Talk, and leave a couple of long pauses.");
};

const sourceButtons = document.querySelectorAll("[data-src]");
sourceButtons.forEach((b) => {
  b.onclick = () => {
    source = b.dataset.src;
    sourceButtons.forEach((x) => x.setAttribute("aria-checked", String(x === b)));
    $("pasteOpt").hidden = source !== "paste";
    $("go").textContent = source === "whisper" ? "Transcribe with Whisper" : "Check transcript";
    if (source === "paste") $("paste").focus();
  };
});

const viewButtons = document.querySelectorAll("[data-view]");
viewButtons.forEach((b) => {
  b.onclick = () => {
    const clean = b.dataset.view === "clean";
    viewButtons.forEach((x) => x.setAttribute("aria-checked", String(x === b)));
    $("prose").hidden = clean;
    $("key").hidden = clean;
    $("clean").hidden = !clean;
    const fixed = clean && result?.words.some((w) => w.suggest && w.suggest_kind !== "number");
    $("viewHint").textContent = clean ? (fixed ? "Made-up words removed, medicine names fixed" : "Made-up words removed") : (matchMedia("(pointer: coarse)").matches ? "Tap" : "Click") + " any word to hear it";
    hidePop();
  };
});

function setStatus(msg, err) {
  $("status").textContent = msg;
  $("status").classList.toggle("err", !!err);
}

// Decode uploads and recordings in the browser and send 16 kHz mono WAV, so the
// server never needs ffmpeg. Falls back to the original file if decoding fails.
const LIMIT = ["localhost", "127.0.0.1"].includes(location.hostname) ? Infinity : 120;

async function toWav(blob) {
  try {
    const ctx = new AudioContext();
    const decoded = await ctx.decodeAudioData(await blob.arrayBuffer());
    ctx.close();
    // the hosted demo takes about 4 MB a request, so long recordings are cut to their first 2 minutes
    const n = Math.ceil(Math.min(decoded.duration, LIMIT) * 16000);
    if (decoded.duration > LIMIT) picked.name += ` (first ${LIMIT / 60} of ${Math.round(decoded.duration / 60)} minutes)`;
    if (decoded.duration > LIMIT) $("pickedNote").textContent = `Long recording: this online demo checks the first ${LIMIT / 60} minutes. Run it locally for the whole file.`;
    const off = new OfflineAudioContext(1, n, 16000);
    const src = off.createBufferSource();
    src.buffer = decoded;
    src.connect(off.destination);
    src.start();
    const x = (await off.startRendering()).getChannelData(0);
    const out = new DataView(new ArrayBuffer(44 + x.length * 2));
    const str = (o, t) => [...t].forEach((c, i) => out.setUint8(o + i, c.charCodeAt(0)));
    str(0, "RIFF"); out.setUint32(4, 36 + x.length * 2, true); str(8, "WAVEfmt ");
    out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true);
    out.setUint32(24, 16000, true); out.setUint32(28, 32000, true);
    out.setUint16(32, 2, true); out.setUint16(34, 16, true);
    str(36, "data"); out.setUint32(40, x.length * 2, true);
    x.forEach((v, i) => out.setInt16(44 + i * 2, Math.max(-1, Math.min(1, v)) * 32767, true));
    return new Blob([out], { type: "audio/wav" });
  } catch {
    return blob;
  }
}

async function audioForm() {
  const fd = new FormData();
  if (picked.blob) {
    picked.wav ??= await toWav(picked.blob);
    const name = picked.wav === picked.blob ? picked.file || picked.name : "upload.wav";
    fd.append("audio", picked.wav, name);
  } else fd.append("sample", picked.sample);
  fd.append("model", $("model").value);
  return fd;
}

async function post(url, fd, button, status, what) {
  button.disabled = true;
  const t0 = performance.now();
  const say = (msg, err) => {
    status.textContent = msg;
    status.classList.toggle("err", !!err);
  };
  const tick = setInterval(() => say(`${what}… ${Math.round((performance.now() - t0) / 1000)}s`), 250);
  try {
    const res = await fetch(url, { method: "POST", body: fd });
    const body = await res.json().catch(() => ({
      detail: res.status === 413 ? "the file is too big for the online demo. Try a recording under 2 minutes." : `the server had a problem (${res.status})`,
    }));
    if (!res.ok) throw new Error(body.detail || res.statusText);
    say("");
    return body;
  } catch (err) {
    say("That didn't work: " + err.message, true);
    return null;
  } finally {
    clearInterval(tick);
    button.disabled = false;
  }
}

function modelName() {
  return "Whisper";
}

$("go").onclick = async () => {
  if (!picked) return;
  if (source === "paste") {
    const text = $("paste").value.trim();
    if (!text) return setStatus("Paste a transcript first, or let Whisper transcribe it.", true);
    return runCheck(text, "your transcript", $("go"), $("status"));
  }
  // Whisper's output shifts a little from one computer to another, and on the hosted
  // server it doesn't repeat this sample's line. The sample keeps the laptop run's output.
  const saved = picked.saved;
  const body = saved
    ? { ...saved, duration: audio.duration || 0, seconds: null }
    : await post("/api/transcribe", await audioForm(), $("go"), $("status"), `${modelName()} is transcribing`);
  $("try").disabled = false;
  if (!body) return (showFlag = autoCheck = false);
  whisperText = body.transcript;
  whisperSegments = body.segments || null;
  $("paste").value = body.transcript;
  $("setup").hidden = $("hero").hidden = true;
  $("stage").hidden = false;
  $("stageLine").textContent = saved
    ? `${picked.name}. Whisper base.en's transcript, saved from a run on a laptop (Whisper's output varies a little between computers).`
    : `${picked.name}, ${body.duration.toFixed(0)} seconds. ${modelName()} took ${body.seconds}s`;
  $("plain").textContent = body.transcript || "(Whisper heard nothing.)";
  window.scrollTo({ top: 0 });
  if (autoCheck) {
    autoCheck = false;
    $("verify").click();
  }
};

$("verify").onclick = () => runCheck(whisperText, "transcribed by " + modelName(), $("verify"), $("stageStatus"));

async function runCheck(text, from, button, status) {
  const fd = await audioForm();
  fd.append("transcript", text);
  if (text === whisperText && whisperSegments) fd.append("segments", JSON.stringify(whisperSegments));
  const n = text.split(/\s+/).length;
  const body = await post("/api/check", fd, button, status, `Earwitness is checking ${n} words against the audio`);
  const flag = showFlag;
  showFlag = false;
  if (!body) return;
  result = body;
  result.label = picked.name;
  result.from = from;
  showReport();
  if (flag && result.claims.length) {
    document.querySelector(`.w[data-i="${result.claims[0].first}"]`)?.scrollIntoView({ block: "center" });
  }
}

$("back").onclick = () => {
  audio.pause();
  $("stage").hidden = true;
  $("setup").hidden = $("hero").hidden = false;
  window.scrollTo({ top: 0 });
};

$("again").onclick = () => {
  audio.pause();
  hidePop();
  $("report").hidden = true;
  $("setup").hidden = $("hero").hidden = false;
  window.scrollTo({ top: 0 });
};


function showReport() {
  const r = result;
  selected = -1;
  flagIdx = -1;
  $("setup").hidden = $("hero").hidden = true;
  $("stage").hidden = true;
  $("report").hidden = false;
  viewButtons[0].click();
  $("sourceLine").textContent = `${r.label}, ${r.duration.toFixed(0)} seconds, ${r.from}`;
  $("step2").hidden = !r.from.startsWith("transcribed");

  const bad = r.words.filter((w) => w.verdict === "unheard").length;
  const unclear = r.words.filter((w) => w.verdict === "unclear").length;
  const n = r.claims.length;
  const v = $("verdict");
  if (n) {
    v.className = "verdict";
    v.innerHTML = `<span class="n">${n === 1 ? "One passage" : n + " passages"}</span> in this transcript ${n === 1 ? "has" : "have"} no sound behind ${n === 1 ? "it" : "them"}.`;
    $("verdictSub").textContent =
      `${bad} of ${r.words.length} words don't appear anywhere in the recording. Listen to each one before trusting this transcript.` +
      (unclear ? ` ${unclear} more ${unclear === 1 ? "word is" : "words are"} unclear.` : "") + doseLine(r);
  } else {
    v.className = "verdict ok";
    v.textContent = "Every word is backed by the recording.";
    $("verdictSub").textContent = (unclear
      ? `${unclear} ${unclear === 1 ? "word is" : "words are"} unclear: there's speech there, but it doesn't clearly spell the word. Worth a listen.`
      : "Each word lines up with someone speaking.") + doseLine(r);
  }

  renderProse();
  renderClean();
  renderFindings();
  drawAxis();
  draw();
  window.scrollTo({ top: 0 });
  const f = query.get("flag");
  if (f != null && r.claims[+f]) {
    flagIdx = +f;
    document.querySelector(`.finding[data-k="${f}"]`)?.classList.add("on");
    selectWord(r.claims[+f].first, false);
  }
}

function renderProse() {
  const box = $("prose");
  box.innerHTML = "";
  result.words.forEach((w, i) => {
    const s = document.createElement("span");
    s.className = "w " + w.verdict;
    s.dataset.i = i;
    s.textContent = w.word;
    s.tabIndex = 0;
    s.onclick = (e) => {
      e.stopPropagation();
      selectWord(i, true);
    };
    s.onkeydown = (e) => {
      if (e.key === "Enter") selectWord(i, true);
    };
    if (i) {
      // keep a struck run as one continuous highlight
      const joined = w.verdict === "unheard" && result.words[i - 1].verdict === "unheard";
      const gap = document.createElement("span");
      gap.textContent = " ";
      if (joined) gap.className = "gap-bad";
      box.appendChild(gap);
    }
    box.appendChild(s);
  });
}

// a questioned dose matters more than anything else on the page, so the summary names it
function doseLine(r) {
  const d = r.words.map((w, i) => [w, r.words[i + 1]]).filter(([w]) => w.suggest_kind === "number");
  return d.map(([w, u]) => ` The dose "${w.word} ${u ? u.word.replace(/[.,;:!?]+$/, "") : ""}" is probably ${w.suggest}: listen before giving it.`).join("");
}

function renderClean() {
  const kept = result.words.filter((w) => w.verdict !== "unheard").map((w) =>
    // a dose number is never swapped silently: keep what was written and show the likely one
    w.suggest_kind === "number" ? `${w.word} [${w.suggest}?]` : w.suggest || w.word);
  $("clean").textContent = kept.join(" ");
}

// The corrected transcript as a text file, with what was taken out or questioned
// listed underneath, so the record keeps a trace of every change.
const clock = (t) => (t == null ? "?" : `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`);

function download() {
  const kept = result.words.filter((w) => w.verdict !== "unheard").map((w) =>
    w.suggest_kind === "number" ? `${w.word} [${w.suggest}?]` : w.suggest || w.word);
  const lines = ["Corrected transcript", "", kept.join(" "), ""];
  const notes = [];
  for (const c of result.claims) notes.push([c.start, `${clock(c.start)}  Removed: "${c.text.replace(/[.,]$/, "")}". ${whatsThere(c)}`]);
  for (const w of result.words.filter((w) => w.suggest)) {
    notes.push([w.start, w.suggest_kind === "number"
      ? `${clock(w.start)}  "${w.word}" may be "${w.suggest}". Listen before trusting this dose.`
      : `${clock(w.start)}  "${w.word}" changed to "${w.suggest}", which fits the sound better.`]);
  }
  if (notes.length) lines.push("Changes (times are in the recording)", "", ...notes.sort((x, y) => x[0] - y[0]).map((n) => n[1]), "");
  lines.push("Checked by Earwitness against the audio. Removed text had no matching speech. Listen to anything that matters.");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/plain" }));
  a.download = "transcript-checked.txt";
  a.click();
  URL.revokeObjectURL(a.href);
}
$("save").onclick = download;

function whatsThere(c) {
  let s;
  if (c.heard) s = `The speech model only heard "${c.heard.toLowerCase()}" there.`;
  else if (c.speech < 0.1) s = "Nobody is talking there.";
  else s = "The speech model heard no words there.";
  if (c.second != null) s += c.second ? ` A second model heard "${c.second.toLowerCase()}".` : " A second model heard nothing either.";
  return s;
}

function renderFindings() {
  const box = $("findings");
  box.innerHTML = "";
  const n = result.claims.length;
  const drugs = result.words.map((w, i) => [w, i]).filter(([w]) => w.suggest);
  $("findingsHead").textContent = n || drugs.length ? "What to check" : "Nothing flagged";
  if (!n && !drugs.length) {
    box.innerHTML = `<div class="none">No passage in this transcript is missing from the audio. Try pasting the transcript with a sentence of your own added, and check again.</div>`;
    return;
  }
  const order = [...drugs.filter(([w]) => w.suggest_kind === "number"), ...drugs.filter(([w]) => w.suggest_kind !== "number")];
  const word = (w, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "finding drug";
    b.dataset.i = i;
    b.innerHTML = `<span class="pb" aria-hidden="true">&#9654;</span>
      <span><q>${esc(w.word)}</q> is probably <b>${esc(w.suggest)}</b>
      <span class="when">${sec(w.start)}</span>
      <span class="why">${w.suggest_kind === "number" ? `A dose number. "${esc(w.suggest)}" fits the sound better, so listen before trusting it.` : `Not a word. "${esc(w.suggest)}" fits the sound better.`}</span></span>`;
    b.onclick = () => selectWord(i, true);
    box.appendChild(b);
  };
  // a questioned dose goes first, it's the one that can hurt someone
  for (const [w, i] of order) if (w.suggest_kind === "number") word(w, i);
  result.claims.forEach((c, k) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "finding";
    b.dataset.k = k;
    b.innerHTML = `<span class="pb" aria-hidden="true">&#9654;</span>
      <span><q>${esc(c.text)}</q>
      <span class="when">${sec(c.start)} – ${sec(c.end)}</span>
      <span class="why">${esc(whatsThere(c))}</span></span>`;
    b.onclick = () => playFlag(k);
    box.appendChild(b);
  });
  for (const [w, i] of order) if (w.suggest_kind !== "number") word(w, i);
}

function selectWord(i, play) {
  selected = i;
  document.querySelectorAll(".w.sel").forEach((e) => e.classList.remove("sel"));
  const el = document.querySelector(`.w[data-i="${i}"]`);
  el?.classList.add("sel");
  if (el) showPop(result.words[i], el);
  draw();
  const w = result.words[i];
  if (play && w.start != null) playSpan(w.start, w.end);
}

const STATES = {
  heard: ["#1b1a18", "Heard in the recording"],
  unclear: ["#a66a00", "Speech is there, but it's an unclear match"],
  unheard: ["#c0331f", "Nothing in the recording backs this up"],
  unscored: ["#9a978f", "Not checked (nothing to pronounce)"],
};

function showPop(w, el) {
  const pop = $("pop");
  const [color, label] = STATES[w.verdict];
  const letters = [...w.spelled]
    .map((ch, k) => {
      const v = w.letters[k] ?? 0;
      return `<span class="${v < 0.25 ? "low" : ""}"><i style="height:${Math.max(3, v * 22)}px"></i>${ch}</span>`;
    })
    .join("");
  let facts = "";
  if (w.start != null) {
    facts = `At <b>${sec(w.start)}</b>${w.end - w.start > 0.6 ? " to <b>" + sec(w.end) + "</b>" : ""}.
      Voice detected: <b>${pct(w.speech)}</b>.
      Speech model heard: <b>${w.heard ? esc(w.heard.toLowerCase()) : "nothing"}</b>.`;
  }
  pop.innerHTML = `
    <div class="pw ${w.verdict}">${esc(w.word)}</div>
    <div class="state"><span class="dot" style="background:${color}"></span>${label}</div>
    ${w.suggest ? `<p class="suggest">${w.suggest_kind === "number" ? "Probably" : "Not a word. Probably"} <b>${esc(w.suggest)}</b>: that ${w.suggest_kind === "number" ? "number" : "spelling"} fits the sound better than the transcript's.</p>` : ""}
    <p class="facts">${facts}</p>
    ${letters ? `<div class="letters">${letters}</div><p class="cap">How well each letter matches the sound</p>` : ""}
    ${w.start != null ? `<button type="button" class="play" id="popPlay">&#9654; Play this part</button>` : ""}`;
  pop.hidden = false;
  const r = el.getBoundingClientRect();
  const left = Math.min(window.scrollX + r.left, window.scrollX + document.documentElement.clientWidth - pop.offsetWidth - 12);
  pop.style.left = Math.max(12, left) + "px";
  pop.style.top = window.scrollY + r.bottom + 8 + "px";
  $("popPlay")?.addEventListener("click", () => playSpan(w.start, w.end));
}

function hidePop() {
  $("pop").hidden = true;
}
document.addEventListener("click", (e) => {
  if (!e.target.closest(".pop, .w, .finding, canvas")) {
    hidePop();
    document.querySelectorAll(".w.sel").forEach((x) => x.classList.remove("sel"));
    selected = -1;
    draw();
  }
});

function playSpan(a, b) {
  audio.currentTime = Math.max(0, a - 0.15);
  stopAt = b + 0.15;
  audio.play();
}

function playFlag(k) {
  flagIdx = k;
  const c = result.claims[k];
  document.querySelectorAll(".finding").forEach((f) => f.classList.toggle("on", +f.dataset.k === k));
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


function draw() {
  if (!result || $("report").hidden) return;
  const cv = $("wave");
  const dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth;
  const H = cv.clientHeight;
  cv.width = W * dpr;
  cv.height = H * dpr;
  const g = cv.getContext("2d");
  g.scale(dpr, dpr);
  const r = result;
  const x = (t) => (t / r.duration) * W;
  const mid = H / 2 + 8;
  const amp = H / 2 - 14;

  for (const c of r.claims) {
    if (c.start == null) continue;
    const a = x(c.start);
    const w = Math.max(3, x(c.end) - a);
    g.fillStyle = "#fbe4df";
    g.fillRect(a, 0, w, H);
    g.fillStyle = "#c0331f";
    g.fillRect(a, 0, w, 2);
    g.font = "600 12px 'Public Sans', sans-serif";
    let label = "“" + c.text + "”";
    while (label.length > 3 && g.measureText(label).width > w - 10) label = label.slice(0, -2) + "…";
    if (g.measureText(label).width <= w - 10) g.fillText(label, a + 5, 16);
  }

  if (selected >= 0) {
    const w = r.words[selected];
    if (w.start != null) {
      g.fillStyle = "rgba(43,92,142,0.14)";
      g.fillRect(x(w.start), 0, Math.max(2, x(w.end) - x(w.start)), H);
    }
  }

  // waveform: dark where the voice detector hears someone, pale where it doesn't
  const { lo, hi } = r.peaks;
  const n = lo.length;
  const bw = W / n;
  for (let i = 0; i < n; i++) {
    const t = (i / n) * r.duration;
    const p = r.vad[Math.min(r.vad.length - 1, Math.floor(t / r.vad_step))] || 0;
    g.fillStyle = p > 0.5 ? "#1b1a18" : "#cfcbc1";
    const y0 = mid - hi[i] * amp;
    const y1 = mid - lo[i] * amp;
    g.fillRect(i * bw, y0, Math.max(1, bw - 0.3), Math.max(1, y1 - y0));
  }

  g.fillStyle = "#2b5c8e";
  g.fillRect(x(audio.currentTime || 0), 0, 2, H);
}

function drawAxis() {
  const ax = $("axis");
  ax.innerHTML = "";
  const D = result.duration;
  const every = D > 120 ? 30 : D > 40 ? 10 : 5;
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
  const k = result.claims.findIndex((c) => c.start != null && t >= c.start && t <= c.end);
  if (k >= 0) return playFlag(k);
  hidePop();
  audio.currentTime = t;
  stopAt = null;
  audio.play();
};

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") return hidePop();
  if (!result || $("report").hidden || e.target.matches("textarea, input, select, button")) return;
  if (e.key === " ") {
    e.preventDefault();
    if (audio.paused) {
      stopAt = null;
      audio.play();
    } else audio.pause();
  } else if (e.key === "n" || e.key === "p") {
    const n = result.claims.length;
    if (!n) return;
    flagIdx = e.key === "n" ? (flagIdx + 1) % n : (flagIdx - 1 + n) % n;
    playFlag(flagIdx);
  }
});

window.addEventListener("resize", () => {
  draw();
  const el = document.querySelector(`.w[data-i="${selected}"]`);
  if (el && !$("pop").hidden) showPop(result.words[selected], el);
});
loadModels();
loadSamples();
loadInfo();
