// Reading test: each person sees 8 transcript pieces, half with Earwitness's
// marks and half without, and clicks the sentences they think nobody said.
// Which half is marked and the order are random per person. Nothing leaves the
// page; the result is a code they send back (eval/study/score.py reads it).

const $ = (id) => document.getElementById(id);
const VERSION = 1;
let items = [], plan = [], step = 0, picks = {}, times = {}, t0 = 0, exp = "";

function shuffle(a) {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

async function load() {
  items = await (await fetch("items.json")).json();
  // half the pieces get marks; with and without alternate so neither comes in a block
  const ids = shuffle(items.map((it) => it.id));
  const marked = new Set(shuffle([...ids]).slice(0, ids.length / 2));
  const withM = ids.filter((id) => marked.has(id)), without = ids.filter((id) => !marked.has(id));
  const first = Math.random() < 0.5;
  for (let i = 0; i < ids.length / 2; i++) {
    const pair = first ? [withM[i], without[i]] : [without[i], withM[i]];
    for (const id of pair) plan.push({ id, marked: marked.has(id) });
  }
}

for (const r of document.querySelectorAll("input[name=exp]")) {
  r.onchange = () => {
    exp = r.value;
    $("start").disabled = !items.length;
  };
}

$("start").onclick = () => {
  $("intro").hidden = true;
  $("task").hidden = false;
  show();
};

function show() {
  const p = plan[step], it = items.find((x) => x.id === p.id);
  $("progress").textContent = `Piece ${step + 1} of ${plan.length}`;
  $("title").textContent = `Transcript ${step + 1}`;
  $("cond").textContent = p.marked ? "with Earwitness" : "plain";
  $("cond").className = "tag" + (p.marked ? " marked" : "");
  $("how").textContent = "Click every sentence you think nobody said. Click again to undo. If you think everything here was really said, just press Next.";
  $("legend").hidden = !p.marked;
  const box = $("text");
  box.textContent = "";
  picks[p.id] = new Set();
  it.sentences.forEach((s, k) => {
    const span = document.createElement("span");
    span.className = "s";
    span.tabIndex = 0;
    s.words.forEach((w, i) => {
      const el = document.createElement("span");
      el.textContent = w;
      if (p.marked && s.struck[i]) el.className = "x";
      span.append(el, " ");
    });
    const toggle = () => {
      picks[p.id].has(k) ? picks[p.id].delete(k) : picks[p.id].add(k);
      span.classList.toggle("on", picks[p.id].has(k));
      count();
    };
    span.onclick = toggle;
    span.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } };
    box.append(span);
  });
  count();
  $("next").textContent = step === plan.length - 1 ? "Finish" : "Next";
  t0 = performance.now();
  window.scrollTo({ top: 0 });
}

function count() {
  const n = picks[plan[step].id].size;
  $("count").textContent = n ? `${n} sentence${n === 1 ? "" : "s"} picked` : "";
}

$("next").onclick = () => {
  times[plan[step].id] = Math.round((performance.now() - t0) / 1000);
  step++;
  if (step < plan.length) return show();
  finish();
};

function finish() {
  $("task").hidden = true;
  $("done").hidden = false;
  const result = {
    v: VERSION, exp,
    plan: plan.map((p) => [p.id, p.marked ? 1 : 0, [...picks[p.id]].sort((a, b) => a - b), times[p.id]]),
  };
  $("code").value = "EW1:" + btoa(JSON.stringify(result));
  const tally = { 1: [0, 0, 0, 0, 0], 0: [0, 0, 0, 0, 0] };  // found, invented, wrong picks, real sentences, seconds
  for (const p of plan) {
    const it = items.find((x) => x.id === p.id), t = tally[p.marked ? 1 : 0];
    it.sentences.forEach((s, k) => {
      if (s.invented) { t[1]++; if (picks[p.id].has(k)) t[0]++; }
      else { t[3]++; if (picks[p.id].has(k)) t[2]++; }
    });
    t[4] += times[p.id];
  }
  const tbl = $("score");
  const head = tbl.insertRow();
  for (const h of ["", "Made-up sentences you caught", "Real sentences you picked", "Time"]) {
    const th = document.createElement("th");
    th.textContent = h;
    head.append(th);
  }
  for (const [k, label] of [[0, "Plain"], [1, "With Earwitness"]]) {
    const t = tally[k], r = tbl.insertRow();
    for (const v of [label, `${t[0]} of ${t[1]}`, `${t[2]} of ${t[3]}`, `${Math.round(t[4] / 60 * 10) / 10} min`]) r.insertCell().textContent = v;
  }
}

$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("code").value);
    $("copied").textContent = "Copied.";
  } catch {
    $("code").select();
    $("copied").textContent = "Select the code and copy it.";
  }
};

load().then(() => { if (exp) $("start").disabled = false; });
