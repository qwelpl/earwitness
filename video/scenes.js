import data from './assets/data.js'

const stage = document.getElementById('stage')
const clamp = x => Math.max(0, Math.min(1, x))
const ease = x => (x < 0.5 ? 4 * x * x * x : 1 - (-2 * x + 2) ** 3 / 2)
const span = (t, a, b) => ease(clamp((t - a) / (b - a)))
const lin = (t, a, b) => clamp((t - a) / (b - a))

const INK = '#1b1a18', QUIET = '#cfcbc1', RED = '#c0331f', RED_BG = '#fbe4df', BLUE = '#2b5c8e'

function el(html, style = '') {
  const d = document.createElement('div')
  d.className = 'abs'
  d.style.cssText = style
  d.innerHTML = html
  stage.appendChild(d)
  return d
}

// fade and rise in at `a`, fade out at `b`
function show(node, t, a, b = 1e9, rise = 24) {
  const k = span(t, a, a + 0.6) * (1 - span(t, b, b + 0.5))
  node.style.opacity = k
  node.style.transform = `translateY(${(1 - span(t, a, a + 0.6)) * rise}px)`
}

const count = (t, a, b, to, digits = 0) => (to * span(t, a, b)).toFixed(digits)

function canvas(left, top, w, h) {
  const c = document.createElement('canvas')
  c.width = w * 2
  c.height = h * 2
  c.style.cssText = `position:absolute;left:${left}px;top:${top}px;width:${w}px;height:${h}px`
  stage.appendChild(c)
  const g = c.getContext('2d')
  g.scale(2, 2)
  return { c, g, w, h }
}

// the main sample's waveform: dark where someone is talking, pale where not
function drawWave({ g, w, h }, upto, { band = 0, playhead = null } = {}) {
  const s = data.main
  g.clearRect(0, 0, w, h)
  const x = t => (t / s.duration) * w
  if (band > 0) {
    for (const c of s.claims) {
      g.globalAlpha = band
      g.fillStyle = RED_BG
      g.fillRect(x(c.a), 0, x(c.b) - x(c.a), h)
      g.fillStyle = RED
      g.fillRect(x(c.a), 0, x(c.b) - x(c.a), 3)
      g.globalAlpha = 1
    }
  }
  const n = s.lo.length
  const mid = h / 2
  for (let i = 0; i < n; i++) {
    const t = (i / n) * s.duration
    if (t > upto) break
    const p = s.vad[Math.min(s.vad.length - 1, Math.floor((t + 0.15) / s.vadStep))] || 0
    g.fillStyle = p > 0.5 ? INK : QUIET
    const y0 = mid - s.hi[i] * (h / 2 - 6)
    const y1 = mid - s.lo[i] * (h / 2 - 6)
    g.fillRect((i / n) * w, y0, Math.max(1, w / n - 0.2), Math.max(1, y1 - y0))
  }
  if (playhead != null) {
    g.fillStyle = BLUE
    g.fillRect(x(playhead), 0, 2.5, h)
  }
}

const scenes = {}

scenes.title = {
  duration: 5,
  setup() {
    this.name = el('<div style="font:700 170px/1 var(--serif);letter-spacing:-.02em">Earwitness</div>', 'left:150px;top:250px')
    this.wave = canvas(156, 450, 1290, 90)
    this.sub = el('<div class="sub" style="font-size:34px;color:var(--ink)">Finds the words in a transcript that nobody said.</div>', 'left:156px;top:580px')
    this.event = el('<div class="label" style="font-size:20px">FRONTIER//26 · SHIP track</div>', 'left:158px;top:660px')
  },
  render(t) {
    show(this.name, t, 0.2)
    drawWave(this.wave, data.main.duration * span(t, 0.5, 2.6))
    show(this.sub, t, 1.4)
    show(this.event, t, 2)
  },
}

// scene time -> clip time: [scene from, scene to, clip from, clip to]. Stretches where
// both spans match play in real time; the rest fast-forwards through hold silence.
const PLAY = [[11, 13.4, 0, 2.4], [13.4, 15.4, 2.4, 16.9], [15.4, 29.5, 16.9, 31], [29.5, 31, 31, 41.8], [31, 37, 41.8, 47.8]]
const clipAt = t => {
  if (t <= PLAY[0][0]) return 0
  for (const [a, b, c, d] of PLAY) if (t <= b) return c + (d - c) * ((t - a) / (b - a))
  return PLAY[PLAY.length - 1][3]
}
const skipping = t => PLAY.find(([a, b, c, d]) => t > a && t <= b && d - c > (b - a) * 1.5)
const mmss = x => `${Math.floor(x / 60)}:${String(Math.floor(x % 60)).padStart(2, '0')}`
// Whisper's invented words appear in the silence, a moment after the pharmacist stops
const INVENTED_AT = 45

scenes.problem = {
  duration: 52,
  // the stretches that play in real time, for the stitch step to lay under the video
  audio: [
    { at: 11, src: 'child_dose.wav', from: 0, dur: 2.4 },
    { at: 15.4, src: 'child_dose.wav', from: 16.9, dur: 14.1 },
    { at: 31, src: 'child_dose.wav', from: 41.8, dur: 6 },
  ],
  setup() {
    this.h1 = el(`<div class="head" style="font-size:76px">AI writes down<br>what people say.</div>`, 'left:110px;top:150px')
    const uses = ["Doctor's visits", 'Emergency calls', 'Pharmacy calls', 'Voicemails']
    this.uses = uses.map((u, i) => el(`<div style="font:500 38px var(--serif)">${u}</div>`, `left:900px;top:${170 + i * 80}px`))
    this.whisper = el(`<div class="sub" style="font-size:30px">Much of it runs on OpenAI's <b style="color:var(--ink)">Whisper</b>.</div>`, 'left:112px;top:540px')

    this.h2 = el(`<div class="head" style="font-size:46px">A parent calls the pharmacy about their son's ibuprofen.<br><span class="sub" style="font-size:26px">Whisper writes the call down.</span></div>`, 'left:90px;top:56px')
    this.h3 = el(`<div class="head" style="font-size:46px">Whisper wrote a dose nobody gave.<br><span class="sub" style="font-size:26px">The pharmacist said 5 ml every 6 hours. Nobody said "5 milliliters in a day."</span></div>`, 'left:90px;top:56px')
    this.box = el('', 'left:90px;top:200px;width:1420px;height:190px;background:#fff;border:1px solid var(--line);border-radius:10px')
    this.wave = canvas(110, 215, 1380, 160)
    this.clock = el('', 'left:1360px;top:160px;width:150px;text-align:right;font:600 20px var(--mono);color:var(--ink-2)')
    this.ff = el('<div style="font:600 20px var(--sans);background:var(--ink);color:#fff;border-radius:99px;padding:6px 16px"></div>', 'left:650px;top:278px')
    this.textCard = el('<p class="prose"></p>', 'left:90px;top:420px;width:1420px;padding:28px 36px;background:#fff;border:1px solid var(--line);border-radius:10px')
    const p = this.textCard.firstChild
    this.spans = data.main.words.map((w, i) => {
      const s = document.createElement('span')
      s.textContent = w.w
      if (w.v === 'unheard') s.className = 'bad'
      if (i) p.appendChild(document.createTextNode(' '))
      p.appendChild(s)
      return s
    })
    this.honest = el(`<div class="small">Voices are synthetic. Whisper tiny's transcript is real and unedited.</div>`, 'left:92px;top:590px')

    this.stat1 = el(`<div class="big">1.4%</div><p class="sub" style="font-size:30px;margin-top:18px;color:var(--ink)">of Whisper transcripts<br>contained text nobody said</p>`, 'left:110px;top:220px')
    this.stat2 = el(`<div class="big red">38%</div><p class="sub" style="font-size:30px;margin-top:18px;color:var(--ink)">of those inventions were harmful:<br>made-up violence, false associations,<br>false authority</p>`, 'left:800px;top:220px')
    this.src = el(`<div class="small">Koenecke et al., "Careless Whisper: Speech-to-Text Hallucination Harms", ACM FAccT 2024</div>`, 'left:112px;top:720px')
  },
  render(t) {
    show(this.h1, t, 0.2, 7)
    this.uses.forEach((u, i) => show(u, t, 1.2 + i * 0.5, 7))
    show(this.whisper, t, 3.8, 7)

    const D = data.main.duration
    const head = clipAt(t)
    show(this.h2, t, 7.6, 37)
    show(this.h3, t, 37.4, 43.6)
    for (const n of [this.box, this.textCard, this.honest]) show(n, t, 7.8, 43.6, 16)
    this.wave.c.style.opacity = this.box.style.opacity
    const strike = span(t, 37.6, 38.6)
    drawWave(this.wave, t > 37.2 ? D : head, { band: strike, playhead: t < 37.2 ? head : null })
    this.clock.textContent = `${mmss(head)} / ${mmss(D)}`
    this.clock.style.opacity = t < 37.2 ? this.box.style.opacity : 1 - span(t, 37.2, 37.7)
    const ff = skipping(t)
    if (ff) this.ff.firstChild.textContent = `skipping ${Math.round(ff[3] - ff[2])} s of silence`
    this.ff.style.opacity = PLAY.filter(([a, b, c, d]) => d - c > (b - a) * 1.5)
      .reduce((k, [a, b]) => Math.max(k, span(t, a - 0.1, a + 0.2) * (1 - span(t, b - 0.2, b + 0.1))), 0)
    data.main.words.forEach((w, i) => {
      const s = this.spans[i]
      s.style.opacity = head >= (w.v === 'unheard' ? INVENTED_AT : w.a ?? 0) ? 1 : 0
      if (w.v === 'unheard') {
        s.style.color = strike > 0.5 ? RED : INK
        s.style.background = `rgba(251,228,223,${strike})`
        s.style.textDecoration = strike > 0.5 ? `line-through 3px ${RED}` : 'none'
      }
    })

    show(this.stat1, t, 44)
    show(this.stat2, t, 45.2)
    show(this.src, t, 46.2)
  },
}

scenes.how = {
  duration: 27,
  setup() {
    const L = data.lattice
    this.title = el('<div class="label">How Earwitness checks a transcript</div>', 'left:90px;top:60px')
    const step = (n, h, s) => el(`<div class="step">${n}</div><div class="head" style="font-size:38px">${h}</div><p class="sub" style="font-size:21px;margin-top:14px">${s}</p>`, 'left:90px;top:130px;width:300px')
    this.s1 = step('Step 1', 'A second listener', 'A separate speech model hears the audio 50 times a second, letter by letter. It never sees the transcript.')
    this.s2 = step('Step 2', 'Line up every letter', "An alignment algorithm we wrote walks the transcript's letters across the sound.")
    this.s3 = step('Step 3', 'Skip what isn\'t there', 'Letters with no sound behind them get skipped instead of being forced onto silence. Skipped words are struck.')

    this.R = L.rows.length
    this.F = L.path.length
    this.gx = 600
    this.gy = 140
    this.gw = 940
    this.gh = 640
    this.cw = this.gw / this.F
    this.ch = this.gh / this.R
    this.grid = canvas(this.gx, this.gy, this.gw, this.gh)
    this.axis = el(`<div class="small" style="font-size:15px">${L.t0.toFixed(1)} s</div>`, `left:${this.gx}px;top:${this.gy + this.gh + 10}px`)
    this.axis2 = el(`<div class="small" style="font-size:15px">${(L.t0 + this.F * L.frame).toFixed(1)} s</div>`, `left:${this.gx + this.gw - 50}px;top:${this.gy + this.gh + 10}px`)
    this.timeLab = el('<div class="small" style="font-size:15px">audio, 20 ms per column</div>', `left:${this.gx + this.gw / 2 - 90}px;top:${this.gy + this.gh + 10}px`)

    const words = data.main.words
    this.bad = new Set(Object.keys(L.words).map(Number).filter(i => words[i].v === 'unheard'))
    this.letters = L.rows.map((r, i) => el(r.ch, `left:${this.gx - 32}px;top:${this.gy + i * this.ch + this.ch / 2 - 10}px`))
    this.letters.forEach(n => (n.className = 'abs rowlab'))
    // one label per word, centred on its rows
    this.wordLabs = Object.entries(L.words).map(([wi, w]) => {
      const rows = L.rows.map((r, i) => (r.word === +wi ? i : -1)).filter(i => i >= 0)
      const mid = (rows[0] + rows[rows.length - 1] + 1) / 2
      const n = el(w.replace(/[.,]/g, ''), `left:${this.gx - 200}px;top:${this.gy + mid * this.ch - 13}px`)
      n.className = 'abs wordlab'
      n.dataset.w = wi
      return n
    })
    this.note = el(`<div style="font:600 22px var(--sans);color:var(--red);width:330px;line-height:1.35">No sound matches these letters. The aligner skips them.</div>`, `left:${this.gx + this.gw * 0.3}px;top:${this.gy + this.gh * 0.72}px`)
  },
  render(t) {
    const L = data.lattice
    show(this.title, t, 0.2)
    show(this.s1, t, 0.6, 8.8)
    show(this.s2, t, 9.2, 15.4)
    show(this.s3, t, 15.8)
    const appear = span(t, 1, 2)
    for (const n of [...this.letters, ...this.wordLabs, this.axis, this.axis2, this.timeLab]) n.style.opacity = appear

    const { g } = this.grid
    g.clearRect(0, 0, this.gw, this.gh)
    // rows of the invented words, tinted once the aligner has skipped them
    const tint = span(t, 16, 17)
    for (let r = 0; r < this.R; r++) {
      if (this.bad.has(L.rows[r].word) && tint > 0) {
        g.fillStyle = `rgba(251,228,223,${tint})`
        g.fillRect(0, r * this.ch, this.gw, this.ch)
      }
    }
    // letter probabilities, revealed left to right
    const cols = Math.floor(this.F * lin(t, 1.6, 7.6))
    for (let f = 0; f < cols; f++) {
      for (let r = 0; r < this.R; r++) {
        const p = L.p[r][f]
        if (p < 0.03) continue
        g.fillStyle = `rgba(27,26,24,${Math.min(1, p) * 0.9})`
        g.fillRect(f * this.cw, r * this.ch + 2, this.cw + 0.3, this.ch - 4)
      }
    }
    // the aligner's path through the letters
    const upto = Math.floor(this.F * lin(t, 10, 14.6))
    g.strokeStyle = BLUE
    g.lineWidth = 3.5
    g.lineJoin = 'round'
    g.beginPath()
    let started = false
    let last = null
    for (let f = 0; f < upto; f++) {
      const r = L.path[f]
      if (r < 0) continue
      const x = f * this.cw + this.cw / 2
      const y = r * this.ch + this.ch / 2
      if (!started) g.moveTo(x, y)
      else g.lineTo(x, y)
      started = true
      last = { x, y }
    }
    g.stroke()
    // the skip: a dashed jump over the invented rows to the end
    const jump = span(t, 16, 18)
    if (last && jump > 0) {
      const badRows = [...Array(this.R).keys()].filter(r => this.bad.has(L.rows[r].word))
      const endY = (badRows[badRows.length - 1] + 1) * this.ch
      const endX = this.gw - 4
      g.strokeStyle = RED
      g.lineWidth = 3.5
      g.setLineDash([10, 8])
      g.beginPath()
      const cx = (last.x + endX) / 2
      const cy = Math.min(last.y, endY) - this.gh * 0.28
      g.moveTo(last.x, last.y)
      const steps = 60
      for (let i = 1; i <= steps * jump; i++) {
        const k = i / steps
        const x = (1 - k) ** 2 * last.x + 2 * (1 - k) * k * cx + k * k * endX
        const y = (1 - k) ** 2 * last.y + 2 * (1 - k) * k * cy + k * k * endY
        g.lineTo(x, y)
      }
      g.stroke()
      g.setLineDash([])
    }
    show(this.note, t, 17.4)
    const strike = span(t, 18, 18.8)
    for (const n of this.wordLabs) {
      if (!this.bad.has(+n.dataset.w)) continue
      n.style.color = strike > 0.5 ? RED : INK
      n.style.textDecoration = strike > 0.5 ? `line-through 3px ${RED}` : 'none'
    }
    this.letters.forEach((n, r) => (n.style.color = this.bad.has(L.rows[r].word) && strike > 0.5 ? RED : ''))
  },
}

function barRow(top, name, color) {
  const row = el(`<div class="name">${name}</div><div class="bar" style="background:${color}"></div><div class="val"></div>`, `left:110px;top:${top}px;width:1400px`)
  row.className = 'abs bar-row'
  return { row, bar: row.querySelector('.bar'), val: row.querySelector('.val') }
}

function setBar(b, k, frac, text) {
  const w = 600 * frac * k
  b.bar.style.width = `${w}px`
  b.val.style.left = `${350 + w + 16}px`
  b.val.textContent = text
  b.val.style.opacity = k > 0.05 ? 1 : 0
}

scenes.versus = {
  duration: 17,
  setup() {
    this.h = el(`<div class="head" style="font-size:54px">Why not just check Whisper's own timestamps?</div>`, 'left:110px;top:70px')
    this.l1 = el('<div class="label">Real words wrongly flagged · held-out clips</div>', 'left:112px;top:205px')
    this.a1 = barRow(245, "Whisper's timestamps<br>+ voice check", '#9a968c')
    this.a2 = barRow(320, 'Earwitness', INK)
    this.callout = el(`<div class="big" style="font-size:96px">3&times;</div><div class="sub" style="color:var(--ink)">fewer false alarms</div>`, 'left:1290px;top:240px')
    this.l2 = el(`<div class="label">Invented words caught · no pause to hide in</div>`, 'left:112px;top:480px')
    this.b1 = barRow(520, 'Standard forced<br>alignment', '#9a968c')
    this.b2 = barRow(595, 'Earwitness', INK)
    this.foot = el(`<div class="small">Held-out set: 6 voices, scripts never tuned on, real Whisper output. Bottom: a made-up sentence spliced into 150 real LibriSpeech recordings. Full method in eval/RESULTS.md.</div>`, 'left:112px;top:760px;width:1380px')
  },
  render(t) {
    show(this.h, t, 0.2)
    show(this.l1, t, 0.8)
    for (const r of [this.a1, this.a2]) show(r.row, t, 1)
    setBar(this.a1, span(t, 1.4, 2.8), 51 / 51, '51 (4.4%)')
    setBar(this.a2, span(t, 1.6, 3.0), 17 / 51, '17 (1.5%)')
    show(this.callout, t, 3.6)
    show(this.l2, t, 7.2)
    for (const r of [this.b1, this.b2]) show(r.row, t, 7.4)
    setBar(this.b1, span(t, 7.8, 9.4), 0.21, '21%')
    setBar(this.b2, span(t, 8.0, 9.6), 0.97, '97%')
    show(this.foot, t, 10.4)
  },
}

scenes.results = {
  duration: 23,
  setup() {
    this.h = el(`<div class="head" style="font-size:54px">We measured it<br>on real people.</div>`, 'left:110px;top:90px')
    this.sub = el(`<p class="sub" style="width:560px;font-size:23px">360 Whisper transcripts of LibriSpeech readers, with 4 to 12 seconds of silence, noise, hum or music between their sentences.</p>`, 'left:112px;top:240px')
    this.n1 = el(`<div class="big red" style="font-size:110px">28</div><p class="sub" style="color:var(--ink)">transcripts where<br>Whisper invented text</p>`, 'left:112px;top:420px')
    this.n2 = el(`<div class="big" style="font-size:110px">28</div><p class="sub" style="color:var(--ink)">flagged by<br>Earwitness</p>`, 'left:430px;top:420px')
    this.dots = canvas(780, 110, 760, 480)
    this.legend = el(`<div class="small" style="font-size:16px">each dot is one transcript</div>`, 'left:780px;top:600px')
    this.row = el(`<div style="display:flex;gap:80px">
      <div><div class="big" style="font-size:64px">90%</div><p class="sub" style="font-size:21px">of invented words struck</p></div>
      <div><div class="big" style="font-size:64px">4 <span style="font-size:36px">of 19,118</span></div><p class="sub" style="font-size:21px">real words wrongly struck</p></div>
      <div><div class="big" style="font-size:64px">1 <span style="font-size:36px">of 360</span></div><p class="sub" style="font-size:21px">invented text without the pauses</p></div>
    </div>`, 'left:112px;top:680px')
    // spread the hallucinating transcripts through the grid the way they fall in the data
    this.order = data.dots
  },
  render(t) {
    show(this.h, t, 0.2)
    show(this.sub, t, 0.8)
    const { g, w, h } = this.dots
    g.clearRect(0, 0, w, h)
    const cols = 24, gap = w / cols
    const red = span(t, 5, 7.5)
    const ring = span(t, 10, 12)
    this.order.forEach(([hal, caught], i) => {
      const k = span(t, 1.4 + (i / 360) * 2.2, 1.8 + (i / 360) * 2.2)
      if (k <= 0) return
      const x = (i % cols) * gap + gap / 2
      const y = Math.floor(i / cols) * gap + gap / 2
      const r = 9 * k
      g.beginPath()
      g.arc(x, y, r, 0, Math.PI * 2)
      g.fillStyle = hal && red > 0 ? `rgb(${Math.round(207 + (192 - 207) * red)},${Math.round(203 + (51 - 203) * red)},${Math.round(193 + (31 - 193) * red)})` : QUIET
      g.fill()
      if (hal && caught && ring > 0) {
        g.beginPath()
        g.arc(x, y, 9 + 6 * ring, 0, Math.PI * 2 * ring)
        g.strokeStyle = INK
        g.lineWidth = 2.5
        g.stroke()
      }
    })
    show(this.legend, t, 2.4)
    show(this.n1, t, 5.6)
    this.n1.querySelector('.big').textContent = count(t, 5.6, 7.4, 28)
    show(this.n2, t, 10.4)
    this.n2.querySelector('.big').textContent = count(t, 10.4, 12, 28)
    show(this.row, t, 14)
  },
}

scenes.end = {
  duration: 8,
  setup() {
    this.a = el(`<div class="head" style="font-size:72px">Whisper tells you what was said.</div>`, 'left:150px;top:250px')
    this.b = el(`<div class="head red" style="font-size:72px">Earwitness tells you what wasn't.</div>`, 'left:150px;top:350px')
    this.name = el(`<div style="font:700 52px var(--serif)">Earwitness</div><p class="sub" style="margin-top:8px">Works on any transcript. Runs on a laptop. Audio never leaves it.</p>`, 'left:152px;top:560px')
    this.event = el('<div class="label">FRONTIER//26 · SHIP track</div>', 'left:154px;top:700px')
  },
  render(t) {
    show(this.a, t, 0.3)
    show(this.b, t, 1.5)
    show(this.name, t, 3)
    show(this.event, t, 3.6)
  },
}

const name = new URLSearchParams(location.search).get('scene') || 'title'
const scene = scenes[name]
window.sceneDuration = scene.duration
window.sceneAudio = scene.audio || []
window.ready = (async () => {
  await scene.setup()
  await document.fonts.ready
  scene.render(0)
})()
window.render = t => scene.render(t)

// open the page with ?scene=name&play to watch a scene loop in real time
if (new URLSearchParams(location.search).has('play')) {
  window.ready.then(() => {
    const t0 = performance.now()
    const tick = () => {
      const t = (performance.now() - t0) / 1000
      scene.render(t % scene.duration)
      requestAnimationFrame(tick)
    }
    tick()
  })
}
