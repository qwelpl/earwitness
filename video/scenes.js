import data from './assets/data.js'

const stage = document.getElementById('stage')
// everything that moves with the camera lives in `world`; `hud` stays put
const world = document.createElement('div')
world.id = 'world'
stage.appendChild(world)
const hud = document.createElement('div')
hud.id = 'hud'
stage.appendChild(hud)

const clamp = x => Math.max(0, Math.min(1, x))
const ease = x => (x < 0.5 ? 4 * x * x * x : 1 - (-2 * x + 2) ** 3 / 2)
const span = (t, a, b) => ease(clamp((t - a) / (b - a)))
const lin = (t, a, b) => clamp((t - a) / (b - a))
// overshoots a little and settles, for things that pop in
const pop = (t, a, d = 0.7) => {
  const x = clamp((t - a) / d)
  const c = 1.9
  return x === 0 ? 0 : 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2
}

const INK = '#1b1a18', QUIET = '#cfcbc1', RED = '#c0331f', RED_BG = '#fbe4df', BLUE = '#2b5c8e'

function el(html, style = '', layer = world) {
  const d = document.createElement('div')
  d.className = 'abs'
  d.style.cssText = style
  d.innerHTML = html
  layer.appendChild(d)
  return d
}

// fade, rise and unblur in at `a`; out at `b`
function show(node, t, a, b = 1e9, rise = 26) {
  const k = span(t, a, a + 0.7)
  const out = span(t, b, b + 0.5)
  node.style.opacity = k * (1 - out)
  node.style.transform = `translateY(${(1 - k) * rise - out * 14}px)`
  const blur = (1 - k) * 10 + out * 6
  node.style.filter = blur > 0.05 ? `blur(${blur}px)` : 'none'
}

// wrap every word of a node's text in a span so they can come in one by one
function splitWords(node) {
  const out = []
  const walk = n => {
    for (const c of [...n.childNodes]) {
      if (c.nodeType === 3) {
        const frag = document.createDocumentFragment()
        c.textContent.split(/(\s+)/).forEach(part => {
          if (!part) return
          if (/^\s+$/.test(part)) return frag.appendChild(document.createTextNode(part))
          const s = document.createElement('span')
          s.className = 'wd'
          s.textContent = part
          frag.appendChild(s)
          out.push(s)
        })
        c.replaceWith(frag)
      } else if (c.nodeType === 1) walk(c)
    }
  }
  walk(node)
  node._words = out
  return node
}

function words(node, t, a, b = 1e9, stagger = 0.07) {
  node.style.opacity = 1 - span(t, b, b + 0.5)
  node.style.filter = t > b ? `blur(${span(t, b, b + 0.5) * 6}px)` : 'none'
  node._words.forEach((s, i) => {
    const k = span(t, a + i * stagger, a + i * stagger + 0.55)
    s.style.opacity = k
    s.style.transform = `translateY(${(1 - k) * 22}px)`
    s.style.filter = k < 1 ? `blur(${(1 - k) * 7}px)` : 'none'
  })
}

const count = (t, a, b, to, digits = 0) => (to * span(t, a, b)).toFixed(digits)

// keys: [time, focus x, focus y, scale]; the focus point is put at the centre of the frame
function camera(t, keys) {
  let k = keys[0]
  if (t >= keys[keys.length - 1][0]) k = keys[keys.length - 1]
  else {
    for (let i = 0; i < keys.length - 1; i++) {
      const [a, ...p] = keys[i]
      const [b, ...q] = keys[i + 1]
      if (t >= a && t <= b) {
        const e = span(t, a, b)
        k = [t, ...p.map((v, j) => v + (q[j] - v) * e)]
        break
      }
    }
  }
  const [, x, y, s] = k
  world.style.transform = `translate(${800 - x * s}px, ${450 - y * s}px) scale(${s})`
}

// a slow push-in so nothing ever sits perfectly still
const drift = (t, dur, amount = 0.035) => [[0, 800, 450, 1], [dur, 800, 450, 1 + amount]]

function canvas(left, top, w, h, layer = world) {
  const c = document.createElement('canvas')
  c.width = w * 2
  c.height = h * 2
  c.style.cssText = `position:absolute;left:${left}px;top:${top}px;width:${w}px;height:${h}px`
  layer.appendChild(c)
  const g = c.getContext('2d')
  g.scale(2, 2)
  return { c, g, w, h }
}

// the main sample's waveform: dark where someone is talking, pale where not
function drawWave({ g, w, h }, upto, { band = 0, playhead = null, glow = 0 } = {}) {
  const s = data.main
  g.clearRect(0, 0, w, h)
  const x = t => (t / s.duration) * w
  if (band > 0) {
    for (const c of s.claims) {
      g.globalAlpha = band
      g.fillStyle = RED_BG
      g.fillRect(x(c.a), 0, (x(c.b) - x(c.a)) * band, h)
      g.fillStyle = RED
      g.fillRect(x(c.a), 0, (x(c.b) - x(c.a)) * band, 3)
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
    g.save()
    g.shadowColor = BLUE
    g.shadowBlur = 14 * (1 + glow)
    g.fillStyle = BLUE
    g.fillRect(x(playhead) - 1, 0, 3, h)
    g.restore()
  }
}

const scenes = {}

// before anything: what Whisper is, what it's used for, and that it hallucinates
scenes.intro = {
  duration: 19,
  setup() {
    this.name = splitWords(el(`<div class="head" style="font-size:96px">OpenAI's Whisper</div>`, 'left:110px;top:120px'))
    this.what = el(`<p class="sub" style="font-size:30px;color:var(--ink);width:1100px">A speech-to-text AI. It listens to audio and writes down what was said.</p>`, 'left:114px;top:255px')
    this.facts = el(`<div class="small" style="font-size:19px">Released by OpenAI in 2022, free and open source. Trained on 680,000 hours of audio.</div>`, 'left:114px;top:320px')
    this.wave = canvas(114, 420, 560, 140)
    this.arrow = el(`<div style="font:400 60px var(--sans);color:var(--quiet)">&rarr;</div>`, 'left:700px;top:448px')
    this.typed = el(`<p class="prose" style="font-size:30px;line-height:1.45"><span class="t"></span><span class="caret"></span></p>`,
      'left:790px;top:430px;width:700px;padding:22px 28px;background:#fff;border:1px solid var(--line);border-radius:10px')
    this.t = this.typed.querySelector('.t')
    this.t.style.opacity = 1
    this.caret = this.typed.querySelector('.caret')
    this.line = '"Take two tablets every six hours."'

    const uses = ['Captions', 'Meeting notes', 'Voicemails', "Doctor's visits"]
    this.usesHead = el(`<div class="label">What it's used for</div>`, 'left:114px;top:640px')
    this.uses = uses.map((u, i) => el(`<div style="font:500 26px var(--sans);padding:10px 20px;border:1.5px solid ${i === 3 ? 'var(--red)' : 'var(--line)'};border-radius:99px;background:#fff;color:${i === 3 ? 'var(--red)' : 'var(--ink)'}">${u}</div>`,
      `left:${114 + [0, 170, 395, 590][i]}px;top:680px`))
    this.nabla = el(`<p class="sub" style="font-size:21px;width:1100px">One Whisper-based tool for doctors' notes was used by <b style="color:var(--ink)">over 30,000 clinicians</b>, on about <b style="color:var(--ink)">7 million</b> medical visits.<br><span class="small">AP News, October 2024</span></p>`, 'left:114px;top:750px')

    this.prob = splitWords(el(`<div class="head" style="font-size:104px">It <span class="red">hallucinates.</span></div>`, 'left:110px;top:150px'))
    this.probSub = el(`<p class="sub" style="font-size:32px;color:var(--ink);width:1200px">When the audio goes quiet, Whisper can write whole sentences that nobody said. They look exactly like the real ones.</p>`, 'left:114px;top:300px')
    this.s1 = el(`<div class="big red" style="font-size:120px">8 in 10</div><p class="sub" style="font-size:24px;color:var(--ink);margin-top:10px">public-meeting transcripts had hallucinations,<br>in one researcher's check</p>`, 'left:114px;top:450px')
    this.s2 = el(`<div style="font:500 40px/1.3 var(--serif);width:600px">"decision-making contexts"</div><p class="sub" style="font-size:24px;color:var(--ink);margin-top:14px">are where OpenAI itself says<br>not to use Whisper</p>`, 'left:860px;top:470px')
    this.src = el(`<div class="small" style="font-size:15px">Sources: OpenAI (2022); AP News, "Researchers say an AI-powered transcription tool used in hospitals invents things no one ever said" (Oct 2024).</div>`, 'left:114px;top:800px;width:1380px')
  },
  render(t) {
    camera(t, [[0, 800, 450, 1.04], [9.4, 800, 450, 1], [9.8, 800, 450, 1.06], [19, 800, 450, 1]])
    const A = 9.6
    words(this.name, t, 0.2, A)
    show(this.what, t, 1.0, A)
    show(this.facts, t, 1.6, A)
    for (const n of [this.arrow, this.typed]) show(n, t, 2.4, A, 14)
    // a voice turning into words
    const { g, w, h } = this.wave
    g.clearRect(0, 0, w, h)
    const k = span(t, 2.2, 2.8) * (1 - span(t, A, A + 0.5))
    if (k > 0) {
      g.fillStyle = INK
      g.globalAlpha = k
      for (let i = 0; i < 70; i++) {
        const x = i * 8
        const env = Math.max(0, Math.sin(i * 0.21 + 0.4)) * (0.35 + 0.65 * Math.abs(Math.sin(i * 1.7 + t * 6)))
        const amp = (h / 2 - 8) * env * (t < 5.6 ? 1 : 0.15)
        g.fillRect(x, h / 2 - amp, 5, Math.max(2, amp * 2))
      }
      g.globalAlpha = 1
    }
    this.t.textContent = this.line.slice(0, Math.floor(this.line.length * lin(t, 2.8, 5.4)))
    this.caret.style.opacity = t < 6 && Math.floor(t * 2.2) % 2 === 0 ? 1 : 0
    show(this.usesHead, t, 5.6, A)
    this.uses.forEach((u, i) => {
      show(u, t, 5.8 + i * 0.3, A, 18)
      if (t < A) u.style.transform += ` scale(${Math.max(0.01, pop(t, 5.8 + i * 0.3, 0.6))})`
    })
    show(this.nabla, t, 7.2, A)

    words(this.prob, t, A + 0.2, 1e9, 0.12)
    show(this.probSub, t, A + 1.2)
    show(this.s1, t, A + 3)
    this.s1.querySelector('.big').textContent = `${Math.round(8 * span(t, A + 3, A + 4.2))} in 10`
    show(this.s2, t, A + 4.6)
    show(this.src, t, A + 5.4)
  },
}

// cold open: the transcript, then the line nobody said, struck
scenes.cold = {
  duration: 10,
  setup() {
    this.label = el('<div class="label">A pharmacy call, written down by OpenAI\'s Whisper</div>', 'left:180px;top:250px')
    this.card = el('<p class="prose" style="font-size:44px;line-height:1.5"><span class="real"></span><span class="bad"></span><span class="caret"></span></p>',
      'left:160px;top:300px;width:1280px;padding:40px 50px;background:#fff;border:1px solid var(--line);border-radius:12px')
    this.real = this.card.querySelector('.real')
    this.bad = this.card.querySelector('.bad')
    this.caret = this.card.querySelector('.caret')
    this.real.style.opacity = this.bad.style.opacity = 1
    this.realText = '"5 milliliters, every 6 hours. No more than 4 doses in a day.'
    this.badText = ' 5 milliliters in a day."'
    this.nobody = splitWords(el('<div class="head" style="font-size:64px">Nobody said that last line.</div>', 'left:180px;top:620px'))
  },
  render(t) {
    camera(t, [[0, 800, 450, 1.08], [6, 800, 450, 1], [10, 800, 450, 1.03]])
    show(this.label, t, 0.2)
    show(this.card, t, 0.2, 1e9, 16)
    const n = Math.floor(this.realText.length * lin(t, 0.8, 3.6))
    this.real.textContent = this.realText.slice(0, n)
    const m = Math.floor(this.badText.length * lin(t, 4.6, 5.8))
    this.bad.textContent = this.badText.slice(0, m)
    const strike = span(t, 6.6, 7.2)
    this.bad.style.color = strike > 0.3 ? RED : INK
    this.bad.style.backgroundImage = `linear-gradient(${RED}, ${RED}), linear-gradient(rgba(251,228,223,${strike}), rgba(251,228,223,${strike}))`
    this.bad.style.backgroundSize = `${strike * 100}% 4px, 100% 100%`
    this.bad.style.backgroundPosition = '0 58%, 0 0'
    this.bad.style.backgroundRepeat = 'no-repeat'
    this.caret.style.opacity = t < 6.4 && Math.floor(t * 2.2) % 2 === 0 ? 1 : 0
    words(this.nobody, t, 7.4)
  },
}

scenes.title = {
  duration: 6,
  setup() {
    this.name = splitWords(el('<div style="font:700 190px/1 var(--serif);letter-spacing:-.02em">Earwitness</div>', 'left:150px;top:230px'))
    // letters, not words, for the name
    const word = this.name._words[0]
    word.innerHTML = [...'Earwitness'].map(c => `<span class="wd">${c}</span>`).join('')
    this.letters = [...word.querySelectorAll('.wd')]
    this.wave = canvas(156, 450, 1290, 90)
    this.sub = splitWords(el('<div class="sub" style="font-size:36px;color:var(--ink)">Finds the words in a transcript that nobody said.</div>', 'left:156px;top:580px'))
  },
  render(t) {
    camera(t, drift(t, 6, 0.04))
    this.letters.forEach((s, i) => {
      const k = span(t, 0.2 + i * 0.05, 0.75 + i * 0.05)
      s.style.opacity = k
      s.style.transform = `translateY(${(1 - k) * 60}px) rotate(${(1 - k) * 8}deg)`
      s.style.filter = k < 1 ? `blur(${(1 - k) * 12}px)` : 'none'
    })
    const D = data.main.duration
    drawWave(this.wave, D * span(t, 0.6, 3), { band: span(t, 3.2, 4), playhead: t < 3.1 ? D * span(t, 0.6, 3) : null })
    words(this.sub, t, 1.6)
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
// Whisper's hallucinated words appear in the silence, a moment after the pharmacist stops
const INVENTED_AT = 45
// real Whisper mistakes in the pharmacy call, marked so they don't read as typos
const MISHEARD = { 'waging,': 'waiting', 'eye-guprofen': 'ibuprofen' }
const SCENE_INVENTED = 31 + (INVENTED_AT - 41.8)

scenes.problem = {
  duration: 54,
  // the stretches that play in real time, for the stitch step to lay under the video
  audio: [
    { at: 11, src: 'child_dose.wav', from: 0, dur: 2.4 },
    { at: 15.4, src: 'child_dose.wav', from: 16.9, dur: 14.1 },
    { at: 31, src: 'child_dose.wav', from: 41.8, dur: 6 },
  ],
  setup() {
    this.h1 = splitWords(el(`<div class="head" style="font-size:80px">AI writes down<br>what people say.</div>`, 'left:110px;top:150px'))
    const uses = ['Meetings and lectures', 'Interviews', 'Calls and voicemails', "Doctor's visits"]
    this.uses = uses.map((u, i) => el(`<div style="font:500 40px var(--serif)"><span class="tick"></span>${u}</div>`, `left:900px;top:${170 + i * 84}px`))
    this.whisper = splitWords(el(`<div class="sub" style="font-size:32px">Much of it runs on OpenAI's <b style="color:var(--ink)">Whisper</b>.</div>`, 'left:112px;top:540px'))

    this.h2 = el(`<div class="head" style="font-size:46px">A parent calls the pharmacy about their son's ibuprofen.<br><span class="sub" style="font-size:26px">Whisper writes the call down. Here is the real audio.</span></div>`, 'left:90px;top:56px')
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
      if (MISHEARD[w.w]) s.className = 'misheard'
      if (i) p.appendChild(document.createTextNode(' '))
      p.appendChild(s)
      return s
    })
    this.honest = el(`<div style="font:600 21px var(--sans);color:var(--ink);padding:8px 18px;border:1.5px solid var(--ink);border-radius:99px;background:#fff">Synthetic voices. Whisper's transcript is real and unedited.</div>`, 'left:92px;top:588px')
    this.misheard = el(`<div style="font:500 21px var(--sans);color:var(--ink-2)"><span class="misheard" style="opacity:1;color:var(--ink)">dotted</span> = real words Whisper misheard (waiting, ibuprofen)</div>`, 'left:720px;top:596px')
    this.silent = splitWords(el(`<div class="head" style="font-size:40px">The pharmacist has stopped talking. <span class="red">Whisper hasn't.</span></div>`, 'left:92px;top:640px'))

    this.stat1 = el(`<div class="big">1.4%</div><p class="sub" style="font-size:30px;margin-top:18px;color:var(--ink)">of Whisper transcripts<br>contained text nobody said</p>`, 'left:110px;top:220px')
    this.stat2 = el(`<div class="big red">38%</div><p class="sub" style="font-size:30px;margin-top:18px;color:var(--ink)">of those hallucinations<br>were harmful</p>`, 'left:800px;top:220px')
    this.src = el(`<div class="small">Koenecke et al., "Careless Whisper: Speech-to-Text Hallucination Harms", ACM FAccT 2024</div>`, 'left:112px;top:720px')
  },
  focus() {
    // where the hallucinated words sit, from layout offsets (unaffected by the camera)
    if (!this._focus) {
      const bad = this.spans.filter((s, i) => data.main.words[i].v === 'unheard')
      const card = this.textCard
      const x0 = card.offsetLeft + bad[0].offsetLeft
      const x1 = card.offsetLeft + bad[bad.length - 1].offsetLeft + bad[bad.length - 1].offsetWidth
      this._focus = [(x0 + x1) / 2 - 120, card.offsetTop + bad[0].offsetTop + 90]
      // put the "stopped talking" line right under the hallucinated words
      this.silent.style.left = `${Math.min(1520 - this.silent.offsetWidth, this._focus[0] - this.silent.offsetWidth / 2)}px`
    }
    return this._focus
  },
  render(t) {
    const [fx, fy] = this.focus()
    const I = SCENE_INVENTED
    camera(t, [[0, 800, 450, 1], [7, 800, 450, 1.03], [7.6, 800, 450, 1], [I - 0.6, 800, 450, 1], [I + 0.8, fx, fy, 1.45],
      [I + 3.4, fx, fy, 1.5], [I + 4.2, 800, 450, 1], [53, 800, 450, 1.03]])
    words(this.h1, t, 0.2, 7)
    this.uses.forEach((u, i) => {
      show(u, t, 1.4 + i * 0.45, 7)
      u.querySelector('.tick').style.width = `${span(t, 1.6 + i * 0.45, 2.2 + i * 0.45) * 26}px`
    })
    words(this.whisper, t, 3.8, 7)

    const D = data.main.duration
    const head = clipAt(t)
    show(this.h2, t, 7.6, I + 2.6)
    show(this.h3, t, I + 4.2, 45.6)
    for (const n of [this.box, this.textCard, this.honest]) show(n, t, 7.8, 45.6, 16)
    show(this.misheard, t, 16, I - 1, 12)
    this.wave.c.style.opacity = this.box.style.opacity
    const strike = span(t, I + 4.4, I + 5.2)
    const live = t < I + 3
    drawWave(this.wave, live ? head : D, { band: strike, playhead: live ? head : null })
    this.clock.textContent = `${mmss(head)} / ${mmss(D)}`
    this.clock.style.opacity = live ? this.box.style.opacity : 1 - span(t, I + 3, I + 3.5)
    const ff = skipping(t)
    if (ff) this.ff.firstChild.textContent = `skipping ${Math.round(ff[3] - ff[2])} s of hold silence`
    this.ff.style.opacity = PLAY.filter(([a, b, c, d]) => d - c > (b - a) * 1.5)
      .reduce((k, [a, b]) => Math.max(k, span(t, a - 0.1, a + 0.2) * (1 - span(t, b - 0.2, b + 0.1))), 0)
    data.main.words.forEach((w, i) => {
      const s = this.spans[i]
      const at = w.v === 'unheard' ? INVENTED_AT : w.a ?? 0
      const k = clamp((head - at) / 0.25)
      s.style.opacity = k
      if (w.v === 'unheard') {
        s.style.color = strike > 0.3 ? RED : INK
        s.style.backgroundImage = `linear-gradient(${RED}, ${RED}), linear-gradient(rgba(251,228,223,${strike}), rgba(251,228,223,${strike}))`
        s.style.backgroundSize = `${strike * 100}% 3px, 100% 100%`
        s.style.backgroundPosition = '0 60%, 0 0'
        s.style.backgroundRepeat = 'no-repeat'
      }
    })
    words(this.silent, t, I + 0.4, I + 3.4, 0.09)

    show(this.stat1, t, 46)
    this.stat1.querySelector('.big').textContent = count(t, 46, 47.6, 1.4, 1) + '%'
    show(this.stat2, t, 47.2)
    this.stat2.querySelector('.big').textContent = count(t, 47.2, 48.8, 38) + '%'
    show(this.src, t, 48.4)
  },
}

// what that one line does to the dose
scenes.stakes = {
  duration: 11,
  setup() {
    this.h = splitWords(el(`<div class="head" style="font-size:54px">Read later, the transcript gives two different doses.</div>`, 'left:110px;top:90px'))
    const row = (top, who, color) => el(`
      <div class="sub" style="font-size:24px;color:var(--ink);width:360px">${who}</div>
      <div class="track" style="position:absolute;left:400px;top:30px;width:760px;height:4px;background:var(--line)"></div>
      ${[0, 6, 12, 18, 24].map(h => `<div class="small" style="position:absolute;left:${400 + (h / 24) * 760 - 10}px;top:46px;font:13px var(--mono)">${h}h</div>`).join('')}
      <div class="tot" style="position:absolute;left:1210px;top:-4px;white-space:nowrap;font:600 54px var(--serif);color:${color}"></div>`,
      `left:110px;top:${top}px;width:1400px;height:90px`)
    this.r1 = row(300, 'What the pharmacist said:<br><b>5 ml every 6 hours</b>', INK)
    this.r2 = row(480, 'What Whisper added:<br><b class="red">"5 milliliters in a day."</b>', RED)
    this.doses = canvas(470, 260, 840, 340)
    this.foot = splitWords(el(`<div class="head" style="font-size:40px">Same call. <span class="red">A fourfold difference</span> in a child's dose.</div>`, 'left:110px;top:700px'))
  },
  render(t) {
    camera(t, drift(t, 11, 0.04))
    words(this.h, t, 0.2)
    show(this.r1, t, 1.2)
    show(this.r2, t, 4.4)
    const { g } = this.doses
    g.clearRect(0, 0, 800, 340)
    const cup = (x, y, k, color) => {
      if (k <= 0) return
      const s = Math.max(0, pop(k, 0, 1))
      g.save()
      g.translate(x, y)
      g.scale(s, s)
      g.fillStyle = color
      g.beginPath()
      g.arc(0, 0, 20, 0, Math.PI * 2)
      g.fill()
      g.fillStyle = '#fff'
      g.font = '600 15px Public Sans'
      g.textAlign = 'center'
      g.fillText('5', 0, 5)
      g.restore()
    }
    // rows sit 180 px apart; the track is 760 px wide starting 10 px into the canvas
    ;[0, 6, 12, 18].forEach((h, i) => cup(40 + (h / 24) * 760, 72, lin(t, 2 + i * 0.45, 2.8 + i * 0.45), INK))
    cup(40, 252, lin(t, 5.2, 6), RED)
    const tot1 = this.r1.querySelector('.tot')
    tot1.textContent = `${count(t, 2, 3.9, 20)} ml / day`
    tot1.style.opacity = span(t, 2, 2.4)
    const tot2 = this.r2.querySelector('.tot')
    tot2.textContent = `${count(t, 5.2, 6, 5)} ml / day`
    tot2.style.opacity = span(t, 5.2, 5.6)
    words(this.foot, t, 7)
  },
}

// what people do about this today, and why it leaves the gap open
scenes.landscape = {
  duration: 19,
  setup() {
    this.h = splitWords(el(`<div class="head" style="font-size:58px">Why isn't this solved already?</div>`, 'left:110px;top:70px'))
    this.lab = el(`<div class="label">What people try today, and the catch</div>`, 'left:112px;top:170px')
    const rows = [
      ['Cut silence before transcribing', "Can't check a transcript you already have"],
      ['Retrain the speech model', "Still research. Doesn't check your transcript"],
      ["Trust the model's own confidence", 'Same model that made the mistake'],
      ['Standard alignment tools', 'Missed 80% of hallucinated words in my test'],
      ['Have a person re-listen', 'Takes as long as the recording, every time'],
    ]
    this.rows = rows.map(([name, catchLine], i) => {
      const r = el(`
        <div style="position:absolute;left:0;top:0;width:560px;font:500 30px/1.2 var(--serif)">${name}</div>
        <div class="catch" style="position:absolute;left:600px;top:2px;width:780px;font:500 27px/1.2 var(--sans);color:var(--red)"><span style="font-weight:700;margin-right:14px">&times;</span>${catchLine}</div>`,
        `left:112px;top:${215 + i * 74}px;width:1400px;height:60px;border-bottom:1px solid var(--line)`)
      return r
    })
    this.ours = el(`
      <div style="font:700 34px/1.2 var(--serif)">Earwitness</div>
      <p style="font:500 26px/1.4 var(--sans);margin-top:10px;color:#ecebe6">Checks any finished transcript against its own audio, and points to the exact words nobody said.</p>`,
      'left:110px;top:610px;width:1380px;padding:26px 32px;background:var(--ink);color:#fff;border-radius:12px')
    this.foot = el(`<div class="small" style="font-size:15px">From a search of papers, GitHub and products, December 2026.</div>`, 'left:112px;top:800px')
  },
  render(t) {
    camera(t, drift(t, 19, 0.03))
    words(this.h, t, 0.2)
    show(this.lab, t, 0.8)
    const dim = span(t, 9.4, 10.2)
    this.rows.forEach((r, i) => {
      show(r, t, 1.2 + i * 1.4, 1e9, 16)
      r.style.opacity = +r.style.opacity * (1 - 0.45 * dim)
      const c = r.querySelector('.catch')
      const k = span(t, 1.8 + i * 1.4, 2.3 + i * 1.4)
      c.style.opacity = k
      c.style.transform = `translateX(${(1 - k) * -18}px)`
    })
    show(this.ours, t, 9.6, 1e9, 30)
    this.ours.style.transform += ` scale(${0.96 + 0.04 * pop(t, 9.6, 0.8)})`
    show(this.foot, t, 11)
  },
}

scenes.how = {
  duration: 28,
  setup() {
    const L = data.lattice
    this.title = el('<div class="label">How Earwitness checks a transcript</div>', 'left:90px;top:60px', hud)
    const step = (n, h, s) => el(`<div class="step">${n}</div><div class="head" style="font-size:38px">${h}</div><p class="sub" style="font-size:21px;margin-top:14px">${s}</p>`,
      'left:70px;top:120px;width:340px;padding:20px;background:rgba(246,245,241,.94);border-radius:10px', hud)
    this.s1 = step('Step 1', 'A second listener', 'A separate speech model hears the audio 50 times a second, letter by letter. It never sees the transcript.')
    this.s2 = step('Step 2', 'Line up every letter', "An alignment algorithm I wrote walks the transcript's letters across the sound.")
    this.s3 = step('Step 3', 'Skip what isn\'t there', 'Letters with no sound behind them get skipped instead of being forced onto silence. Skipped words get crossed out.')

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
    this.wordLabs = Object.entries(L.words).map(([wi, w]) => {
      const rows = L.rows.map((r, i) => (r.word === +wi ? i : -1)).filter(i => i >= 0)
      const mid = (rows[0] + rows[rows.length - 1] + 1) / 2
      const n = el(w.replace(/[.,]/g, ''), `left:${this.gx - 200}px;top:${this.gy + mid * this.ch - 13}px`)
      n.className = 'abs wordlab'
      n.dataset.w = wi
      return n
    })
    this.note = el(`<div style="font:600 24px var(--sans);color:var(--red);width:360px;line-height:1.35">No sound matches these letters. The aligner skips them.</div>`, `left:${this.gx + this.gw * 0.3}px;top:${this.gy + this.gh * 0.72}px`)
    // where the path is busiest, for the camera to follow
    const placed = L.path.map((r, f) => [r, f]).filter(([r]) => r >= 0)
    const [r1, f1] = placed[placed.length - 1]
    this.pathEnd = [this.gx + f1 * this.cw, this.gy + r1 * this.ch]
  },
  render(t) {
    const L = data.lattice
    const [ex, ey] = this.pathEnd
    camera(t, [[0, 800, 450, 1], [9, 800, 450, 1.02], [10, ex - 60, ey - 60, 1.55], [14.8, ex, ey, 1.6], [16, 980, 470, 1], [28, 980, 470, 1.03]])
    show(this.title, t, 0.2)
    show(this.s1, t, 0.6, 8.8)
    show(this.s2, t, 9.2, 15.4)
    show(this.s3, t, 15.8)
    const appear = span(t, 1, 2)
    for (const n of [...this.letters, ...this.wordLabs, this.axis, this.axis2, this.timeLab]) n.style.opacity = appear

    const { g } = this.grid
    g.clearRect(0, 0, this.gw, this.gh)
    const tint = span(t, 16, 17)
    for (let r = 0; r < this.R; r++) {
      if (this.bad.has(L.rows[r].word) && tint > 0) {
        g.fillStyle = `rgba(251,228,223,${tint})`
        g.fillRect(0, r * this.ch, this.gw * tint, this.ch)
      }
    }
    // letter probabilities sweep in left to right, brightest at the sweep's edge
    const sweep = this.F * lin(t, 1.6, 7.6)
    for (let f = 0; f < Math.ceil(sweep); f++) {
      const fresh = clamp(1 - (sweep - f) / 12)
      for (let r = 0; r < this.R; r++) {
        const p = L.p[r][f]
        if (p < 0.03) continue
        g.fillStyle = fresh > 0 ? `rgba(43,92,142,${Math.min(1, p) * (0.4 + 0.5 * fresh)})` : `rgba(27,26,24,${Math.min(1, p) * 0.9})`
        g.fillRect(f * this.cw, r * this.ch + 2, this.cw + 0.3, this.ch - 4)
      }
    }
    // the aligner's path, with a glowing head
    const upto = Math.floor(this.F * lin(t, 10, 14.6))
    g.save()
    g.strokeStyle = BLUE
    g.lineWidth = 4
    g.lineJoin = 'round'
    g.shadowColor = 'rgba(43,92,142,.5)'
    g.shadowBlur = 10
    g.beginPath()
    let last = null
    for (let f = 0; f < upto; f++) {
      const r = L.path[f]
      if (r < 0) continue
      const x = f * this.cw + this.cw / 2
      const y = r * this.ch + this.ch / 2
      if (!last) g.moveTo(x, y)
      else g.lineTo(x, y)
      last = { x, y, r }
    }
    g.stroke()
    if (last && t < 16) {
      g.fillStyle = BLUE
      g.shadowBlur = 20
      g.beginPath()
      g.arc(last.x, last.y, 7 + Math.sin(t * 8) * 1.5, 0, Math.PI * 2)
      g.fill()
    }
    g.restore()
    this.letters.forEach((n, r) => {
      const on = last && last.r === r && t < 15
      n.style.color = on ? BLUE : ''
      n.style.transform = on ? 'scale(1.5)' : 'none'
    })
    // the skip: a dashed jump over the hallucinated rows to the end
    const jump = span(t, 16, 18)
    if (last && jump > 0) {
      const badRows = [...Array(this.R).keys()].filter(r => this.bad.has(L.rows[r].word))
      const endY = (badRows[badRows.length - 1] + 1) * this.ch
      const endX = this.gw - 4
      g.save()
      g.strokeStyle = RED
      g.lineWidth = 4
      g.shadowColor = 'rgba(192,51,31,.45)'
      g.shadowBlur = 12
      g.setLineDash([12, 9])
      g.lineDashOffset = -t * 40
      g.beginPath()
      const cx = (last.x + endX) / 2
      const cy = Math.min(last.y, endY) - this.gh * 0.28
      g.moveTo(last.x, last.y)
      const steps = 80
      let px = last.x, py = last.y
      for (let i = 1; i <= steps * jump; i++) {
        const k = i / steps
        px = (1 - k) ** 2 * last.x + 2 * (1 - k) * k * cx + k * k * endX
        py = (1 - k) ** 2 * last.y + 2 * (1 - k) * k * cy + k * k * endY
        g.lineTo(px, py)
      }
      g.stroke()
      g.setLineDash([])
      g.fillStyle = RED
      g.beginPath()
      g.arc(px, py, 6, 0, Math.PI * 2)
      g.fill()
      g.restore()
    }
    show(this.note, t, 17.4)
    const strike = span(t, 18, 18.8)
    for (const n of this.wordLabs) {
      if (!this.bad.has(+n.dataset.w)) continue
      n.style.color = strike > 0.5 ? RED : INK
      n.style.textDecoration = strike > 0.5 ? `line-through 3px ${RED}` : 'none'
    }
    this.letters.forEach((n, r) => {
      if (this.bad.has(L.rows[r].word) && strike > 0.5) n.style.color = RED
    })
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
    this.h = splitWords(el(`<div class="head" style="font-size:54px">Why not just check Whisper's own timestamps?</div>`, 'left:110px;top:70px'))
    this.l1 = el('<div class="label">Real words wrongly flagged, held-out clips</div>', 'left:112px;top:205px')
    this.a1 = barRow(245, "Whisper's timestamps<br>+ voice check", '#9a968c')
    this.a2 = barRow(320, 'Earwitness', INK)
    this.callout = el(`<div class="big" style="font-size:110px;transform-origin:0 70%">5&times;</div><div class="sub" style="color:var(--ink)">fewer false alarms</div>`, 'left:1290px;top:225px')
    this.l2 = el(`<div class="label">Hallucinated words caught, no pause to hide in</div>`, 'left:112px;top:480px')
    this.b1 = barRow(520, 'Standard forced<br>alignment', '#9a968c')
    this.b2 = barRow(595, 'Earwitness', INK)
    this.foot = el(`<div class="small">Held-out set: 6 voices, scripts never tuned on, real Whisper output. Bottom: a made-up sentence spliced into 150 real LibriSpeech recordings. Full method in eval/RESULTS.md.</div>`, 'left:112px;top:760px;width:1380px')
  },
  render(t) {
    camera(t, drift(t, 17, 0.03))
    words(this.h, t, 0.2)
    show(this.l1, t, 0.8)
    for (const r of [this.a1, this.a2]) show(r.row, t, 1)
    const k1 = span(t, 1.4, 2.8), k2 = span(t, 1.6, 3.0)
    setBar(this.a1, k1, 1, `${Math.round(51 * k1)} (4.4%)`)
    setBar(this.a2, k2, 9 / 51, `${Math.round(9 * k2)} (0.8%)`)
    this.callout.style.opacity = span(t, 3.6, 3.9)
    this.callout.querySelector('.big').style.transform = `scale(${pop(t, 3.6, 0.9)})`
    show(this.l2, t, 7.2)
    for (const r of [this.b1, this.b2]) show(r.row, t, 7.4)
    const k3 = span(t, 7.8, 9.4), k4 = span(t, 8.0, 9.6)
    setBar(this.b1, k3, 0.20, `${Math.round(20 * k3)}%`)
    setBar(this.b2, k4, 0.96, `${Math.round(96 * k4)}%`)
    show(this.foot, t, 10.4)
  },
}

scenes.results = {
  duration: 23,
  setup() {
    this.h = splitWords(el(`<div class="head" style="font-size:54px">I measured it<br>on real people.</div>`, 'left:110px;top:90px'))
    this.sub = el(`<p class="sub" style="width:560px;font-size:23px">360 Whisper transcripts of LibriSpeech readers, with 4 to 12 seconds of silence, noise, hum or music between their sentences.</p>`, 'left:112px;top:240px')
    this.n1 = el(`<div class="big red" style="font-size:110px">28</div><p class="sub" style="color:var(--ink)">transcripts where<br>Whisper hallucinated text</p>`, 'left:112px;top:420px')
    this.n2 = el(`<div class="big" style="font-size:110px">28</div><p class="sub" style="color:var(--ink)">flagged by<br>Earwitness</p>`, 'left:430px;top:420px')
    this.dots = canvas(780, 110, 760, 480)
    this.legend = el(`<div class="small" style="font-size:16px">each dot is one transcript</div>`, 'left:780px;top:600px')
    this.row = el(`<div style="display:flex;gap:80px">
      <div><div class="big" style="font-size:64px">90%</div><p class="sub" style="font-size:21px">of hallucinated words caught</p></div>
      <div><div class="big" style="font-size:64px">2 <span style="font-size:36px">of 19,118</span></div><p class="sub" style="font-size:21px">real words wrongly flagged</p></div>
      <div><div class="big" style="font-size:64px">1 <span style="font-size:36px">of 360</span></div><p class="sub" style="font-size:21px">hallucinated text without the pauses</p></div>
    </div>`, 'left:112px;top:680px')
    this.order = data.dots
    // ripple out from the middle of the grid
    const cols = 24, gap = 760 / cols
    this.pos = this.order.map((_, i) => [(i % cols) * gap + gap / 2, Math.floor(i / cols) * gap + gap / 2])
    const far = Math.hypot(380, 240)
    this.delay = this.pos.map(([x, y]) => Math.hypot(x - 380, y - 240) / far)
    let n = 0
    this.ringOrder = this.order.map(([hal]) => (hal ? n++ : -1))
  },
  render(t) {
    camera(t, [[0, 800, 450, 1], [5, 820, 430, 1.06], [12.5, 820, 430, 1.07], [14, 800, 450, 1], [23, 800, 450, 1.02]])
    words(this.h, t, 0.2)
    show(this.sub, t, 0.8)
    const { g, w, h } = this.dots
    g.clearRect(0, 0, w, h)
    const red = span(t, 5, 7)
    this.order.forEach(([hal, caught], i) => {
      const d = 1.4 + this.delay[i] * 1.8
      const k = pop(t, d, 0.6)
      if (t < d) return
      const [x, y] = this.pos[i]
      const pulse = hal && t > 5 && t < 10 ? 1 + 0.25 * Math.max(0, Math.sin((t - 5) * 5 + i)) : 1
      g.save()
      if (hal && red > 0) {
        g.shadowColor = `rgba(192,51,31,${0.6 * red})`
        g.shadowBlur = 14
      }
      g.beginPath()
      g.arc(x, y, Math.max(0, 9 * k * (hal ? 1 + 0.15 * red : 1) * pulse), 0, Math.PI * 2)
      g.fillStyle = hal && red > 0 ? `rgb(${Math.round(207 + (192 - 207) * red)},${Math.round(203 + (51 - 203) * red)},${Math.round(193 + (31 - 193) * red)})` : QUIET
      g.fill()
      g.restore()
      if (hal && caught) {
        const ring = span(t, 10 + this.ringOrder[i] * 0.06, 10.5 + this.ringOrder[i] * 0.06)
        if (ring > 0) {
          g.beginPath()
          g.arc(x, y, 9 + 6 * ring, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * ring)
          g.strokeStyle = INK
          g.lineWidth = 2.5
          g.stroke()
        }
      }
    })
    show(this.legend, t, 2.4)
    show(this.n1, t, 5.6)
    this.n1.querySelector('.big').textContent = count(t, 5.6, 7.4, 28)
    show(this.n2, t, 10.4)
    this.n2.querySelector('.big').textContent = count(t, 10.4, 12.2, 28)
    show(this.row, t, 14)
  },
}

scenes.models = {
  duration: 5.5,
  setup() {
    this.h = splitWords(el(`<div class="head" style="font-size:54px">Not just Whisper.</div>`, 'left:110px;top:90px'))
    this.sub = el(`<p class="sub" style="font-size:23px">The same recordings, run through 9 other speech-to-text setups, with long noisy gaps.</p>`, 'left:112px;top:180px')
    const row = (top, name, made, flagged, wrong, red) => el(`<div style="display:grid;grid-template-columns:360px 330px 300px 420px;align-items:baseline;font:500 30px var(--sans);color:var(--ink)">
      <div style="font:600 32px var(--serif)">${name}</div><div${red ? ' class="red"' : ''}>${made}</div><div>${flagged}</div><div>${wrong}</div></div>`, `left:112px;top:${top}px`)
    this.head = el(`<div style="display:grid;grid-template-columns:360px 330px 300px 420px" class="label">
      <div>model</div><div>made up text in</div><div>flagged by Earwitness</div><div>real words wrongly flagged</div></div>`, 'left:112px;top:290px')
    this.rows = [
      row(350, 'Whisper', '28 of 360', 'all 28', '2 of 19,118', true),
      row(450, '9 other models', '85 of 1,380', '83', '216 of 69,455', true),
    ]
    this.foot = el(`<p class="sub" style="width:1300px;font-size:23px">Moonshine, Vosk, Parakeet, Canary, Conformer, Zipformer. They make up filler and loops, not sentences; Earwitness struck 3,676 of the 3,689 words they made up in the gaps.</p>`, 'left:112px;top:660px')
  },
  render(t) {
    camera(t, drift(t, 5.5, 0.03))
    words(this.h, t, 0.2)
    show(this.sub, t, 0.6)
    show(this.head, t, 1.0)
    this.rows.forEach((r, i) => show(r, t, 1.3 + i * 0.7))
    show(this.foot, t, 3.2)
  },
}

// held-out medical results, from eval/heldout_calls.py (FastConformer second opinion, as the FRONTIER demo runs)
const CLINIC = {
  hours: '6.2', calls: 42, made: 10, caught: 9, events: '8 of 8', alarms: 6,
  more: 'PriMock57: mock GP consultations with real doctors and actor patients, recorded over video call.',
}

scenes.clinic = {
  duration: 13,
  setup() {
    this.h = splitWords(el(`<div class="head" style="font-size:54px">Then mock consultations with real doctors.</div>`, 'left:110px;top:90px'))
    this.sub = el(`<p class="sub" style="width:1300px;font-size:23px">${CLINIC.calls} consultations, ${CLINIC.hours} hours of unscripted conversation, none of it used while building Earwitness. Whisper tiny made up ${CLINIC.made} passages of 3 or more words.</p>`, 'left:112px;top:180px')
    const stat = (left, big, text, red) => el(`<div class="big${red ? ' red' : ''}" style="font-size:110px">${big}</div><p class="sub" style="color:var(--ink)">${text}</p>`, `left:${left}px;top:330px`)
    this.s1 = stat(112, CLINIC.made, 'passages Whisper<br>made up', true)
    this.s2 = stat(470, CLINIC.caught, 'caught by<br>Earwitness')
    this.s3 = stat(830, CLINIC.events.split(' ')[0] + ' <span style="font-size:48px">of ' + CLINIC.events.split(' ')[2] + '</span>', 'separate inventions<br>flagged')
    this.s4 = stat(1230, CLINIC.alarms, 'false alarms<br>per hour of talk')
    this.foot = el(`<p class="sub" style="width:1350px;font-size:19px">${CLINIC.more} Most inventions were loops like &ldquo;Bye. Bye. Bye.&rdquo; Checked with a second, small speech model that re-listens to every struck passage.</p>`, 'left:112px;top:600px')
    this.shortcut = el(`<p class="sub" style="width:1350px;font-size:21px;color:var(--ink)">The shortcut, striking whatever a second recognizer didn't also write, catches as many but raises 26 to 329 false alarms an hour.</p>`, 'left:112px;top:700px')
    this.harder = el(`<p class="sub" style="width:1350px;font-size:21px;color:var(--ink)">Harder: 56 genuine, unscripted recordings (Santa Barbara Corpus, 21.8 hours, busy rooms). In a hand-checked sample it caught 8 of 14 made-up passages, with 12 false alarms an hour.</p>`, 'left:112px;top:770px')
  },
  render(t) {
    camera(t, drift(t, 13, 0.03))
    words(this.h, t, 0.2)
    show(this.sub, t, 0.8)
    show(this.s1, t, 1.6)
    this.s1.querySelector('.big').textContent = count(t, 1.6, 2.6, CLINIC.made)
    show(this.s2, t, 2.8)
    this.s2.querySelector('.big').textContent = count(t, 2.8, 3.8, CLINIC.caught)
    show(this.s3, t, 4.2)
    show(this.s4, t, 5.4)
    show(this.foot, t, 5.8)
    show(this.shortcut, t, 6.8)
    show(this.harder, t, 8.4)
  },
}

scenes.end = {
  duration: 9,
  setup() {
    this.a = splitWords(el(`<div class="head" style="font-size:72px">Speech-to-text tells you what was said.</div>`, 'left:150px;top:250px'))
    this.b = splitWords(el(`<div class="head red" style="font-size:72px">Earwitness tells you what wasn't.</div>`, 'left:150px;top:350px'))
    this.name = el(`<div style="font:700 52px var(--serif)">Earwitness</div><div class="uline"></div><p class="sub" style="margin-top:14px">For anyone reading a transcript they can't re-listen to. Tested on Whisper and 9 other speech models.</p>`, 'left:152px;top:560px')
    this.event = el(`<div style="display:flex;gap:56px;font:500 26px var(--sans);color:var(--ink)">
      <div><span class="label" style="margin-right:12px">Try it in one click</span>${new URLSearchParams(location.search).get('demo') || 'earwitness-ten.vercel.app'}</div>
      <div><span class="label" style="margin-right:12px">Code</span>github.com/qwelpl/earwitness</div></div>`, 'left:154px;top:720px')
  },
  render(t) {
    camera(t, drift(t, 9, 0.05))
    words(this.a, t, 0.3, 1e9, 0.1)
    words(this.b, t, 1.8, 1e9, 0.1)
    show(this.name, t, 3.4)
    this.name.querySelector('.uline').style.width = `${span(t, 3.8, 4.8) * 290}px`
    show(this.event, t, 4)
  },
}

const name = new URLSearchParams(location.search).get('scene') || 'title'
const scene = scenes[name]
// slides play slower than they were timed and hold at the end, so there's time to read them.
// Scenes with live audio can't be slowed, they only get the hold.
const STRETCH = scene.audio ? 1 : 1.3
const HOLD = scene.audio ? 2.5 : 1.5
window.sceneStretch = STRETCH
window.sceneDuration = scene.duration * STRETCH + HOLD
window.sceneAudio = scene.audio || []
window.ready = (async () => {
  await scene.setup()
  await document.fonts.ready
  scene.render(0)
})()
window.render = t => scene.render(t / STRETCH)

// open the page with ?scene=name&play to watch a scene loop in real time
if (new URLSearchParams(location.search).has('play')) {
  window.ready.then(() => {
    const t0 = performance.now()
    const tick = () => {
      const t = (performance.now() - t0) / 1000
      scene.render((t % window.sceneDuration) / STRETCH)
      requestAnimationFrame(tick)
    }
    tick()
  })
}
