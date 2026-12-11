// Builds the demo video: animated scenes, recordings of the app, then one file.
// Needs the app running on :8731 (python -m uvicorn earwitness.server:app --port 8731).
// Usage: node video/record.mjs [step or part ...]
//   steps: scenes clips stitch guide (default: all); a part name runs just that part
import { writeFileSync, readFileSync, existsSync, mkdirSync } from 'node:fs'
import { execFileSync, spawn } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { launch, newPage, CURSOR, AUDIO_LOG, pointAt, clickOn, zoomTo, zoomOut, recordLive, encoder, BASE, FPS } from './browser.mjs'

const dir = fileURLToPath(new URL('.', import.meta.url))
const root = dir + '../'
const out = dir + 'out/'
mkdirSync(out, { recursive: true })
const steps = process.argv.slice(2)
const want = s => !steps.length || steps.includes(s)
const only = names => {
  const picked = names.filter(n => steps.includes(n))
  return picked.length ? picked : names
}

const ORDER = ['title', 'problem', 'transcribe', 'check', 'how', 'versus', 'results', 'real', 'end']
const SCENES = ['title', 'problem', 'how', 'versus', 'results', 'end']

const box = (page, sel) => page.locator(sel).first().boundingBox()
const visible = (page, id) => page.waitForSelector(`#${id}:not([hidden])`, { timeout: 120000 })
const pause = page => page.evaluate(() => document.getElementById('audio').pause())

async function open(browser, query, ready) {
  const page = await newPage(browser)
  await page.addInitScript(CURSOR)
  await page.addInitScript(AUDIO_LOG)
  await page.goto(`${BASE}/?${query}`)
  await page.waitForSelector('.sample')
  if (ready) await ready(page)
  await page.mouse.move(1100, 650)
  page._cursor = { x: 1100, y: 650 }
  await page.waitForTimeout(600)
  return page
}

const clips = {
  // pick the pharmacy call, hear the start of it, let Whisper transcribe
  transcribe: {
    query: 'sample=child_dose.wav&model=tiny.en',
    async run(page) {
      await page.waitForTimeout(800)
      await clickOn(page, '.sample[data-file="child_dose.wav"]', { ms: 900 })
      await page.waitForTimeout(500)
      await clickOn(page, '#preview')
      await page.waitForTimeout(2800)
      await clickOn(page, '#preview', { ms: 300 })
      await page.waitForTimeout(500)
      await clickOn(page, '#go', { ms: 900 })
      await visible(page, 'stage')
      await page.waitForTimeout(900)
      const p = await box(page, '.plain')
      await zoomTo(page, { x: p.x - 40, y: p.y - 110, w: p.width + 80, h: p.height + 220 }, 1300)
      await page.waitForTimeout(5200)
      await zoomOut(page)
      await page.waitForTimeout(400)
    },
  },

  // check it: the struck passage, the silence behind it, a real word, the corrected text
  check: {
    query: 'sample=child_dose.wav&model=tiny.en&run',
    ready: page => visible(page, 'stage'),
    async run(page) {
      await page.waitForTimeout(700)
      await clickOn(page, '#verify', { ms: 900 })
      await visible(page, 'report')
      await page.waitForTimeout(700)
      const v = await box(page, '#verdict')
      await zoomTo(page, { x: v.x - 30, y: v.y - 70, w: 1000, h: 330 }, 1200)
      await page.waitForTimeout(2600)
      await zoomOut(page)
      await page.waitForTimeout(300)
      await clickOn(page, '.finding', { ms: 900 })
      await page.waitForTimeout(400)
      const f = await box(page, '.finding')
      const pop = await box(page, '#pop')
      const x0 = Math.min(f.x, pop.x) - 40, y0 = Math.min(f.y, pop.y) - 120
      await zoomTo(page, { x: x0, y: y0, w: Math.max(f.x + f.width, pop.x + pop.width) - x0 + 40, h: Math.max(f.y + f.height, pop.y + pop.height) - y0 + 40 }, 1200)
      await page.waitForTimeout(3600)
      await pause(page)
      await zoomOut(page)
      // a word the pharmacist really said
      const cup = await page.$$eval('.w', ws => ws.findIndex(w => w.textContent.startsWith('hours')))
      await clickOn(page, `.w[data-i="${cup}"]`, { ms: 900 })
      await page.waitForTimeout(400)
      const w = await box(page, `.w[data-i="${cup}"]`)
      const pop2 = await box(page, '#pop')
      await zoomTo(page, { x: w.x - 300, y: w.y - 120, w: 900, h: pop2.y + pop2.height - w.y + 160 }, 1100)
      await page.waitForTimeout(2800)
      await pause(page)
      await zoomOut(page)
      // the misspelt medicine: speech is there, but "eye-guprofen" isn't a word
      await clickOn(page, '.finding.drug', { ms: 900 })
      await page.waitForTimeout(400)
      const d = await box(page, '.finding.drug')
      const di = await page.$eval('.finding.drug', b => b.dataset.i)
      const dw = await box(page, `.w[data-i="${di}"]`)
      const pop3 = await box(page, '#pop')
      const x1 = Math.min(dw.x, pop3.x) - 40, y1 = Math.min(dw.y, d.y) - 60
      await zoomTo(page, { x: x1, y: y1, w: Math.max(d.x + d.width, pop3.x + pop3.width) - x1 + 40, h: Math.max(d.y + d.height, pop3.y + pop3.height) - y1 + 40 }, 1100)
      await page.waitForTimeout(3800)
      await pause(page)
      await zoomOut(page)
      await clickOn(page, '[data-view="clean"]', { ms: 800 })
      await page.waitForTimeout(500)
      const c = await box(page, '#clean')
      await zoomTo(page, { x: c.x - 30, y: c.y - 30, w: c.width + 60, h: c.height + 60 }, 1100)
      await page.waitForTimeout(3400)
      await zoomOut(page)
      await page.waitForTimeout(300)
    },
  },

  // a real human voice: Whisper tiny signs off with "Thank you very much."
  real: {
    query: 'sample=reader_pauses.wav&model=tiny.en',
    async run(page) {
      await page.waitForTimeout(600)
      await clickOn(page, '.sample[data-file="reader_pauses.wav"]', { ms: 800 })
      await clickOn(page, '#preview', { ms: 500 })
      await page.waitForTimeout(4200)
      await clickOn(page, '#preview', { ms: 300 })
      await clickOn(page, '#go', { ms: 800 })
      await visible(page, 'stage')
      await page.waitForTimeout(400)
      const p = await box(page, '.plain')
      await zoomTo(page, { x: p.x - 40, y: p.y - 80, w: p.width + 80, h: p.height + 160 }, 1000)
      await page.waitForTimeout(2600)
      await zoomOut(page, 800)
      await clickOn(page, '#verify', { ms: 800 })
      await visible(page, 'report')
      await page.waitForTimeout(700)
      await clickOn(page, '.finding', { ms: 800 })
      await page.waitForTimeout(300)
      const t = await box(page, '#prose')
      const pop = await box(page, '#pop')
      const x0 = t.x - 30, y0 = t.y - 60
      await zoomTo(page, { x: x0, y: y0, w: Math.max(t.x + t.width, pop.x + pop.width) - x0 + 30, h: Math.max(t.y + t.height, pop.y + pop.height) - y0 + 30 }, 1100)
      await page.waitForTimeout(3400)
      await pause(page)
      await zoomOut(page)
      await page.waitForTimeout(400)
    },
  },
}

const info = existsSync(out + 'clips.json') ? JSON.parse(readFileSync(out + 'clips.json', 'utf8')) : {}

if (want('scenes') || want('clips') || SCENES.some(want) || Object.keys(clips).some(want)) {
  const browser = await launch()

  if (want('scenes') || SCENES.some(s => steps.includes(s))) {
    // the scenes load fonts and data from the repo, so serve it
    const server = spawn('python3', ['-m', 'http.server', '8732', '--bind', '127.0.0.1', '--directory', root], { stdio: 'ignore' })
    await new Promise(r => setTimeout(r, 1200))
    try {
      for (const name of only(SCENES)) {
        const page = await newPage(browser)
        await page.goto(`http://127.0.0.1:8732/video/scenes.html?scene=${name}`, { waitUntil: 'networkidle' })
        await page.evaluate(() => window.ready)
        const dur = await page.evaluate(() => window.sceneDuration)
        const audio = await page.evaluate(() => window.sceneAudio)
        const ff = encoder(out + name + '.mp4', ['-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg', '-i', '-'])
        for (let i = 0; i < dur * FPS; i++) {
          await page.evaluate(t => window.render(t), i / FPS)
          const shot = await page.screenshot({ type: 'jpeg', quality: 92 })
          if (!ff.stdin.write(shot)) await new Promise(r => ff.stdin.once('drain', r))
        }
        ff.stdin.end()
        await ff.done
        await page.close()
        info[name] = { secs: dur, audio }
        writeFileSync(out + 'clips.json', JSON.stringify(info, null, 2))
        console.log(`scene ${name}: ${dur}s`)
      }
    } finally {
      server.kill()
    }
  }

  if (want('clips') || Object.keys(clips).some(c => steps.includes(c))) {
    for (const name of only(Object.keys(clips))) {
      const c = clips[name]
      const page = await open(browser, c.query, c.ready)
      const r = await recordLive(page, out + name + '.mp4', () => c.run(page))
      await page.close()
      info[name] = r
      writeFileSync(out + 'clips.json', JSON.stringify(info, null, 2))
      console.log(`clip ${name}: ${r.secs.toFixed(1)}s, audio ${r.audio.map(a => `${a.at.toFixed(1)}s+${a.dur.toFixed(1)}`).join(' ')}`)
    }
  }

  await browser.close()
}

const probe = f => +execFileSync('ffprobe', ['-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', f]).toString()

if (want('stitch')) {
  const X = 0.4
  const parts = ORDER.map(n => ({ name: n, file: out + n + '.mp4', dur: probe(out + n + '.mp4') }))
  const args = ['-y', '-loglevel', 'error']
  for (const p of parts) args.push('-i', p.file)
  let filter = parts.map((_, i) => `[${i}:v]setsar=1,format=yuv420p[n${i}];`).join('')
  let prev = '[n0]'
  let at = parts[0].dur
  const starts = [0]
  for (let i = 1; i < parts.length; i++) {
    const offset = at - X
    starts.push(offset)
    const label = i === parts.length - 1 ? '[v]' : `[x${i}]`
    filter += `${prev}[n${i}]xfade=transition=fade:duration=${X}:offset=${offset.toFixed(3)}${label};`
    prev = label
    at = offset + parts[i].dur
  }
  const total = at

  // the app's audio, placed where it played in each recording
  const segs = []
  parts.forEach((p, i) => {
    for (const a of info[p.name]?.audio || []) {
      if (a.dur < 0.05) continue
      const file = root + 'samples/' + decodeURIComponent(a.src.split(/[?#]/)[0].split('/').pop())
      segs.push({ file, from: a.from, dur: a.dur, at: starts[i] + a.at })
    }
  })
  let n = parts.length
  for (const s of segs) args.push('-i', s.file)
  if (segs.length) {
    segs.forEach((s, j) => {
      const ms = Math.round(s.at * 1000)
      filter += `[${n + j}:a]atrim=start=${s.from.toFixed(3)}:duration=${s.dur.toFixed(3)},asetpts=PTS-STARTPTS,` +
        `aresample=48000,afade=t=in:d=0.05,afade=t=out:st=${Math.max(0, s.dur - 0.08).toFixed(3)}:d=0.08,adelay=${ms}|${ms}[a${j}];`
    })
    filter += segs.map((_, j) => `[a${j}]`).join('') + `amix=inputs=${segs.length}:normalize=0,apad,atrim=0:${total.toFixed(3)},volume=1.6,alimiter=limit=0.89:level=false[a]`
  } else {
    filter += `anullsrc=r=48000:cl=mono,atrim=0:${total.toFixed(3)}[a]`
  }
  args.push('-filter_complex', filter, '-map', '[v]', '-map', '[a]',
    '-c:v', 'libx264', '-preset', 'slow', '-crf', '19', '-pix_fmt', 'yuv420p',
    '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
    '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', out + 'earwitness-demo.mp4')
  execFileSync('ffmpeg', args, { stdio: 'inherit' })
  const timing = parts.map((p, i) => ({ part: p.name, start: +starts[i].toFixed(2), end: +(starts[i] + p.dur).toFixed(2) }))
  writeFileSync(out + 'timing.json', JSON.stringify(timing, null, 2))
  console.log(timing.map(p => `${p.part.padEnd(11)} ${p.start.toFixed(1).padStart(6)} - ${p.end.toFixed(1)}`).join('\n'))
  console.log('total', probe(out + 'earwitness-demo.mp4').toFixed(1), 's')
}

if (want('guide')) {
  // voiceover script, captions, and a practice copy of the video with the lines on screen
  const { lines } = await import('./voiceover.mjs')
  const timing = JSON.parse(readFileSync(out + 'timing.json', 'utf8'))
  const startOf = Object.fromEntries(timing.map(p => [p.part, p.start]))
  const ts = s => {
    const ms = Math.round(s * 1000)
    const pad = (n, w = 2) => String(n).padStart(w, '0')
    return `${pad(Math.floor(ms / 3600000))}:${pad(Math.floor(ms / 60000) % 60)}:${pad(Math.floor(ms / 1000) % 60)},${pad(ms % 1000, 3)}`
  }
  const mmss = s => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, '0')}`
  const abs = lines.map(l => ({ ...l, a: startOf[l.part] + l.from, b: startOf[l.part] + l.to }))
  for (const l of abs) {
    const wps = l.say.split(/\s+/).length / (l.b - l.a)
    if (wps > 2.9) console.log(`fast (${wps.toFixed(1)} words/s): ${l.say}`)
  }
  writeFileSync(out + 'voiceover.srt', abs.map((l, i) => `${i + 1}\n${ts(l.a)} --> ${ts(l.b)}\n${l.say}\n`).join('\n'))

  const total = probe(out + 'earwitness-demo.mp4')
  let md = `# Voiceover script\n\n\`video/out/earwitness-demo.mp4\` (${mmss(total)}) has the app's own audio (the patient, the silence) but no narration. Read each line when its time comes up. \`video/out/earwitness-demo-guide.mp4\` is the same video with these lines as captions, so you can read along while you record.\n\n`
  md += '| Time | On screen | Say |\n|---|---|---|\n'
  for (const l of abs) md += `| ${mmss(l.a)} to ${mmss(l.b)} | ${l.screen} | ${l.say} |\n`
  md += '\nGenerated by `node video/record.mjs guide` from `video/voiceover.mjs`.\n'
  writeFileSync(root + 'docs/VOICEOVER.md', md)

  const style = 'FontName=Helvetica,FontSize=15,PrimaryColour=&H00FFFFFF,BackColour=&HA0000000,BorderStyle=4,Outline=0,Shadow=0,MarginV=24'
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-i', 'earwitness-demo.mp4', '-vf', `subtitles=voiceover.srt:force_style='${style}'`,
    '-c:v', 'libx264', '-preset', 'medium', '-crf', '23', '-pix_fmt', 'yuv420p', '-c:a', 'copy', 'earwitness-demo-guide.mp4'], { cwd: out, stdio: 'inherit' })
  console.log('guide: voiceover.srt, earwitness-demo-guide.mp4, docs/VOICEOVER.md')
}
