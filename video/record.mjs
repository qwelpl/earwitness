// Builds the demo video: animated scenes, recordings of the app, then one file.
// Needs the app running on :8731 (python -m uvicorn earwitness.server:app --port 8731).
// Usage: node video/record.mjs [step or part ...]
//   steps: scenes clips stitch (default: all), guide (narration script, on request); a part name runs just that part
import { writeFileSync, readFileSync, existsSync, mkdirSync } from 'node:fs'
import { execFileSync, spawn } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { launch, newPage, CURSOR, CAPTION, AUDIO_LOG, say, clickOn, zoomTo, zoomOut, recordLive, encoder, BASE, FPS } from './browser.mjs'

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

const ORDER = ['intro', 'cold', 'title', 'problem', 'stakes', 'landscape', 'transcribe', 'check', 'how', 'versus', 'results', 'real', 'end']
const SCENES = ['intro', 'cold', 'title', 'problem', 'stakes', 'landscape', 'how', 'versus', 'results', 'models', 'clinic', 'end']
// EW_DEMO puts another demo address on the end card (the FRONTIER cut uses its own demo)
const DEMO = process.env.EW_DEMO ? `&demo=${encodeURIComponent(process.env.EW_DEMO)}` : ''

const box = (page, sel) => page.locator(sel).first().boundingBox()
const visible = (page, id) => page.waitForSelector(`#${id}:not([hidden])`, { timeout: 120000 })
const pause = page => page.evaluate(() => document.getElementById('audio').pause())
const wait = (page, ms) => page.waitForTimeout(ms)

async function open(browser, query, ready) {
  const page = await newPage(browser)
  await page.addInitScript(CURSOR)
  await page.addInitScript(CAPTION)
  await page.addInitScript(AUDIO_LOG)
  await page.goto(`${BASE}/?${query}`)
  await page.waitForSelector('.sample')
  if (ready) await ready(page)
  await page.mouse.move(1100, 650)
  page._cursor = { x: 1100, y: 650 }
  await wait(page, 600)
  return page
}

// zoom so that every box in `boxes` fits, with some room around them
async function zoomAround(page, boxes, pad = 40, ms = 1100) {
  const x0 = Math.min(...boxes.map(b => b.x)) - pad
  const y0 = Math.min(...boxes.map(b => b.y)) - pad
  const x1 = Math.max(...boxes.map(b => b.x + b.width)) + pad
  const y1 = Math.max(...boxes.map(b => b.y + b.height)) + pad + 90 // leave the caption room
  await zoomTo(page, { x: x0, y: y0, w: x1 - x0, h: y1 - y0 }, ms)
}

const clips = {
  // pick the pharmacy call, hear the start of it, let Whisper transcribe
  transcribe: {
    query: 'sample=child_dose.wav&model=tiny.en',
    async run(page) {
      await say(page, 'This is the app. Here is that same pharmacy call.')
      await wait(page, 900)
      await clickOn(page, '.sample[data-file="child_dose.wav"]', { ms: 900 })
      await wait(page, 500)
      await clickOn(page, '#preview')
      await wait(page, 2800)
      await clickOn(page, '#preview', { ms: 300 })
      await say(page, '<b>Step 1.</b> Whisper transcribes the recording.')
      await wait(page, 700)
      await clickOn(page, '#go', { ms: 900 })
      await visible(page, 'stage')
      await wait(page, 700)
      await zoomAround(page, [await box(page, '.plain')], 60, 1300)
      await say(page, 'A normal-looking transcript. Nothing marks the line nobody said.')
      await wait(page, 5000)
      await say(page)
      await zoomOut(page)
      await wait(page, 300)
    },
  },

  // check it: the struck passage, the silence behind it, a real word, the drug name, the corrected text
  check: {
    query: 'sample=child_dose.wav&model=tiny.en&run',
    ready: page => visible(page, 'stage'),
    async run(page) {
      await say(page, '<b>Step 2.</b> Earwitness checks every word against the audio.')
      await wait(page, 1200)
      await clickOn(page, '#verify', { ms: 900 })
      await visible(page, 'report')
      await wait(page, 600)
      const v = await box(page, '#verdict')
      await zoomTo(page, { x: v.x - 30, y: v.y - 70, w: 1000, h: 380 }, 1200)
      await say(page, 'One passage has no sound behind it: the hallucinated dose.')
      await wait(page, 3000)
      await zoomOut(page)
      await say(page, 'Play it, and you hear what is really there.')
      await wait(page, 300)
      await clickOn(page, '.finding', { ms: 900 })
      await wait(page, 400)
      await zoomAround(page, [await box(page, '.finding'), await box(page, '#pop')], 40, 1200)
      await say(page, 'Silence. Voice detected: <b>0%</b>. None of the letters match.')
      await wait(page, 4200)
      await pause(page)
      await zoomOut(page)
      // a word the pharmacist really said
      const hours = await page.$$eval('.w', ws => ws.findIndex(w => w.textContent.startsWith('hours')))
      await say(page, 'Compare a word the pharmacist really said.')
      await clickOn(page, `.w[data-i="${hours}"]`, { ms: 900 })
      await wait(page, 400)
      await zoomAround(page, [await box(page, `.w[data-i="${hours}"]`), await box(page, '#pop')], 60, 1100)
      await say(page, '"hours": voice <b>100%</b>, every letter heard.')
      await wait(page, 3200)
      await pause(page)
      await zoomOut(page)
      // the misspelt medicine: speech is there, but "eye-guprofen" isn't a word
      await say(page, 'It also catches the misspelt medicine.')
      await clickOn(page, '.finding.drug', { ms: 900 })
      await wait(page, 400)
      const di = await page.$eval('.finding.drug', b => b.dataset.i)
      await zoomAround(page, [await box(page, '.finding.drug'), await box(page, `.w[data-i="${di}"]`), await box(page, '#pop')], 40, 1100)
      await say(page, '"eye-guprofen" isn\'t a word. <b>Ibuprofen</b> fits the sound better.')
      await wait(page, 4200)
      await pause(page)
      await zoomOut(page)
      await say(page, 'The corrected view.')
      await clickOn(page, '[data-view="clean"]', { ms: 800 })
      await wait(page, 500)
      await zoomAround(page, [await box(page, '#clean')], 40, 1100)
      await say(page, 'Hallucinated dose removed. Medicine name fixed.')
      await wait(page, 3800)
      await say(page)
      await zoomOut(page)
      await wait(page, 300)
    },
  },

  // the dose check: the demo server's Whisper heard "5 milliliters" as "Have milliliters"
  dose: {
    query: 'sample=child_dose.wav&model=tiny.en',
    async run(page) {
      await say(page, 'On the demo server, Whisper misheard the dose itself: <b>"Have milliliters"</b>.')
      await clickOn(page, '.sample[data-file="child_dose.wav"]', { ms: 700 })
      await clickOn(page, '[data-src="paste"]', { ms: 700 })
      await page.fill('#paste', "Riverside Pharmacy, please hold. Thanks for waging, your son's eye-guprofen is ready. How much do I give him? Have milliliters, every six hours. No more than four doses in a day. Thank you very much.")
      await wait(page, 1200)
      await clickOn(page, '#go', { ms: 700 })
      await visible(page, 'report')
      await wait(page, 500)
      const sel = await page.$$eval('.finding', fs => {
        fs.find(f => f.textContent.includes('dose number')).id = 'dtarget'
        return '#dtarget'
      })
      await clickOn(page, sel, { ms: 800 })
      await page.waitForSelector('#pop', { state: 'visible', timeout: 5000 })
      await wait(page, 300)
      await zoomAround(page, [await box(page, sel), await box(page, '#pop')], 40, 1100)
      await say(page, '"Have" is probably <b>5</b>. It\'s a dose, so Earwitness asks you to listen before trusting it.')
      await wait(page, 4200)
      await pause(page)
      await zoomOut(page)
      await say(page)
      await wait(page, 300)
    },
  },

  // real doctor and patient (PriMock57): Whisper writes the patient's answer a second time, into silence
  real: {
    query: 'sample=clinic_history.wav&model=base.en',
    async run(page) {
      await say(page, 'Now a real doctor and patient: a recorded GP consultation (PriMock57), with pauses added.')
      await wait(page, 900)
      await clickOn(page, '.sample[data-file="clinic_history.wav"]', { ms: 800 })
      await clickOn(page, '#preview', { ms: 500 })
      await wait(page, 4200)
      await clickOn(page, '#preview', { ms: 300 })
      await clickOn(page, '#go', { ms: 800 })
      await visible(page, 'stage')
      await wait(page, 400)
      await zoomAround(page, [await box(page, '.plain')], 60, 1000)
      await say(page, 'The patient said once: "I take the pill." Whisper writes it twice.')
      await wait(page, 4200)
      await zoomOut(page, 800)
      await say(page)
      await clickOn(page, '#verify', { ms: 800 })
      await visible(page, 'report')
      await wait(page, 700)
      const sel = await page.$$eval('.finding', fs => {
        fs.find(f => f.textContent.includes('regular basis')).id = 'vtarget'
        return '#vtarget'
      })
      await clickOn(page, sel, { ms: 800 })
      await page.waitForSelector('#pop', { state: 'visible', timeout: 5000 })
      await wait(page, 300)
      await zoomAround(page, [await box(page, sel), await box(page, '#pop')], 40, 1100)
      await say(page, 'The second time, nobody is talking. Voice detected: <b>0%</b>.')
      await wait(page, 4000)
      await pause(page)
      await zoomOut(page)
      await say(page, 'Real conversation is harder: 3 real words get flagged here too. Earwitness tells you where to listen.')
      await wait(page, 4200)
      await say(page)
      await wait(page, 400)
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
        await page.goto(`http://127.0.0.1:8732/video/scenes.html?scene=${name}${DEMO}`, { waitUntil: 'networkidle' })
        await page.evaluate(() => window.ready)
        const dur = await page.evaluate(() => window.sceneDuration)
        const audio = await page.evaluate(() => window.sceneAudio)
        const stretch = await page.evaluate(() => window.sceneStretch)
        const ff = encoder(out + name + '.mp4', ['-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg', '-i', '-'])
        for (let i = 0; i < dur * FPS; i++) {
          await page.evaluate(t => window.render(t), i / FPS)
          const shot = await page.screenshot({ type: 'jpeg', quality: 92 })
          if (!ff.stdin.write(shot)) await new Promise(r => ff.stdin.once('drain', r))
        }
        ff.stdin.end()
        await ff.done
        await page.close()
        info[name] = { secs: dur, audio, stretch }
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
  const MUSIC_GAIN = 0.7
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
  // the score is written to fit, so it needs to know where everything lands
  const timing = parts.map((p, i) => ({ part: p.name, start: +starts[i].toFixed(2), end: +(starts[i] + p.dur).toFixed(2), stretch: info[p.name]?.stretch || 1 }))
  writeFileSync(out + 'timing.json', JSON.stringify(timing, null, 2))
  writeFileSync(out + 'segs.json', JSON.stringify(segs, null, 2))
  execFileSync('python3', [dir + 'music.py'], { stdio: 'inherit' })
  let n = parts.length
  for (const s of segs) args.push('-i', s.file)
  args.push('-i', out + 'music.wav')
  const music = n + segs.length
  if (segs.length) {
    segs.forEach((s, j) => {
      const ms = Math.round(s.at * 1000)
      filter += `[${n + j}:a]atrim=start=${s.from.toFixed(3)}:duration=${s.dur.toFixed(3)},asetpts=PTS-STARTPTS,` +
        `aresample=48000,afade=t=in:d=0.05,afade=t=out:st=${Math.max(0, s.dur - 0.08).toFixed(3)}:d=0.08,adelay=${ms}|${ms}[a${j}];`
    })
    filter += segs.map((_, j) => `[a${j}]`).join('') + `amix=inputs=${segs.length}:normalize=0,apad,atrim=0:${total.toFixed(3)},volume=1.6,aformat=channel_layouts=stereo[app];`
  } else {
    filter += `anullsrc=r=48000:cl=stereo,atrim=0:${total.toFixed(3)}[app];`
  }
  filter += `[${music}:a]volume=${MUSIC_GAIN}[m];[app][m]amix=inputs=2:normalize=0,alimiter=limit=0.89:level=false[a]`
  args.push('-filter_complex', filter, '-map', '[v]', '-map', '[a]',
    '-c:v', 'libx264', '-preset', 'slow', '-crf', '19', '-pix_fmt', 'yuv420p',
    '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
    '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', out + 'earwitness-demo.mp4')
  execFileSync('ffmpeg', args, { stdio: 'inherit' })
  console.log(timing.map(p => `${p.part.padEnd(11)} ${p.start.toFixed(1).padStart(6)} - ${p.end.toFixed(1)}`).join('\n'))
  console.log('total', probe(out + 'earwitness-demo.mp4').toFixed(1), 's')
}

// only on request: the video is captioned and needs no narration
if (steps.includes('guide')) {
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
