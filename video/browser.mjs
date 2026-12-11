import { chromium } from 'playwright-core'
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'

export const W = 1600, H = 900, SCALE = 1.2, FPS = 30
export const BASE = process.env.EARWITNESS_URL || 'http://127.0.0.1:8731'

const CHROMES = [
  process.env.CHROME,
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Applications/Google Chrome Beta.app/Contents/MacOS/Google Chrome Beta',
].filter(Boolean)

export async function launch() {
  const executablePath = CHROMES.find(p => existsSync(p))
  return chromium.launch({ executablePath, args: ['--autoplay-policy=no-user-gesture-required', '--mute-audio'] })
}

export async function newPage(browser) {
  const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: SCALE })
  page.on('pageerror', e => console.log('[pageerror]', e.message))
  return page
}

// Headless Chrome draws no pointer, so the recording gets its own.
export const CURSOR = `
addEventListener('DOMContentLoaded', () => {
  const c = document.createElement('div')
  c.id = 'fake-cursor'
  c.innerHTML = '<svg width="26" height="30" viewBox="0 0 26 30"><path d="M2 2 L2 24 L8 18.5 L12.5 28 L16.5 26.2 L12 17 L20 17 Z" fill="#fff" stroke="#111" stroke-width="1.6" stroke-linejoin="round"/></svg><i></i>'
  c.style.cssText = 'position:fixed;left:0;top:0;z-index:99999;pointer-events:none;transform:translate(-100px,-100px)'
  const ring = c.querySelector('i')
  ring.style.cssText = 'position:absolute;left:-16px;top:-16px;width:34px;height:34px;border-radius:50%;border:3px solid #2b5c8e;opacity:0;transform:scale(.4);transition:transform .35s ease-out,opacity .35s ease-out'
  document.body.appendChild(c)
  addEventListener('mousemove', e => { c.style.transform = 'translate(' + e.clientX + 'px,' + e.clientY + 'px)' }, true)
  addEventListener('mousedown', () => {
    ring.style.transition = 'none'; ring.style.opacity = 1; ring.style.transform = 'scale(.4)'
    requestAnimationFrame(() => requestAnimationFrame(() => {
      ring.style.transition = 'transform .35s ease-out,opacity .35s ease-out'
      ring.style.opacity = 0; ring.style.transform = 'scale(1.3)'
    }))
  }, true)
})`

// On-screen captions in place of narration. The bar hangs off <html>, outside the
// body, so the zoom (a transform on the body) doesn't move or scale it.
export const CAPTION = `
addEventListener('DOMContentLoaded', () => {
  const c = document.createElement('div')
  c.id = 'video-caption'
  c.style.cssText = 'position:fixed;left:50%;bottom:44px;z-index:99998;max-width:1180px;padding:16px 28px;border-radius:12px;' +
    'background:rgba(27,26,24,.93);color:#fff;font:500 27px/1.35 "Public Sans",Arial,sans-serif;text-align:center;' +
    'box-shadow:0 10px 30px rgba(0,0,0,.18);opacity:0;transform:translate(-50%,16px);transition:opacity .35s,transform .35s;pointer-events:none'
  document.documentElement.appendChild(c)
  window.__say = text => {
    if (!text) { c.style.opacity = 0; c.style.transform = 'translate(-50%,16px)'; return }
    c.style.opacity = 0
    c.style.transform = 'translate(-50%,10px)'
    setTimeout(() => { c.innerHTML = text; c.style.opacity = 1; c.style.transform = 'translate(-50%,0)' }, c.innerHTML ? 180 : 0)
  }
})`

export const say = (page, text = '') => page.evaluate(t => window.__say(t), text)

// Headless playback is muted, so note what the page plays and when; the
// stitch step lays the same stretch of the sample file under the video.
export const AUDIO_LOG = `
window.__audio = []
addEventListener('play', e => window.__audio.push({ ev: 'play', t: Date.now() / 1000, pos: e.target.currentTime, src: e.target.currentSrc }), true)
addEventListener('pause', e => window.__audio.push({ ev: 'pause', t: Date.now() / 1000, pos: e.target.currentTime }), true)
`

// glide the pointer to an element, the way a person would
export async function pointAt(page, selector, { dx = 0, dy = 0, ms = 700 } = {}) {
  let box = await page.locator(selector).first().boundingBox()
  if (box && (box.y < 0 || box.y + box.height > H)) {
    // off screen: glide the page there first
    await page.locator(selector).first().evaluate(n => n.scrollIntoView({ behavior: 'smooth', block: 'center' }))
    await page.waitForTimeout(900)
    box = await page.locator(selector).first().boundingBox()
  }
  const to = { x: box.x + box.width / 2 + dx, y: box.y + box.height / 2 + dy }
  const from = page._cursor || { x: W * 0.55, y: H * 0.7 }
  const steps = Math.max(10, Math.round(ms / 16))
  for (let i = 1; i <= steps; i++) {
    const t = i / steps, e = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2
    await page.mouse.move(from.x + (to.x - from.x) * e, from.y + (to.y - from.y) * e)
    await page.waitForTimeout(16)
  }
  page._cursor = to
}

// glide there and click for real
export async function clickOn(page, selector, opts = {}) {
  await pointAt(page, selector, opts)
  await page.mouse.down()
  await page.waitForTimeout(90)
  await page.mouse.up()
}

// Smooth zoom on part of the page, done with a CSS transform on the body.
export async function zoomTo(page, { x, y, w, h }, ms = 1200) {
  await page.evaluate(([x, y, w, h, ms, W, H]) => {
    const s = Math.min(W / w, H / h)
    const b = document.body
    // x and y are on screen; the transform works in page coordinates, so allow for scrolling
    const sx = window.scrollX, sy = window.scrollY
    b.style.transformOrigin = '0 0'
    b.style.transition = `transform ${ms}ms cubic-bezier(.65,0,.35,1)`
    b.style.transform = `translate(${W / 2 + sx - (x + sx + w / 2) * s}px, ${H / 2 + sy - (y + sy + h / 2) * s}px) scale(${s})`
  }, [x, y, w, h, ms, W, H])
  await page.waitForTimeout(ms)
}

export async function zoomOut(page, ms = 1000) {
  await page.evaluate(ms => {
    document.body.style.transition = `transform ${ms}ms cubic-bezier(.65,0,.35,1)`
    document.body.style.transform = 'none'
  }, ms)
  await page.waitForTimeout(ms)
}

export function encoder(out, inputArgs) {
  const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', ...inputArgs,
    // screenshots are full-range JPEG; video players expect TV range BT.709
    '-vf', `scale=${W * SCALE}:${H * SCALE}:flags=lanczos:out_range=tv:out_color_matrix=bt709,fps=${FPS},format=yuv420p`,
    '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
    '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-movflags', '+faststart', out], { stdio: ['pipe', 'inherit', 'inherit'] })
  const done = new Promise((res, rej) => ff.on('close', c => (c ? rej(new Error('ffmpeg ' + c)) : res())))
  return { stdin: ff.stdin, done }
}

// Record the page in real time with the DevTools screencast. Frames only arrive when
// something changes, so each one is held until the next arrives. Returns the clip
// length and what audio played, in seconds from the start of the clip.
export async function recordLive(page, out, script) {
  const cdp = await page.context().newCDPSession(page)
  const frames = []
  cdp.on('Page.screencastFrame', f => {
    frames.push({ t: f.metadata.timestamp, data: Buffer.from(f.data, 'base64') })
    cdp.send('Page.screencastFrameAck', { sessionId: f.sessionId }).catch(() => {})
  })
  await page.evaluate(() => (window.__audio.length = 0))
  await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 92, maxWidth: W * SCALE, maxHeight: H * SCALE })
  const start = Date.now() / 1000
  await script()
  const end = Date.now() / 1000
  await cdp.send('Page.stopScreencast')
  const events = await page.evaluate(() => window.__audio)

  const ff = encoder(out, ['-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg', '-i', '-'])
  const t0 = Math.max(start, frames[0]?.t ?? start)
  const total = Math.round((end - t0) * FPS)
  let k = 0
  for (let i = 0; i < total; i++) {
    const t = t0 + i / FPS
    while (k + 1 < frames.length && frames[k + 1].t <= t) k++
    if (!ff.stdin.write(frames[k].data)) await new Promise(r => ff.stdin.once('drain', r))
  }
  ff.stdin.end()
  await ff.done

  // pair each play with the pause after it
  const audio = []
  for (let i = 0; i < events.length; i++) {
    const e = events[i]
    if (e.ev !== 'play') continue
    const stop = events.slice(i + 1).find(x => x.ev === 'pause')
    const until = stop ? stop.t : end
    audio.push({ at: e.t - t0, src: e.src, from: e.pos, dur: Math.max(0, until - e.t) })
  }
  return { secs: total / FPS, audio }
}
