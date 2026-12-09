// Still frames of a scene, for checking layout without rendering the whole thing.
// Usage: node video/preview.mjs scene out.png t1 t2 ...
import { spawn } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { launch, newPage } from './browser.mjs'

const [scene, outFile, ...times] = process.argv.slice(2)
const root = fileURLToPath(new URL('..', import.meta.url))
const server = spawn('python3', ['-m', 'http.server', '8733', '--bind', '127.0.0.1', '--directory', root], { stdio: 'ignore' })
await new Promise(r => setTimeout(r, 1000))
const browser = await launch()
try {
  const page = await newPage(browser)
  await page.goto(`http://127.0.0.1:8733/video/scenes.html?scene=${scene}`, { waitUntil: 'networkidle' })
  await page.evaluate(() => window.ready)
  const shots = []
  for (const t of times) {
    await page.evaluate(t => window.render(t), +t)
    shots.push(await page.screenshot({ type: 'png', scale: 'css' }))
  }
  // stack the frames in a 2-column grid with ffmpeg
  const args = ['-y', '-loglevel', 'error']
  for (let i = 0; i < shots.length; i++) args.push('-f', 'png_pipe', '-i', `pipe:${i + 3}`)
  const cols = Math.min(2, shots.length)
  const layout = shots.map((_, i) => `${(i % cols) * 1600}_${Math.floor(i / cols) * 900}`).join('|')
  const inputs = shots.map((_, i) => `[${i}:v]`).join('')
  args.push('-filter_complex', shots.length > 1 ? `${inputs}xstack=inputs=${shots.length}:layout=${layout}:fill=white,scale=1600:-1` : '[0:v]scale=1000:-1', '-frames:v', '1', outFile)
  const ff = spawn('ffmpeg', args, { stdio: ['ignore', 'inherit', 'inherit', ...shots.map(() => 'pipe')] })
  shots.forEach((s, i) => { ff.stdio[i + 3].end(s) })
  await new Promise((res, rej) => ff.on('close', c => (c ? rej(new Error('ffmpeg ' + c)) : res())))
} finally {
  await browser.close()
  server.kill()
}
