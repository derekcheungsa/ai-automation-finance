// Usage: node render.cjs scenes/<name>.html [--frames 0,120,269] [--range 0-300] [--fps 30]
// Serves this folder locally, steps the scene's clock one frame at a time, and writes out/<name>.mp4.
// A scene page must set window.DURATION (seconds), window.renderFrame(t) and window.READY = true.
const { chromium } = require('playwright');
const http = require('node:http'), fs = require('node:fs'), path = require('node:path');
const { execFileSync } = require('node:child_process');
const args = process.argv.slice(2), scene = args[0];
if (!scene) { console.error('usage: node render.cjs scenes/<name>.html [--frames a,b,c] [--fps 30]'); process.exit(1); }
const opt = k => { const i = args.indexOf(k); return i > -1 ? args[i + 1] : null; };
const FPS = Number(opt('--fps') || 30), only = opt('--frames') ? opt('--frames').split(',').map(Number) : null;
const range = opt('--range') ? opt('--range').split('-').map(Number) : null;   // --range a-b renders frames a..b-1 and keeps the rest
const name = path.basename(scene, '.html'), framesDir = path.join(__dirname, 'out', name);
if (!range) fs.rmSync(framesDir, { recursive: true, force: true });
fs.mkdirSync(framesDir, { recursive: true });
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml' };
const server = http.createServer((req, res) => {
  const file = path.join(__dirname, path.normalize(decodeURIComponent(req.url.split('?')[0])));
  if (!file.startsWith(__dirname) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream' }); fs.createReadStream(file).pipe(res);
});
server.listen(0, '127.0.0.1', async () => {
  const port = server.address().port;
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  page.on('pageerror', e => console.log('[pageerror]', e.message));
  page.on('console', m => { if (m.type() === 'error') console.log('[page]', m.text()); });
  await page.goto(`http://127.0.0.1:${port}/${scene}`);
  await page.waitForFunction('window.READY === true', null, { timeout: 60000 });
  const total = Math.round((await page.evaluate('window.DURATION')) * FPS), t0 = Date.now();
  for (let f = 0; f < total; f++) {
    if (only && !only.includes(f)) continue;
    if (range && (f < range[0] || f >= range[1])) continue;
    await page.evaluate(t => window.renderFrame(t), f / FPS);
    await page.screenshot({ path: path.join(framesDir, `f${String(f).padStart(5, '0')}.png`) });
  }
  await browser.close(); server.close();
  console.log(`${only ? only.length : total} frame(s) in ${((Date.now() - t0) / 1000).toFixed(1)}s -> ${path.relative(process.cwd(), framesDir)}`);
  if (!only && !range) {
    const mp4 = path.join(__dirname, 'out', `${name}.mp4`);
    execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', String(FPS), '-i', path.join(framesDir, 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '17', mp4]);
    console.log('video ->', path.relative(process.cwd(), mp4));
  }
});
