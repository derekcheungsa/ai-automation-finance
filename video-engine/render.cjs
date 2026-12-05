// Usage: node render.cjs scenes/<name>.html [-j 4] [--frames 0,120,269] [--fps 30]
// Renders a scene page to out/<name>.mp4, frame-exact. The page must expose window.DURATION (seconds),
// window.renderFrame(t) and window.READY. It may also expose window.frameKey(t): a string describing what is
// on screen; when it matches the previous frame the previous picture is reused instead of captured again.
//   -j N       split the scene into N parts rendered at the same time (default 4), then joined
//   --frames   save only these frames as PNG stills into out/<name>/, for checking
//   --gpu      draw on the graphics card (Windows PC); add --channel chrome to use installed Google Chrome
//   --device   print the graphics device in use and exit
const { chromium } = require('playwright');
const http = require('http'), fs = require('fs'), path = require('path'), { spawn, execFileSync } = require('child_process');

const args = process.argv.slice(2), scene = args.find(a => a.endsWith('.html'));
if (!scene) { console.error('usage: node render.cjs scenes/<name>.html [-j 4] [--frames a,b,c] [--fps 30]'); process.exit(1); }
const opt = (k) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : null; };
const FPS = Number(opt('--fps') || 30), JOBS = Number(opt('-j') || 4);
const GPU = args.includes('--gpu');
const only = opt('--frames') ? opt('--frames').split(',').map(Number) : null;
const part = opt('--part') ? opt('--part').split('-').map(Number) : null;      // internal: frames a..b-1 -> --out file
const name = path.basename(scene, '.html'), outDir = path.join(__dirname, 'out'), framesDir = path.join(outDir, name);
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg', '.woff2': 'font/woff2' };

async function openScene() {
  const server = http.createServer((req, res) => {
    const f = path.join(__dirname, decodeURIComponent(req.url.split('?')[0]));
    fs.readFile(f, (err, data) => { if (err) { res.writeHead(404); res.end(); return; } res.writeHead(200, { 'Content-Type': TYPES[path.extname(f)] || 'application/octet-stream' }); res.end(data); });
  });
  await new Promise(r => server.listen(0, r));
  // --gpu draws on the machine's graphics card (for a PC with one); without it Chromium draws in software.
  const browser = await chromium.launch(GPU
    ? { channel: opt('--channel') || undefined, args: ['--headless=new', '--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist', '--enable-unsafe-webgpu'] }
    : { args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  page.on('pageerror', e => console.error('[page error]', e.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/${scene.replace(/\\/g, '/')}`);
  await page.waitForFunction('window.READY === true', null, { timeout: 60000 });
  const total = Math.round((await page.evaluate('window.DURATION')) * FPS);
  return { page, total, close: async () => { await browser.close(); server.close(); } };
}

(async () => {
  fs.mkdirSync(outDir, { recursive: true });
  const t0 = Date.now(), secs = () => ((Date.now() - t0) / 1000).toFixed(1);
  if (args.includes('--device')) {                              // print which graphics device the browser is drawing with
    const s = await openScene();
    console.log(await s.page.evaluate(() => { const g = document.createElement('canvas').getContext('webgl2'); const e = g.getExtension('WEBGL_debug_renderer_info'); return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'unknown'; }));
    await s.close(); return;
  }
  if (only) {                                                   // stills for checking
    fs.mkdirSync(framesDir, { recursive: true });
    const s = await openScene();
    for (const f of only) { await s.page.evaluate(t => window.renderFrame(t), f / FPS); await s.page.screenshot({ path: path.join(framesDir, `f${String(f).padStart(5, '0')}.png`) }); }
    await s.close(); console.log(`${only.length} still(s) in ${secs()}s -> ${path.relative(process.cwd(), framesDir)}`); return;
  }
  if (part) {                                                   // one worker: capture a range straight into the encoder
    const s = await openScene();
    const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-vcodec', 'mjpeg', '-i', '-',
      '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '17', opt('--out')], { stdio: ['pipe', 'inherit', 'inherit'] });
    let prevKey = null, prev = null, shot = 0;
    for (let f = part[0]; f < part[1]; f++) {
      const key = await s.page.evaluate(t => { window.renderFrame(t); return window.frameKey ? String(window.frameKey(t)) : null; }, f / FPS);
      if (key === null || key !== prevKey || !prev) { prev = await s.page.screenshot({ type: 'jpeg', quality: 95 }); shot++; }
      prevKey = key;
      if (!ff.stdin.write(prev)) await new Promise(r => ff.stdin.once('drain', r));
    }
    ff.stdin.end(); await new Promise(r => ff.on('close', r)); await s.close();
    console.log(`part ${part[0]}-${part[1]}: ${shot} captured of ${part[1] - part[0]}`); return;
  }
  const probe = await openScene(), total = probe.total; await probe.close();   // split into parts and run them together
  const n = Math.max(1, Math.min(JOBS, Math.ceil(total / 30))), step = Math.ceil(total / n), parts = [];
  for (let i = 0; i < n; i++) parts.push([i * step, Math.min(total, (i + 1) * step), path.join(outDir, `${name}.part${i}.mp4`)]);
  const logs = await Promise.all(parts.map(([a, b, out]) => new Promise((res, rej) => {
    let log = ''; const c = spawn(process.execPath, [__filename, scene, '--fps', String(FPS), '--part', `${a}-${b}`, '--out', out, ...(GPU ? ['--gpu'] : []), ...(opt('--channel') ? ['--channel', opt('--channel')] : [])]);
    c.stdout.on('data', d => { log += d; }); c.stderr.on('data', d => { const s = String(d); if (!/GL Driver|GPU stall/i.test(s)) log += s; });
    c.on('close', code => code ? rej(new Error(log)) : res(log.trim()));
  })));
  const list = path.join(outDir, `${name}.parts.txt`), mp4 = path.join(outDir, `${name}.mp4`);
  fs.writeFileSync(list, parts.map(p => `file '${path.basename(p[2])}'`).join('\n'));
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'concat', '-i', list, '-c', 'copy', mp4]);
  parts.forEach(p => fs.rmSync(p[2])); fs.rmSync(list);
  console.log(logs.join('\n')); console.log(`${total} frames in ${secs()}s -> ${path.relative(process.cwd(), mp4)}`);
})().catch(e => { console.error(e.message || e); process.exit(1); });
