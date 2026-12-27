// Shared helpers for recording a scripted demo in a Chrome started with --remote-debugging-port.
// Playwright-core is resolved from PLAYWRIGHT_DIR (a folder holding node_modules).
import fs from 'fs';
import {createRequire} from 'module';
const require = createRequire((process.env.PLAYWRIGHT_DIR || process.cwd()) + '/x.js');
const {chromium} = require('playwright-core');

export async function attach({port = 9333, match, width = 1600, height = 900, scale = 1.2}) {
  const browser = await chromium.connectOverCDP(`http://127.0.0.1:${port}`);
  const page = browser.contexts()[0].pages().find(p => p.url().includes(match));
  if (!page) throw new Error(`no open tab matches ${match}`);
  const cdp = await browser.contexts()[0].newCDPSession(page);
  await cdp.send('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor: scale, mobile: false});
  await page.waitForTimeout(800);
  return {browser, page, cdp};
}

// Chrome sends a frame only when the page changes, so every frame is stored with its timestamp
// and assemble.py holds it until the next one. Marks tie page actions to the narration clock.
export async function record(cdp, dir) {
  fs.rmSync(dir, {recursive: true, force: true});
  fs.mkdirSync(dir, {recursive: true});
  const frames = [], marks = [];
  let n = 0;
  cdp.on('Page.screencastFrame', f => {
    const name = String(n++).padStart(6, '0') + '.jpg';
    fs.writeFileSync(`${dir}/${name}`, Buffer.from(f.data, 'base64'));
    frames.push([f.metadata.timestamp, name]);
    cdp.send('Page.screencastFrameAck', {sessionId: f.sessionId}).catch(() => {});
  });
  await cdp.send('Page.startScreencast', {format: 'jpeg', quality: 92, maxWidth: 1920, maxHeight: 1080, everyNthFrame: 1});
  return {
    mark: name => marks.push([Date.now() / 1000, name]),
    stop: async () => {
      await cdp.send('Page.stopScreencast');
      marks.push([Date.now() / 1000, 'stop']);
      fs.writeFileSync(`${dir}/frames.json`, JSON.stringify({frames, marks}));
      return frames.length;
    },
  };
}

// A visible pointer: the screencast does not include the system cursor.
export async function pointer(page) {
  await page.evaluate(() => {
    document.getElementById('__ptr')?.remove();
    const d = document.createElement('div');
    d.id = '__ptr';
    d.popover = 'manual';
    d.style.cssText = 'position:fixed;inset:auto;left:0;top:0;margin:0;padding:0;border:0;background:none;overflow:visible;pointer-events:none;width:28px;height:36px;z-index:2147483647';
    d.innerHTML = '<svg width="28" height="36" viewBox="0 0 28 36"><path d="M3 2v26l7-6 4.6 11 5-2.1L15 20h9z" fill="#1b1b1b" stroke="#fff" stroke-width="2.2" stroke-linejoin="round"/></svg>';
    document.body.append(d);
    d.showPopover();
    window.__ptr = (x, y) => { d.style.transform = `translate(${x - 3}px,${y - 2}px)`; };
    window.__ptrTop = () => { d.hidePopover(); d.showPopover(); };   // back above a dialog opened later
  });
}

let at = [800, 860];
export async function glide(page, x, y, ms = 700) {
  const [x0, y0] = at, steps = Math.max(1, Math.round(ms / 33)), t0 = Date.now();
  for (let i = 1; i <= steps; i++) {
    const k = i / steps, e = k * k * (3 - 2 * k), px = x0 + (x - x0) * e, py = y0 + (y - y0) * e;
    await page.evaluate(([a, b]) => window.__ptr(a, b), [px, py]);
    await page.mouse.move(px, py);
    const wait = t0 + i * 33 - Date.now();
    if (wait > 0) await page.waitForTimeout(wait);
  }
  at = [x, y];
}
export async function glideTo(page, locator, ms) {
  const b = await locator.boundingBox();
  if (!b) throw new Error('target is not visible');
  await glide(page, b.x + b.width / 2, b.y + b.height / 2, ms);
}
export async function press(page, locator, ms) {
  await glideTo(page, locator, ms);
  await page.waitForTimeout(150);
  await page.mouse.down();
  await page.waitForTimeout(70);
  await page.mouse.up();
}
export async function scroll(page, y, ms = 900) {
  await page.evaluate(([to, dur]) => new Promise(r => {
    const from = scrollY, t0 = performance.now();
    (function f(t) { const k = Math.min(1, (t - t0) / dur), e = k * k * (3 - 2 * k); scrollTo(0, from + (to - from) * e); k < 1 ? requestAnimationFrame(f) : r(); })(t0);
  }), [y, ms]);
}

// The narration clock. `begin` waits for a scene's start, `line` gives the start of one spoken line, and `cutUntil`
// stops the clock while the site works, so assemble.py can remove the wait. `save` writes take.json.
export function clock(page, timing, rec) {
  const scene = Object.fromEntries(timing.scenes.map(s => [s.id, s]));
  const cuts = [], log = [];
  let t0 = Date.now();
  rec.mark('t0');
  const now = () => (Date.now() - t0) / 1000;
  const at = async sec => { const w = sec - now(); if (w > 0) await page.waitForTimeout(w * 1000); };
  return {
    scene, at,
    line: (id, i) => scene[id].lines[i].start,
    begin: async id => { await at(scene[id].start); log.push([id, +now().toFixed(2)]); rec.mark(id); },
    end: id => at(scene[id].start + scene[id].sec),
    cutUntil: async (what, fn, timeout) => {
      const a = Date.now();
      await page.waitForFunction(fn, null, {timeout, polling: 250});
      const b = Date.now();
      if (b - a > 400) { cuts.push([a / 1000 + 0.1, b / 1000]); t0 += b - a - 100; log.push([`cut ${what}`, (b - a) / 1000]); }
    },
    save: async out => {
      const frames = await rec.stop();
      fs.writeFileSync(`${out}/take.json`, JSON.stringify({cuts, log}, null, 1));
      return {frames, log};
    },
  };
}
