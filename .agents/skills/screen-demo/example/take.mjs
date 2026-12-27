// One continuous take, paced by the narration: PLAYWRIGHT_DIR=... node take.mjs TIMING_JSON OUT_DIR URL_PART [--dry]
// --dry stops before the step that costs money or changes data. Copied to projects/<name>/, the import below becomes
// ../../scripts/screen_demo/browser.mjs.
import fs from 'fs';
import {attach, record, clock, pointer, glide, press} from '../../../../scripts/screen_demo/browser.mjs';
const [timing, out, match] = process.argv.slice(2);
const {browser, page, cdp} = await attach({match, port: +(process.env.CDP_PORT || 9333)});
await pointer(page);
await glide(page, 800, 830, 50);
const c = clock(page, JSON.parse(fs.readFileSync(timing)), await record(cdp, out + '/frames'));
let failed = null;
try {
  await c.begin('intro'); await glide(page, 800, 300, 900);
  await c.begin('run');
  if (process.argv.includes('--dry')) throw new Error('dry run: stopped before Start');
  await press(page, page.getByRole('button', {name: 'Start'}), 700);
  await c.cutUntil('work', () => /Done/.test(document.body.innerText), 60000);
  await c.begin('result'); await glide(page, 800, 500, 700); await c.end('result');
} catch (e) { failed = e; await page.screenshot({path: out + '/stopped.png'}); }
console.log(JSON.stringify(await c.save(out)));
await page.evaluate(() => document.getElementById('__ptr')?.remove());
await browser.close();
if (failed) { console.error(failed.message); process.exitCode = 1; }
