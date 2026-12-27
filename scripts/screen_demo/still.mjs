// Screenshot a local HTML page as a 1920x1080 still: node still.mjs page.html out.png [selector to centre on]
import path from 'path';
import {createRequire} from 'module';
const require = createRequire((process.env.PLAYWRIGHT_DIR || process.cwd()) + '/x.js');
const {chromium} = require('playwright-core');
const [src, out, sel] = process.argv.slice(2);
const b = await chromium.launch({channel: 'chrome', headless: true});
const p = await b.newPage({viewport: {width: 1600, height: 900}, deviceScaleFactor: 1.2});
await p.goto('file://' + path.resolve(src));
if (sel) await p.evaluate(s => document.querySelector(s).scrollIntoView({block: 'center'}), sel);
await p.screenshot({path: out});
await b.close();
