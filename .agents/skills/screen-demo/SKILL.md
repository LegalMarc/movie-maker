---
name: screen-demo
description: Make a narrated product demo video by driving a real web app in Chrome, with the narration in the owner's cloned voice, a visible pointer, zooms and captions. Use when asked for a demo, walkthrough, tour or screencast of a website or web app.
---

# screen-demo: script, take, assemble

One demo is one folder: `demo.yaml` (script, voice, zooms), `take.mjs` (what the pointer does) and the still pages. Start by
copying `example/` from beside this file. Keep a product's demo folder with that product or under `data/outputs/`; this
repository holds the tools, not finished demos. Rendered output never goes to git.

1. **Look first.** Open the live site, read every screen the script will mention, and run the flow once. Check that what the
   app says matches the file it produces. The script may claim only what the take shows. Give the sample input one planted
   problem with one clear result: two let the summary and the output file disagree on screen.
2. **Script.** Short spoken lines in `demo.yaml`, one idea each, about 2.4 words per second. Leave out numbers that change per run.
   Check the total against the length asked for before filming; real speech ran nearer 3 words per second.
3. **Voice.** `.venv/bin/python scripts/screen_demo/narrate.py demo.yaml VOICE_DIR`. One cached wav per line, and `timing.json`.
   The reference needs 10 to 12 s of clean speech by one person with its exact words in `ref_text`. In an interview, use the
   transcript to be sure who is speaking. On a 16 GB Mac set `NARRATE_HALF=1` (half precision); allow 1 to 2 minutes a line on an M1.
4. **Browser.** Start a separate Chrome with its own `--user-data-dir` and `--remote-debugging-port=9333`. The owner signs in; never
   type or read a password. The profile holds a live session, so keep it outside the repository and delete it afterwards.
5. **Take.** `node take.mjs timing.json FILE OUT_DIR`. It follows the narration clock. `clock` in `browser.mjs` keeps time, and its
   `cutUntil` stops it while the site works, so the wait is cut out. Rehearse with `--dry` and `--tour` before a take that costs money.
6. **Stills.** `redline_page.py` renders a real .docx redline as a page. End cards are plain HTML.
   `node scripts/screen_demo/still.mjs PAGE.html OUT.png [SELECTOR]` screenshots either at 1600x900, scale 1.2.
7. **Assemble.** `assemble.py demo.yaml VOICE_DIR TAKE_DIR STILLS_DIR OUT.mp4`. Use `--from` and `--to` for a quick look at one part.
   Preview an earlier take before paying for the next one. On text pages keep zooms near 1.24 and centred, or edges are clipped.
8. **Check.** Transcribe the finished video and compare it with the script, then look at a frame of every scene.

Blur anything that would help someone get in (default-password badges, keys, tokens), even when told to show everything, and say so.
Needs `opencv-python-headless` in the environment and `playwright-core` in the folder named by `PLAYWRIGHT_DIR`.
Wait until `http://127.0.0.1:9333/json/version` answers before attaching. Use FFmpeg 8: with 9.1 the repository's selftest render fails.
