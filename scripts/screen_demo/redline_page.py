"""Render the tracked changes and footnotes of a .docx redline as an HTML page for a still.

    python scripts/screen_demo/redline_page.py redline.docx out.html ["word to centre on"]

Reads only the file's own text, w:ins, w:del and footnotes. Nothing is added or reworded.
"""
import html
import sys
import zipfile
import xml.etree.ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def runs(el, state=""):
    for c in el:
        s = {"ins": "ins", "del": "del"}.get(c.tag[len(W):], state) if c.tag.startswith(W) else state
        if c.tag in (W + "t", W + "delText"):
            t = html.escape(c.text or "")
            yield f"<{s}>{t}</{s}>" if s else t
        elif c.tag == W + "footnoteReference":
            yield f'<sup data-fn="{c.get(W + "id")}"></sup>'
        else:
            yield from runs(c, s)


def main(src, dst):
    z = zipfile.ZipFile(src)
    out = []
    for p in ET.fromstring(z.read("word/document.xml")).iter(W + "p"):
        st = p.find(f"{W}pPr/{W}pStyle")
        kind = st.get(W + "val") if st is not None else ""
        tag = "h1" if kind == "Title" else "h2" if kind.startswith("Heading") else "p"
        body = "".join(runs(p))
        if body:
            out.append(f"<{tag}{' class=hit' if '<ins>' in body or '<del>' in body else ''}>{body}</{tag}>")
    notes = []
    if "word/footnotes.xml" in z.namelist():
        for f in ET.fromstring(z.read("word/footnotes.xml")).iter(W + "footnote"):
            text = "".join(runs(f)).strip()
            if text:
                notes.append((f.get(W + "id"), text))
    doc = "\n".join(out)
    for n, (i, _) in enumerate(notes, 1):
        doc = doc.replace(f'data-fn="{i}">', f">{n}")
    foot = "".join(f"<p><sup>{n}</sup> {t}</p>" for n, (_, t) in enumerate(notes, 1))
    open(dst, "w", encoding="utf-8").write(f"""<!DOCTYPE html><meta charset=utf-8><style>
body{{margin:0;background:#e9e6de;font:23px/1.55 Georgia,serif;color:#222}}
main{{width:1080px;margin:0 auto;background:#fff;padding:70px 110px;box-shadow:0 4px 40px #0003}}
h1{{text-align:center;font-size:34px}} h2{{font-size:25px;margin:1.3em 0 .3em}} p{{margin:.4em 0}}
ins{{color:#b3261e;text-decoration:underline;text-underline-offset:4px}} del{{color:#b3261e}}
.hit{{background:#fff6d6;box-shadow:-14px 0 0 #fff6d6,14px 0 0 #fff6d6,-20px 0 0 #b3261e}} sup{{font-size:.65em;color:#b3261e}}
footer{{position:sticky;bottom:0;background:#fff;border-top:1px solid #999;margin-top:26px;padding:12px 0 26px;font-size:21px}}
</style><main>{doc}<footer>{foot}</footer></main>""")


if __name__ == "__main__":
    main(*sys.argv[1:3])
