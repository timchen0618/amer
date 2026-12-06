"""Render reports/highlights_2026-11-23.md as a standalone HTML page (client-side markdown, marked 12.0.2).
Gap / effect columns are tinted by sign. Stdlib only.

    python training/inf_retriever/tools/highlights/build_html.py  -> reports/highlights/index.html
"""
import json
import os

MD = "reports/highlights_2026-11-23.md"
OUT = "reports/highlights/index.html"

PAGE = r"""<title>Multi-Query Gap Analysis</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&family=IBM+Plex+Sans+Condensed:wght@500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
:root {
  --bg: #f6f7f9; --panel: #ffffff; --ink: #1b2330; --muted: #5d6878; --rule: #dde2ea; --rule-strong: #c3cad6;
  --accent: #2a52be; --accent-soft: #e7edfb; --head: #eef1f6;
  --pos: #1d7a46; --pos-bg: #e3f4ea; --neg: #b3361f; --neg-bg: #fbe7e2;
  --f-body: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --f-cond: "IBM Plex Sans Condensed", "Arial Narrow", system-ui, sans-serif;
  --f-mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #12161d; --panel: #181d26; --ink: #e3e8f0; --muted: #96a1b2; --rule: #2a313d; --rule-strong: #3a4352;
  --accent: #8aa8ff; --accent-soft: #1f2a45; --head: #1e2430;
  --pos: #6fd19a; --pos-bg: #173326; --neg: #ff8f78; --neg-bg: #3a1d17; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #12161d; --panel: #181d26; --ink: #e3e8f0; --muted: #96a1b2; --rule: #2a313d; --rule-strong: #3a4352;
  --accent: #8aa8ff; --accent-soft: #1f2a45; --head: #1e2430;
  --pos: #6fd19a; --pos-bg: #173326; --neg: #ff8f78; --neg-bg: #3a1d17; color-scheme: dark }
body { background: var(--bg); color: var(--ink); font: 15px/1.6 var(--f-body); }
body::before { content: ""; position: fixed; inset: 0 0 auto; height: env(safe-area-inset-top, 0px); z-index: 10; background: var(--bg); }
.wrap { padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  padding-block: 28px 64px; max-width: 1500px; margin: 0 auto; }
.doc { display: grid; gap: 0; }
.doc > * { min-width: 0; }
.doc p, .doc li { max-width: 78ch; }
.doc h1 { font: 600 2rem/1.2 var(--f-cond); margin: 0 0 10px; text-wrap: balance; }
.doc h2 { font: 600 1.45rem/1.25 var(--f-cond); margin: 40px 0 8px; padding-top: 16px; border-top: 1px solid var(--rule-strong); text-wrap: balance; }
.doc h3 { font: 600 .82rem/1.3 var(--f-cond); text-transform: uppercase; letter-spacing: .07em; color: var(--muted); margin: 22px 0 8px; }
.doc code { font: .86em var(--f-mono); background: var(--head); padding: 1px 4px; border-radius: 3px; }
.doc a { color: var(--accent); }
.doc strong { font-weight: 600; }
.doc ol, .doc ul { padding-left: 22px; }
.doc li { margin: 6px 0; }
.scroller { overflow-x: auto; background: var(--panel); border: 1px solid var(--rule); border-radius: 8px; margin: 6px 0 12px; }
.doc table { border-collapse: separate; border-spacing: 0; width: max-content; min-width: 100%; font-size: .8rem; font-variant-numeric: tabular-nums; }
.doc th { background: var(--head); font: 600 .72rem/1.25 var(--f-cond); text-transform: uppercase; letter-spacing: .04em; color: var(--muted);
  text-align: left; padding: 8px 9px; border-bottom: 1px solid var(--rule-strong); max-width: 11rem; white-space: normal; vertical-align: bottom; }
.doc td { padding: 4px 9px; border-bottom: 1px solid var(--rule); white-space: nowrap; }
.doc td.num { text-align: right; font-family: var(--f-mono); font-size: .78rem; }
.doc td:first-child { position: sticky; left: 0; background: var(--panel); border-right: 1px solid var(--rule); }
.doc th:first-child { position: sticky; left: 0; z-index: 1; }
.doc tr.group td { background: var(--bg); font: italic 500 .8rem var(--f-body); color: var(--muted); }
.doc tr.repro td:first-child { box-shadow: inset 3px 0 0 var(--accent); }
.doc td.pos { color: var(--pos); background: var(--pos-bg); }
.doc td.neg { color: var(--neg); background: var(--neg-bg); }
.key { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: .82rem; color: var(--muted); margin: 8px 0 4px; }
.key span { display: inline-flex; gap: 6px; align-items: center; }
.sw { width: 14px; height: 10px; border-radius: 2px; display: inline-block; }
pre.fallback { white-space: pre-wrap; font: .8rem var(--f-mono); }
</style>
<div class="wrap">
  <div class="key" aria-label="Legend">
    <span><i class="sw" style="background:var(--pos-bg);border:1px solid var(--pos)"></i>positive gap / effect (multi better)</span>
    <span><i class="sw" style="background:var(--neg-bg);border:1px solid var(--neg)"></i>negative</span>
    <span><i class="sw" style="background:var(--accent)"></i>AMER reproduction rows</span>
  </div>
  <article class="doc" id="doc"></article>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/marked/12.0.2/marked.min.js"></script>
<script>
const MD = __MD__;
const doc = document.getElementById("doc");
try {
  doc.innerHTML = marked.parse(MD);
} catch (e) {
  const pre = document.createElement("pre"); pre.className = "fallback"; pre.textContent = MD; doc.appendChild(pre);
}
const SIGNED = /(effect|gap|multi − single)/i;
for (const t of doc.querySelectorAll("table")) {
  const box = document.createElement("div"); box.className = "scroller"; t.parentNode.insertBefore(box, t); box.appendChild(t);
  const heads = [...t.querySelectorAll("thead th")].map(th => th.textContent);
  for (const tr of t.querySelectorAll("tbody tr")) {
    const cells = [...tr.children];
    const first = cells[0].textContent.trim();
    if (/^AMER repro/.test(first)) tr.classList.add("repro");
    if (cells.slice(1).every(td => !td.textContent.trim()) && first) { tr.classList.add("group"); continue; }
    cells.forEach((td, i) => {
      const v = td.textContent.trim();
      if (i > 0 && /^[−+\-]?\d/.test(v)) td.classList.add("num");
      if (i > 0 && SIGNED.test(heads[i] || "")) {
        const m = v.match(/^([+−\-])(\d+(?:\.\d+)?)/);
        if (m && parseFloat(m[2]) > 0) td.classList.add(m[1] === "+" ? "pos" : "neg");
      }
    });
  }
}
</script>
"""


def main():
    md = open(MD).read()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(PAGE.replace("__MD__", json.dumps(md).replace("</", "<\\/")))
    print("wrote", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
