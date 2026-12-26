"""Read-through page of a whole-episode translation: every line in time order with speaker (cast name), emotion heard,
the original (source language) and the translation, its length vs the slot (syllables in range or not); cast list and run numbers
(time, requests, tokens) on top. Filters: one speaker, only lines outside the range.
Usage: dub_episode_page.py <set dir> <tag> [lang] [edits_<lang>.json]
(reads manifest.json, roles.json, translate_<tag>_log.json; with the editor's edits the page shows the lines as the
person left them: their words, who says them, the lines added) -> <set>/translation_<tag>_<lang>.html"""
import html
import json
import sys
from pathlib import Path

import dub_edits

D, TAG = Path(sys.argv[1]), sys.argv[2]
LANG = sys.argv[3] if len(sys.argv) > 3 else "ru"
m = json.loads((D / "manifest.json").read_text())
roles = json.loads((D / "roles.json").read_text()) if (D / "roles.json").exists() else {}
log = json.loads((D / f"translate_{TAG}_log.json").read_text())
res = {r["id"]: r for r in log["results"] if r["lang"] == LANG}
EDITS = dub_edits.load(sys.argv[4] if len(sys.argv) > 4 else "")
roles = dub_edits.roles(roles, EDITS)
m["lines"], _said = dub_edits.apply(m["lines"], {i: r.get("text") for i, r in res.items()}, EDITS)
for _i, _text in _said.items():                               # words changed in the editor: no longer the measured ones
    if _text != (res.get(_i) or {}).get("text"):
        res[_i] = {"text": _text}
e = html.escape
SRC_RU = {"uz": "узбекский", "ru": "русский", "en": "английский", "zh": "китайский", "ar": "арабский",
          "fr": "французский", "es": "испанский"}


def mmss(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


spk_opts = "".join(f"<option value='{e(k)}'>{e(k)} — {e(roles.get(k, ''))[:60]}</option>" for k in m["speakers"])
cast = "".join(
    f"<tr><td>{e(k)}</td><td>{e(roles.get(k, '—'))}</td><td class=num>{v['lines']}</td>"
    f"<td class=num>{v['speech_s']:.0f} с</td><td class=num>{v['median_f0_hz'] or '—'}</td></tr>"
    for k, v in m["speakers"].items())
rows = []
for x in m["lines"]:
    r = res.get(x["id"], {})
    rng = r.get("range")
    fits = r.get("fits", False)
    length = (f"{r.get('units')} / {rng[0]}–{rng[1]}" if rng else "")
    rows.append(
        f"<tr data-spk='{e(x['speaker'])}' class='{'' if fits else 'miss'}'><td class=t>{mmss(x['start'])}<br>"
        f"<span class=muted>{x['dur']:.1f} с</span></td><td class=who><b>{e(x['speaker'])}</b><br>"
        f"<span class=muted>{e(roles.get(x['speaker'], '').split(',')[0])}</span></td>"
        f"<td class=emo>{e(x.get('emotion') or '')}</td><td class=uz>{e(x.get('text_src') or x.get('text_uz', ''))}</td>"
        f"<td class=tr>{e(r.get('text') or '—')}</td><td class='num len'>{e(length)}</td></tr>")
n = len(m["lines"])
fit = sum(r.get("fits", False) for r in res.values())
calls = log.get("call_log", [])
stats = (f"{n} реплик · {len(m['speakers'])} говорящих · перевод: {log['wall_s'] / 60:.1f} мин, "
         f"{log['http_requests']} запросов к GLM, {log['tokens'] / 1000:.0f} тыс. токенов ответа, "
         f"в длину слота {fit} из {n} · {e(log['mode'])}")
page = f"""<!doctype html><html lang=ru><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>{e(m['source'].get('episode') or m['name'])} — перевод ({LANG})</title>
<style>
:root{{--bg:#fff;--fg:#1d1d1f;--muted:#6e6e73;--line:#e2e2e6;--miss:#fff4e0;--accent:#0a66c2}}
@media(prefers-color-scheme:dark){{:root{{--bg:#16161a;--fg:#e8e8ed;--muted:#9a9aa2;--line:#2c2c33;--miss:#3a2e14;--accent:#6aa8ff}}}}
body{{font:15px/1.45 system-ui,-apple-system,sans-serif;margin:24px auto;max-width:1300px;padding:0 16px;color:var(--fg);background:var(--bg)}}
h1{{font-size:22px;margin-bottom:4px}} .muted{{color:var(--muted);font-size:13px}}
table{{border-collapse:collapse;width:100%}} td,th{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{font-size:13px;color:var(--muted);font-weight:600;position:sticky;top:0;background:var(--bg)}}
.num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}} .t{{white-space:nowrap;font-variant-numeric:tabular-nums}}
.who{{white-space:nowrap}} .uz{{width:36%}} .tr{{width:36%}} tr.miss .len{{background:var(--miss)}}
.cast{{width:auto;margin:10px 0 18px}} .bar{{display:flex;gap:16px;align-items:center;margin:12px 0;flex-wrap:wrap}}
select,label{{font:inherit}}
</style>
<h1>{e(m['source'].get('episode') or m['name'])}</h1>
<div class=muted>{stats}</div>
<h3>Кто есть кто (по сценарию, GLM) </h3>
<table class=cast><tr><th>метка</th><th>кто это</th><th>реплик</th><th>речи</th><th>тон, Гц</th></tr>{cast}</table>
<div class=bar><label>Говорящий: <select id=spk><option value=''>все</option>{spk_opts}</select></label>
<label><input type=checkbox id=miss> только не попавшие в длину</label></div>
<table id=lines><tr><th>время</th><th>кто</th><th>эмоция</th><th>{SRC_RU.get(m.get('lang', 'uz'), 'оригинал')} (распознано)</th><th>перевод ({LANG})</th><th>слоги / слот</th></tr>
{''.join(rows)}</table>
<script>
const spk=document.getElementById('spk'),miss=document.getElementById('miss');
function f(){{for(const tr of document.querySelectorAll('#lines tr[data-spk]')){{
 tr.hidden=(spk.value&&tr.dataset.spk!==spk.value)||(miss.checked&&!tr.classList.contains('miss'));}}}}
spk.onchange=f;miss.onchange=f;
</script>"""
out = D / f"translation_{TAG}_{LANG}.html"
out.write_text(page)
print(out)
