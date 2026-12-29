{% verbatim %}
// The editor of one dubbed episode (studio/<job>/editor/<lang>/), laid out as an editing room: the source of the
// picked line, the program monitor, the properties, the project (lines, characters), a tool palette, the timeline
// and the level meters. The data: the editor row from the API (what the person changed, what the GPU host is doing)
// and state.json from the storage (the lines, who says them, their takes, the voice samples). The page mixes the dub
// itself - the background stem, the original voice stem silenced where the dub speaks, and every dubbed line as a
// clip - so a change is heard at once and the original is one switch away.
(() => {
"use strict";
const CFG = JSON.parse(document.getElementById("cfg").textContent);
const T = JSON.parse(document.getElementById("i18n").textContent);
const CSRF = document.querySelector('meta[name="csrf"]').content;
const API = `/api/v1/dubbing/jobs/${CFG.uid}/editor/${CFG.lang}/`;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const r2 = x => Math.round(x * 100) / 100;
const fmt = (t, d = 1) => {
  t = Math.max(0, t || 0);
  const h = Math.floor(t / 3600), m = Math.floor(t / 60) % 60, s = t - Math.floor(t / 60) * 60;
  const tail = `${String(m).padStart(2, "0")}:${s.toFixed(d).padStart(d ? 3 + d : 2, "0")}`;
  return DUR >= 3600 ? `${String(h).padStart(2, "0")}:${tail}` : `${String(Math.floor(t / 60)).padStart(2, "0")}:${s.toFixed(d).padStart(d ? 3 + d : 2, "0")}`;
};
const say = (text, vars = {}) => Object.entries(vars).reduce((s, [k, v]) => s.replace(`{${k}}`, v), text || "");
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const blank = () => ({lines: {}, added: {}, characters: {}, roles: {}});
const ICON = {
  play: '<svg viewBox="0 0 20 20" aria-hidden="true" focusable="false"><path d="M6 4l10 6-10 6z" fill="currentColor"/></svg>',
  pause: '<svg viewBox="0 0 20 20" aria-hidden="true" focusable="false"><path d="M5 4h4v12H5zM11 4h4v12h-4z" fill="currentColor"/></svg>',
  pick: '<svg viewBox="0 0 20 20" aria-hidden="true" focusable="false"><path d="M11 6l3 3-6.500 6.500-3.500 1 1-3.500zM13.500 3.500a1.400 1.400 0 0 1 2 0l1 1a1.400 1.400 0 0 1 0 2L15 8l-3-3z" fill="none" stroke="currentColor" stroke-width="1.400" stroke-linejoin="round"/></svg>',
};
let DUR = 0;

// ------------------------------------------------------------------ the data
let ED = null, ST = null, stVersion = -1;
let edits = blank(), revision = 0, savedBody = JSON.stringify(edits), saving = null, saveAgain = false, saveTimer = 0;
let lines = [], byId = new Map(), people = [], personOf = {}, MUTES = [];
let sel = null, range = null, picking = null, program = "dub", tool = "select", castSel = null;
let picks = new Set();                          // the lines picked together (a box, Shift and a click); `sel` is one of them
let lent = null;                                // the voice taken with the picker, lent to the lines dubbed next
let gaps = [], gapLevel = 0;                    // where a voice sounds in the original and no line stands
const tabs = {src: "orig", prop: "line", proj: "lines"};
const colMemo = new Map();                      // a character keeps its colour while the page is open
const mon = {orig: false, dub: false, bed: false, off: new Set(), solo: new Set()};  // muted while listening
const undoStack = [], redoStack = [];
let lastKey = "", lastKeyAt = 0, placeTimer = 0, lastResult = null;
const toPlace = new Set();

async function api(path, opt = {}) {
  const r = await fetch(API + path, {
    method: opt.method || "GET", credentials: "same-origin",
    headers: {"X-CSRFToken": CSRF, ...(opt.json ? {"Content-Type": "application/json"} : {})},
    body: opt.json ? JSON.stringify(opt.json) : undefined,
  });
  const j = await r.json().catch(() => ({}));
  if (r.status === 409) return {conflict: true, ...j};
  if (!r.ok) {
    const words = v => typeof v === "string" ? v : Array.isArray(v) ? v.map(words).join(" ") : v && typeof v === "object" ? Object.values(v).map(words).join(" ") : "";
    throw new Error(words(j) || r.statusText);
  }
  return j;
}
const fileUrl = rel => new URL(rel, `${ED.files}${CFG.lang}/`).href;
const norm = e => ({...blank(), ...Object.fromEntries(Object.entries(e || {}).filter(([k]) => k in blank()))});
const sameSample = (a, b) => JSON.stringify(a || null, a ? Object.keys(a).sort() : undefined) === JSON.stringify(b || null, b ? Object.keys(b).sort() : undefined);
const editOf = id => edits.lines[id] || edits.added[id] || {};
const isAdded = id => id in edits.added;

function view(s) {  // a line as it is now: what the pipeline made, with the person's changes over it
  const e = editOf(s.id), added = isAdded(s.id);
  const label = e.speaker || s.label0;
  const at = e.at ?? s.start, until = e.until ?? (e.at != null ? at + (s.end - s.start) : s.end);
  const text = (e.text || "").trim() || s.base || "";
  const src0 = s.src0 ?? s.src ?? "";
  const src = added ? (e.text_src ?? s.src ?? "") : ((e.src || "").trim() || src0);
  const mode = e.mode || null;
  const eff = mode === "original" ? "original" : mode === "mute" ? "mute" : mode === "dub" ? "dub" : s.auto;
  const pitch = e.pitch ?? 1, gain = e.gain ?? 0;
  const sample = e.sample || (edits.characters[label] || {}).sample || null;
  const take = s.take || null, was = take && take.recipe;
  const stale = eff === "dub" && !!take && !(was && was.text === text && was.speaker === label
    && Math.abs((was.pitch ?? 1) - pitch) < 0.002 && sameSample(was.sample, sample));
  const state = eff === "dub" || eff === "none" ? (text ? (take ? "dub" : "todo") : "none") : eff;
  return {...s, e, label, who: personOf[label] || label, at, until, text, src, src0, mode, pitch, gain, gain0: s.gain || 0, sample, take, stale, state,
          audio: e.audio || {}, hidden: !!e.hidden, unclear: !!(take && take.unclear && !stale)};
}
const hasDub = v => v.state === "dub" && !!v.clip;
// the take of a line at its own speed, before anything was cut: its length and outline (the clip itself when nothing was)
const takeOf = v => v.clip.take || {dur: v.clip.dur, peaks: v.clip.peaks || []};
const joined = pairs => {  // pieces of a take, sorted, the overlapping ones as one
  const out = [];
  for (const [a, b] of [...pairs].sort((x, y) => x[0] - y[0])) { const last = out[out.length - 1]; if (last && a <= last[1]) last[1] = Math.max(last[1], b); else out.push([a, b]); }
  return out;
};
const SPEAKS = {man: 150, woman: 250};  // Hz: a speaking voice is not above these (the voicing's own rule, dub_pitch.py)
const needsWork = v => v.stale || v.state === "todo" || v.state === "none" || v.unclear || !!(v.take && v.take.again_error);

function rebuild() {  // lines, characters and where the original voice is silent, from the state and the edits
  personOf = {...(ST.labels || {})};
  people = ST.characters.map(p => ({...p}));
  for (const [label, role] of Object.entries(edits.roles)) {
    if (!(label in personOf)) {
      personOf[label] = label;
      const [name, ...rest] = role.split(",");
      people.push({id: label, name: name.trim(), about: rest.join(",").trim(), labels: [label], lines: 0, samples: [], added: true});
    }
  }
  const known = new Set(ST.lines.map(s => s.id));
  const rows = ST.lines.filter(s => !(s.flags || []).includes("added") || isAdded(s.id)).map(s => {
    if (!isAdded(s.id)) return s;                // an added line is where the edits put it, whatever the state says
    const e = edits.added[s.id];
    return {...s, start: +e.start, end: +e.end, label0: e.speaker || s.label0, src: e.text_src ?? s.src};
  });
  const fresh = Object.entries(edits.added).filter(([id]) => !known.has(id)).map(([id, e]) => ({
    id, start: +e.start, end: +e.end, label0: e.speaker || (people[0] || {id: "NEW"}).id, src: e.text_src || "",
    base: "", auto: "dub", flags: ["added"], take: null, gain: 0, pitch: 1, muted: false}));
  lines = [...rows, ...fresh].map(view).filter(v => !v.hidden).sort((a, b) => a.at - b.at || (a.id < b.id ? -1 : 1));
  for (const v of lines) {                       // a label nobody knows: a character of its own, so the line has a track
    if (!people.some(p => p.id === v.who)) people.push({id: v.who, name: v.who, about: "", labels: [v.label], lines: 0, samples: [], added: true});
  }
  byId = new Map(lines.map(v => [v.id, v]));
  for (const p of people) { p.now = 0; if (!colMemo.has(p.id)) colMemo.set(p.id, 1 + colMemo.size % 8); p.col = colMemo.get(p.id); }
  const pid = Object.fromEntries(people.map(p => [p.id, p]));
  for (const v of lines) { pid[v.who].now++; v.col = pid[v.who].col; }
  // A character's calm voice: the pitch he speaks at when he neither shouts nor cries - the median of his lines; of one
  // who cries in most of them, the median of his calm lines (2 s of them at least), and without those a man's or a
  // woman's speaking voice at most - then his longest calm line, and how every line sounds against that pitch. A clone
  // is as high as its sample, so the voice lists say which sample is which.
  const median = a => { const q = [...a].sort((x, y) => x - y), n = q.length; return n ? (n % 2 ? q[(n - 1) / 2] : (q[n / 2 - 1] + q[n / 2]) / 2) : 0; };
  for (const p of people) {
    const mine = lines.filter(v => v.who === p.id && v.hz && v.why !== "song" && !(v.flags || []).some(f => f === "read" || f === "added"));
    const top = SPEAKS[p.gender];
    let calm = median(mine.map(v => v.hz));
    if (top && calm > top) {
      const quiet = mine.filter(v => v.hz <= 1.1 * top), base = median(quiet.map(v => v.hz));
      calm = quiet.reduce((sum, v) => sum + v.end - v.start, 0) >= 2 && calm >= 1.3 * base ? base : top;
    }
    p.calm = calm ? Math.round(calm) : null;
    for (const v of mine) v.manner = v.hz / calm >= 1.6 ? "shout" : v.hz / calm >= 1.25 ? "raised" : "calm";
    const good = v => Math.min(v.end - v.start, 5) - 8 * Math.log2(v.hz / calm);  // long, and low rather than high: a second for an eighth of an octave
    const quiet = mine.filter(v => v.manner === "calm" && v.end - v.start >= 1);
    p.calmLine = quiet.length ? quiet.reduce((a, b) => good(b) > good(a) ? b : a).id : null;
  }
  // the original voice is silent under the dub (the mix's own stretches), opened or closed where a line changed sides
  const spans = (ST.mutes || []).map(([a, b]) => [a, b]);
  const open = [];
  for (const v of lines) {
    const dubbedNow = v.state !== "original" && v.state !== "none";
    // ... also under a line added by hand once it has a take: it was put over a voice the recognition has no words for
    if (dubbedNow && v.muted === false && (v.src || (isAdded(v.id) && hasDub(v)))) spans.push([v.start - 0.12, v.end + 0.12]);
    if (!dubbedNow && v.muted) open.push([v.start - 0.05, v.end + 0.12]);
  }
  spans.sort((x, y) => x[0] - y[0]);
  MUTES = [];
  for (const [a, b] of spans) {
    let parts = [[a, b]];
    for (const [oa, ob] of open) parts = parts.flatMap(([x, y]) => oa >= y || ob <= x ? [[x, y]] : [[x, Math.min(y, oa)], [Math.max(x, ob), y]].filter(([p, q]) => q - p > 0.01));
    for (const p of parts) { const last = MUTES[MUTES.length - 1]; if (last && p[0] <= last[1]) last[1] = Math.max(last[1], p[1]); else MUTES.push(p); }
  }
  if (sel && !byId.has(sel)) sel = null;
  picks = new Set([...picks].filter(i => byId.has(i)));
  if (!sel && picks.size) sel = lines.find(v => picks.has(v.id)).id;
  if (sel) picks.add(sel);
  if (castSel && !pid[castSel]) castSel = null;
  findGaps();
}
const many = () => picks.size > 1;
const group = () => lines.filter(v => picks.has(v.id));  // the lines picked together, in the order they are said
// Where a voice sounds in the original and no line stands: what the recognition passed by - and cries, laughter,
// breath, which nobody dubs. A moment of the voice's outline counts from 0.3 of a dubbed line's usual level; 0.6 s
// and longer is a place, a pause of 0.3 s inside it is still the same one.
function findGaps() {
  gaps = [];
  if (!peaks || !ST) return;
  const per = ST.peaks.per_s, n = peaks.length, taken = new Uint8Array(n);
  const cover = (a, b) => taken.fill(1, clamp(Math.floor((a - 0.15) * per), 0, n), clamp(Math.ceil((b + 0.15) * per), 0, n));
  if (!gapLevel) {
    const mid = a => { const q = Array.from(a).sort((x, y) => x - y); return q.length ? q[q.length >> 1] : 0; };
    gapLevel = mid(ST.lines.filter(x => x.state === "dub" && x.end > x.start).map(x => mid(peaks.subarray(Math.floor(x.start * per), Math.max(Math.floor(x.start * per) + 1, Math.floor(x.end * per)))))) || -1;
  }
  if (gapLevel < 0) return;
  for (const x of ST.lines) cover(x.start, x.end);                   // a line taken away by hand stood there too
  for (const v of lines) { cover(v.start, v.end); cover(v.at, hasDub(v) ? v.at + v.clip.dur : v.until); }
  const thr = Math.max(4, gapLevel * 0.3), join = Math.round(0.3 * per);
  for (let i = 0; i < n; i++) {
    if (taken[i] || peaks[i] < thr) continue;
    let last = i;
    for (let j = i + 1; j < n && !taken[j] && j - last <= join; j++) if (peaks[j] >= thr) last = j;
    if ((last + 1 - i) / per >= 0.6) gaps.push([r2(i / per), r2((last + 1) / per)]);
    i = last;
  }
}
const gapAt = t => gaps.find(([a, b]) => t >= a - 0.05 && t <= b + 0.05) || null;
const person = id => people.find(p => p.id === id);
function nextId(prefix) {  // an id no line of this episode ever had (a line taken away leaves its takes behind)
  const used = [...Object.keys(edits.added), ...lines.map(x => x.id), ...(ST.spent || []), ...ST.lines.map(x => x.id)];
  const n = Math.max(0, ...used.filter(i => i.startsWith(prefix) && /^\d+$/.test(i.slice(prefix.length))).map(i => +i.slice(prefix.length)));
  return k => `${prefix}${String(n + (k || 1)).padStart(3, "0")}`;
}

// ------------------------------------------------------------------ changes: every one goes through here
function tidy() {
  for (const [id, e] of Object.entries(edits.lines)) if (!Object.keys(e).length) delete edits.lines[id];
  for (const [id, e] of Object.entries(edits.characters)) if (!e || !e.sample) delete edits.characters[id];
}
function change(fn, opt = {}) {
  const now = Date.now();
  if (!(opt.key && opt.key === lastKey && now - lastKeyAt < 1500)) { undoStack.push(JSON.stringify(edits)); if (undoStack.length > 200) undoStack.shift(); }
  lastKey = opt.key || ""; lastKeyAt = now; redoStack.length = 0;
  fn(edits); tidy(); rebuild();
  if (opt.light) drawLight(opt.light); else drawAll();
  clearTimeout(saveTimer); saveTimer = setTimeout(save, 500);
}
function lineEdit(id, fn, opt) {
  change(ed => { const bag = id in ed.added ? ed.added : ed.lines; const e = bag[id] = {...(bag[id] || {})}; fn(e); }, opt);
}
function linesEdit(ids, fn) {  // the same change for several lines, one step to undo
  change(ed => { for (const id of ids) { const bag = id in ed.added ? ed.added : ed.lines; const e = bag[id] = {...(bag[id] || {})}; fn(e, id); } });
}
function restore(from, to) {
  if (!from.length) return;
  to.push(JSON.stringify(edits)); edits = norm(JSON.parse(from.pop())); lastKey = "";
  rebuild(); drawAll(true); clearTimeout(saveTimer); saveTimer = setTimeout(save, 300);
}
async function save() {
  if (saving) { saveAgain = true; return saving; }
  const body = JSON.stringify(edits);
  if (body === savedBody) return null;
  saving = (async () => {
    try {
      const r = await api("", {method: "PATCH", json: {edits, revision}});
      if (r.conflict) { adopt(r); notice(T.conflict, true); }
      else { ED = r; revision = r.revision; savedBody = body; }
    } catch (e) { notice(e.message, true); }
    finally { saving = null; drawHead(); if (saveAgain) { saveAgain = false; save(); } }
  })();
  drawHead();
  return saving;
}
async function flush() { clearTimeout(saveTimer); await save(); while (saving) await saving; }
function adopt(e, undoable) {  // the edits as the server has them: saved elsewhere, or changed by a step of the studio
  const next = norm(e.edits);
  if (undoable && ST && JSON.stringify(next) !== JSON.stringify(edits)) { undoStack.push(JSON.stringify(edits)); redoStack.length = 0; }
  ED = e; edits = next; revision = e.revision; savedBody = JSON.stringify(edits);
  if (ST) { rebuild(); drawAll(true); }
}
async function ask(verb, json) {  // a request to the GPU host: voice, place, take, redo, build
  await flush();
  try { ED = await api(`${verb}/`, {method: "POST", json: json || {}}); drawHead(); drawClips(); }
  catch (e) { notice(e.message, true); }
}
function audioEdit(id, fn) {  // the sound of the line's take: cut, silenced, slower. The take itself is kept as voiced
  lineEdit(id, e => {
    const a = {...(e.audio || {})};
    fn(a, e);
    for (const k of ["head", "tail", "fade_in", "fade_out"]) { if (a[k] > 0.0005) a[k] = Math.round(a[k] * 1000) / 1000; else delete a[k]; }
    if (!a.speed || Math.abs(a.speed - 1) < 0.005) delete a.speed;
    for (const k of ["cuts", "mutes"]) { if (a[k] && a[k].length) a[k] = joined(a[k]).map(([x, y]) => [Math.round(x * 1000) / 1000, Math.round(y * 1000) / 1000]); else delete a[k]; }
    if (Object.keys(a).length) e.audio = a; else delete e.audio;
  });
  placeSoon(id);
}
function headTo(v, a, e, head) {  // the start of the take cut to `head` s: what is left stays where it is heard
  const by = (head - (a.head || 0)) / (v.clip.speed || 1);
  a.head = head;
  if (Math.abs(by) < 0.005) return;
  if (isAdded(v.id)) { e.start = r2(v.at + by); return; }
  const at = r2(v.at + by);
  if (Math.abs(at - v.start) < 0.011 && Math.abs(v.until - v.end) < 0.011) { delete e.at; delete e.until; }  // its own place again
  else { e.at = at; e.until = r2(Math.max(v.until, at + 0.2)); }
}
function placeSoon(ids) {  // lines moved or made louder: their clips are made again a moment after the last touch
  for (const id of [].concat(ids)) toPlace.add(id);
  clearTimeout(placeTimer);
  placeTimer = setTimeout(() => { const now = [...toPlace].filter(i => byId.has(i) && byId.get(i).take); toPlace.clear(); if (now.length) ask("place", {lines: now}); }, 1500);
}

// ------------------------------------------------------------------ the server: the editor row, live
let ws = null, backoff = 1000, pollTimer = 0, flash = null;
function connect() {
  ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws/dubbing/");
  ws.onopen = () => { backoff = 1000; clearInterval(pollTimer); pollTimer = 0; ws.send(JSON.stringify({edit: {uid: CFG.uid, lang: CFG.lang}})); };
  ws.onmessage = ev => { const m = JSON.parse(ev.data); if (m.type === "editor" && m.editor.job === CFG.uid && m.editor.lang === CFG.lang) onEditor(m.editor); };
  ws.onclose = ev => {
    ws = null;
    if (ev.code === 4401) { location.reload(); return; }
    if (!pollTimer) pollTimer = setInterval(() => api("").then(onEditor).catch(() => {}), 4000);
    setTimeout(connect, backoff); backoff = Math.min(backoff * 2, 30000);
  };
}
function resultWords(r) {  // what a `redo` request did, from its counts
  const c = r.counts || {}, out = [];
  if ("heard" in c) out.push((c.heard || c.same || c.reworded ? say(T.rHeard, {n: c.heard, words: c.reworded || 0, same: c.same || 0}) : T.rHeardNone)
    + (c.unheard ? ` ${say(T.rUnheard, {n: c.unheard})}` : ""));
  if ("checked" in c) out.push(say(T.rWho, {n: c.moved, all: c.checked}));
  if ("translated" in c) out.push(say(T.rTranslated, {n: c.translated}) + (c.untranslated ? ` ${say(T.rUntranslated, {n: c.untranslated})}` : ""));
  if ("voiced" in c) out.push(say(T.rVoiced, {n: c.voiced}));
  return out.join(" ");
}
function onEditor(e) {
  const mine = JSON.stringify(edits) === savedBody && !saving;
  if (e.revision !== revision && mine) adopt(e, true); else ED = e;
  const res = e.result && e.result.id ? e.result : null;
  if (res && lastResult !== null && res.id !== lastResult && !res.error) { const words = resultWords(res); if (words) notice(words); }
  lastResult = res ? res.id : "";
  drawHead();
  if (e.state === "ready" && e.version !== stVersion) loadState(); else if (e.state !== "ready") drawGate(); else drawClips();
}
async function loadState() {
  const version = ED.version;
  try {
    const st = await (await fetch(ED.state_url, {cache: "no-store"})).json();
    const first = !ST;
    ST = st; stVersion = version;
    rebuild();
    if (first) await start(); else { drawAll(); drawWaves(); }
  } catch (e) { notice(`${T.loadFailed}: ${e.message}`, true); }
}
function notice(text, bad) { flash = {text, bad, until: Date.now() + (bad ? 12000 : 8000)}; drawHead(); setTimeout(drawHead, bad ? 12100 : 8100); }

// ------------------------------------------------------------------ the sound: the page's own mix
const vid = $("#vid"), aBg = $("#aBg"), aVo = $("#aVo");
let M = aBg, slaves = [], ac = null, gVo = null, gVoM = null, gBg = null, gClips = null, gClipsM = null, gEnd = null, meters = [];
let playing = false, timer = 0, stopAt = null, loopFrom = null, lastGate = null, soloSrc = null;
const buffers = new Map(), live = new Map();

function initAudio() {
  if (ac) return;
  ac = new (window.AudioContext || window.webkitAudioContext)();
  gEnd = ac.createGain(); gEnd.channelCount = 2; gEnd.channelCountMode = "explicit"; gEnd.connect(ac.destination);
  const split = ac.createChannelSplitter(2); gEnd.connect(split);  // everything heard is what the meters read
  meters = [0, 1].map(ch => { const a = ac.createAnalyser(); a.fftSize = 1024; split.connect(a, ch); return a; });
  const out = ac.createGain(); out.connect(gEnd);
  out.gain.value = ST.scale || 1;  // the mix is turned down as a whole to stay under -1 dBFS: the same here
  gBg = ac.createGain(); ac.createMediaElementSource(aBg).connect(gBg); gBg.connect(out);
  gVo = ac.createGain(); gVoM = ac.createGain(); ac.createMediaElementSource(aVo).connect(gVo); gVo.connect(gVoM); gVoM.connect(out);
  gClips = ac.createGain(); gClipsM = ac.createGain(); gClips.connect(gClipsM); gClipsM.connect(out);
  gClips.gain.value = program === "dub" ? 1 : 0;
  applyMon();
}
function applyMon() {  // the tracks switched off while listening (the video that is built does not change)
  if (!ac) return;
  const set = (g, off) => g.gain.setTargetAtTime(off ? 0 : 1, ac.currentTime, 0.015);
  set(gBg, mon.bed); set(gVoM, mon.orig); set(gClipsM, mon.dub);
}
const audible = who => !mon.off.has(who) && (!mon.solo.size || mon.solo.has(who));
function buffer(file) {
  if (!buffers.has(file)) {
    buffers.set(file, fetch(fileUrl(file)).then(r => { if (!r.ok) throw new Error(r.statusText); return r.arrayBuffer(); })
      .then(b => ac.decodeAudioData(b)).catch(e => { buffers.delete(file); throw e; }));
    if (buffers.size > 400) buffers.delete(buffers.keys().next().value);
  }
  return buffers.get(file);
}
function setProgram(p) {
  program = p;
  if (ac) { gClips.gain.setTargetAtTime(p === "dub" ? 1 : 0, ac.currentTime, 0.015); lastGate = null; if (!playing) gate(M.currentTime); }
  for (const b of $$("#prog button")) { const on = b.dataset.p === p; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); }
}
function gate(t) {  // the original voice: whole in the original, silent under the dub
  let want = 1;
  if (program === "dub") {
    const x = t + 0.03;
    let lo = 0, hi = MUTES.length - 1;
    while (lo <= hi) { const mid = (lo + hi) >> 1; if (MUTES[mid][1] < x) lo = mid + 1; else if (MUTES[mid][0] > x) hi = mid - 1; else { want = 0; break; } }
  }
  if (want !== lastGate) { gVo.gain.cancelScheduledValues(ac.currentTime); gVo.gain.setTargetAtTime(want, ac.currentTime, 0.012); lastGate = want; }
}
function feed(t) {  // the dubbed lines about to sound are started on the audio clock; the next ones are fetched ahead
  for (const v of lines) {
    if (v.at > t + 8) break;
    if (v.state !== "dub" || !v.clip || v.at + v.clip.dur <= t || !audible(v.who)) continue;
    const ready = buffer(v.clip.file);
    ready.catch(() => {});                      // a clip that did not load is tried again on the next pass
    if (v.at > t + 0.5 || live.has(v.id)) continue;
    live.set(v.id, null);
    ready.then(buf => {
      if (!playing || live.get(v.id) !== null) return;
      const now = M.currentTime, src = ac.createBufferSource(), g = ac.createGain();
      if (v.at + buf.duration <= now) { live.delete(v.id); return; }
      src.buffer = buf; g.gain.value = 10 ** ((v.gain - (v.gain0 ?? 0)) / 20); src.connect(g); g.connect(gClips);
      src.start(ac.currentTime + Math.max(0, v.at - now), Math.max(0, now - v.at));
      live.set(v.id, src);
      src.onended = () => { if (live.get(v.id) === src) live.delete(v.id); };
    }).catch(() => live.delete(v.id));
  }
}
function stopClips() { for (const src of live.values()) if (src) { src.onended = null; try { src.stop(); } catch (e) { /* not started */ } } live.clear(); }
function stopSolo() { if (soloSrc) { soloSrc.onended = null; try { soloSrc.stop(); } catch (e) { /* ended */ } soloSrc = null; } }
async function play() {
  initAudio(); if (ac.state === "suspended") await ac.resume();
  stopSolo();
  const t = M.currentTime >= DUR - 0.1 ? 0 : M.currentTime;
  if (t !== M.currentTime) M.currentTime = t;
  for (const el of slaves) if (Math.abs(el.currentTime - t) > 0.04) el.currentTime = t;
  playing = true; lastGate = null; gate(t);
  await Promise.allSettled([M, ...slaves].map(el => el.play()));
  clearInterval(timer); timer = setInterval(tick, 40); drawTransport(); meterLoop();
}
function pause() {
  playing = false; clearInterval(timer); stopAt = loopFrom = null;
  for (const el of [M, ...slaves]) el.pause();
  stopClips(); drawTransport();
}
function seek(t, keep) {
  t = clamp(t, 0, Math.max(0, DUR - 0.05));
  M.currentTime = t; for (const el of slaves) el.currentTime = t;
  stopClips(); lastGate = null; if (!keep) stopAt = loopFrom = null;
  if (ac) gate(t);
  drawPlayhead(t);
}
function tick() {
  const t = M.currentTime;
  for (const el of slaves) {  // the stems follow the picture: a nudge of speed for a small drift, a jump for a big one
    const d = el.currentTime - t;
    if (Math.abs(d) > 0.09) el.currentTime = t; else el.playbackRate = clamp(1 - d * 0.6, 0.96, 1.04);
    if (el.paused && !M.paused) el.play().catch(() => {});
  }
  gate(t); feed(t); drawPlayhead(t);
  if (stopAt != null && t >= stopAt) { if (loopFrom != null && $("#loop").checked) { const a = loopFrom, b = stopAt; seek(a, true); stopAt = b; loopFrom = a; } else pause(); }
  else if (M.ended || t >= DUR - 0.06) pause();
}
function playRange(a, b, prog) { if (prog) setProgram(prog); seek(a); stopAt = b; loopFrom = a; play(); }
function playLine(v, prog) { const len = Math.max(v.until - v.at, v.clip ? v.clip.dur : 0, v.end - v.start); playRange(Math.max(0, v.at - 0.6), Math.min(DUR, v.at + len + 0.5), prog); }
async function solo(file) {  // one clip alone: a take, a voice sample
  pause(); initAudio(); if (ac.state === "suspended") await ac.resume();
  try {
    const buf = await buffer(file);
    stopSolo();
    const src = ac.createBufferSource(); src.buffer = buf; src.connect(gEnd); src.start(); soloSrc = src; meterLoop();
    src.onended = () => { if (soloSrc === src) soloSrc = null; };
  } catch (e) { notice(`${T.loadFailed}: ${e.message}`, true); }
}

// the level meters: what is heard, in dB, with a peak that holds for a moment
const meterBox = $("#cMeter"), level = [-90, -90], held = [-90, -90], heldAt = [0, 0], data = new Float32Array(1024);
let meterOn = false;
function meterLoop() { if (!meterOn) { meterOn = true; requestAnimationFrame(meterStep); } }
function meterStep(now) {
  let any = false;
  meters.forEach((a, ch) => {
    a.getFloatTimeDomainData(data);
    let top = 0; for (let i = 0; i < data.length; i++) { const x = Math.abs(data[i]); if (x > top) top = x; }
    const db = top > 0 ? Math.max(-90, 20 * Math.log10(top)) : -90;
    level[ch] = Math.max(db, level[ch] - 1.2);                       // falls back about 70 dB a second
    if (db >= held[ch] || now - heldAt[ch] > 1500) { held[ch] = db >= held[ch] ? db : level[ch]; heldAt[ch] = now; }
    if (level[ch] > -89) any = true;
  });
  drawMeter();
  if (any || playing || soloSrc) requestAnimationFrame(meterStep); else meterOn = false;
}
function drawMeter() {
  const dpr = window.devicePixelRatio || 1, w = meterBox.clientWidth, h = meterBox.clientHeight;
  if (!w || !h) return;
  if (meterBox.width !== Math.round(w * dpr) || meterBox.height !== Math.round(h * dpr)) { meterBox.width = Math.round(w * dpr); meterBox.height = Math.round(h * dpr); }
  const g = meterBox.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  const top = 10, bottom = h - 22, floor = -60, y = db => top + (bottom - top) * clamp(db / floor, 0, 1);
  const barW = 11, x0 = w - 2 * barW - 12;
  g.font = `10px ${css("--font-ui")}`; g.textBaseline = "middle"; g.textAlign = "right"; g.fillStyle = css("--ed-text-3");
  for (let db = 0; db >= floor; db -= 6) g.fillText(String(db), x0 - 5, y(db));
  const ok = css("--ed-ok"), warn = css("--ed-warn"), bad = css("--ed-bad"), lane = css("--ed-lane");
  [0, 1].forEach(ch => {
    const x = x0 + ch * (barW + 3);
    g.fillStyle = lane; g.fillRect(x, top, barW, bottom - top);
    const part = (from, to, colour) => { const a = Math.max(level[ch], from); if (level[ch] > from) { g.fillStyle = colour; g.fillRect(x, y(Math.min(level[ch], to)), barW, y(from) - y(Math.min(level[ch], to))); } return a; };
    part(floor, -12, ok); part(-12, -3, warn); part(-3, 0, bad);
    if (held[ch] > floor) { g.fillStyle = held[ch] > -3 ? bad : held[ch] > -12 ? warn : ok; g.fillRect(x, y(held[ch]), barW, 2); }
  });
  g.textAlign = "center"; g.fillStyle = css("--ed-text-2");
  const peak = Math.max(held[0], held[1]);
  g.fillText(peak > floor ? peak.toFixed(1) : "−∞", x0 + barW + 1, h - 10);
}

// ------------------------------------------------------------------ the timeline
const scroll = $("#tlScroll"), inner = $("#tlInner"), ph = $("#ph"), tl = $("#tl");
const ZOOM_MAX = 160;                                       // pixels a second at the closest
let pps = 24, peaks = null, labelW = 195, drawQueued = false, clipEls = new Map(), scrubBase = null, scrubStale = true, phs = [];
let trimShow = null;                                        // a take being shortened by its edge: what is left of it
let moveBy = 0;                                             // the picked lines being dragged together: by this many s
let zoomAim = null, zoomRaf = 0, zoomWas = 0;               // the scale the timeline is gliding to
const still = window.matchMedia("(prefers-reduced-motion: reduce)");
const LAB = [0, 1, 2, 3, 4, 5, 6, 7, 8].map(n => n ? css(`--lab-${n}`) : "");
const lanePx = t => t * pps;
const timeAt = clientX => clamp((clientX - scroll.getBoundingClientRect().left - labelW + scroll.scrollLeft) / pps, 0, DUR);
const laneW = () => Math.max(50, scroll.clientWidth - labelW);

function buildTimeline() {
  const shown = people.filter(p => p.now || p.added);
  $("#tlRows").innerHTML = shown.map((p, n) => `<div class="tl__row lab-${p.col}${audible(p.id) ? "" : " is-off"}" data-who="${esc(p.id)}">
    <div class="th"><span class="th__id is-lab">${n + 1}</span>
      <button type="button" class="th__name" data-open="${esc(p.id)}" title="${esc(p.name)}${p.about ? ` (${esc(p.about)})` : ""}">${esc(p.name)}<small>${p.now}</small></button>
      <span class="th__ms"><button type="button" data-ms="m" aria-pressed="${mon.off.has(p.id)}" title="${esc(T.muteTrack)}">M</button><button type="button" data-ms="s" aria-pressed="${mon.solo.has(p.id)}" title="${esc(T.soloTrack)}">S</button></span></div>
    <div class="tl__lane"><div class="tl__range" hidden></div></div></div>`).join("");
  $("#tlCount").textContent = say(T.tracksN, {n: shown.length});
  clipEls = new Map();
  setZoom(pps, true);
}
const zoomWhole = () => clamp((laneW() - 8) / Math.max(1, DUR), 0.02, ZOOM_MAX);   // the whole video in the window
const zoomMin = () => Math.min(8, zoomWhole());
const clipLen = v => v.state === "dub" && v.clip ? Math.max(v.clip.dur, 0.2) : Math.max(v.until - v.at, 0.2);
function setZoom(next, quiet, anchorX) {  // the timeline at another scale, at once: everything on it is laid out again
  const box = scroll.getBoundingClientRect();
  const ax = anchorX != null ? clamp(anchorX - box.left - labelW, 0, laneW()) : laneW() / 2;
  const centre = (scroll.scrollLeft + ax) / pps;
  labelW = parseFloat(getComputedStyle(inner).getPropertyValue("--label-w")) * parseFloat(getComputedStyle(document.documentElement).fontSize) || 195;
  scale(clamp(next, zoomMin(), ZOOM_MAX), quiet ? null : {t: centre, ax});
  drawClips(); drawRange();
}
function scale(next, aim) {  // the lengths alone, as light as a frame of a glide needs; aim: this moment stays at this x
  pps = next;
  inner.style.width = `${labelW + DUR * pps}px`;
  for (const [id, el] of clipEls) { const v = byId.get(id); if (v) { el.style.left = `${lanePx(v.at)}px`; el.style.width = `${Math.max(3, lanePx(clipLen(v)) - 1)}px`; } }
  $("#vClip").style.width = `${lanePx(DUR)}px`;
  for (const el of $$(".tl__row--bed .bed")) el.style.width = `${lanePx(DUR)}px`;
  if (aim) scroll.scrollLeft = Math.max(0, aim.t * pps - aim.ax);
  const lo = zoomMin(), bar = $("#zoomBar");
  $("#zoomOut").disabled = pps <= lo * 1.001; $("#zoomIn").disabled = pps >= ZOOM_MAX * 0.999;
  if (!zoomDrag) bar.value = Math.round(1000 * Math.log(pps / lo) / Math.log(ZOOM_MAX / lo));
  paintRange(range); drawWaves(); drawPlayhead(M.currentTime);
}
// The scale glides to where it is asked: a wheel, a pinch, a key and a button all feel the same, and the moment
// under the pointer (without one: the playhead when it is in sight, else the middle) stays where it is.
function zoomTo(target, anchorX, aim) {
  const box = scroll.getBoundingClientRect(), w = laneW(), head = lanePx(M.currentTime) - scroll.scrollLeft;
  const ax = anchorX != null ? clamp(anchorX - box.left - labelW, 0, w) : head >= 0 && head <= w ? head : w / 2;
  zoomAim = {to: clamp(target, zoomMin(), ZOOM_MAX), ...(aim || {t: (scroll.scrollLeft + ax) / pps, ax})};
  if (still.matches) { scale(zoomAim.to, zoomAim); zoomAim = null; return; }
  if (!zoomRaf) { zoomWas = 0; zoomRaf = requestAnimationFrame(zoomStep); }
}
function zoomStep(now) {
  zoomRaf = 0;
  if (!zoomAim) return;
  const k = 1 - Math.exp(-(zoomWas ? clamp(now - zoomWas, 0, 64) : 16) / 60);   // nine tenths of the way in about 0.14 s
  zoomWas = now;
  let next = pps * (zoomAim.to / pps) ** k;                 // in equal steps of the ratio: 2x to 4x feels as 4x to 8x
  const there = Math.abs(Math.log(zoomAim.to / next)) < 0.004;
  if (there) next = zoomAim.to;
  scale(next, zoomAim);
  if (there) zoomAim = null; else zoomRaf = requestAnimationFrame(zoomStep);
}
const zoomGoal = () => zoomAim ? zoomAim.to : pps;
function zoomBy(d, anchorX) { zoomTo(zoomGoal() * (d > 0 ? 1.6 : 1 / 1.6), anchorX); }
function zoomFit() { zoomTo(zoomWhole(), null, {t: 0, ax: 0}); }
function zoomSpan(a, b) { zoomTo((laneW() - 24) / Math.max(0.5, b - a), null, {t: a, ax: 12}); }  // this stretch fills the window
let zoomDrag = false;
function busyLines() {
  const ids = new Set();
  for (const q of ED.queue || []) {
    for (const i of q.lines || (q.line ? [q.line] : [])) ids.add(i);
    if (q.start != null) for (const v of lines) { const m = (v.at + v.until) / 2; if (m >= q.start && m <= q.end) ids.add(v.id); }
  }
  return ids;
}
const inSpan = (v, a, b) => { const m = (v.at + v.until) / 2; return m >= a && m <= b; };
function clipClass(v, busy) {
  return `clip lab-${v.col}` + (picks.has(v.id) ? " is-sel" : "") + (v.stale || v.state === "todo" ? " is-stale" : "") + (v.unclear ? " is-bad" : "")
    + (v.state === "original" ? " is-orig" : "") + (v.state === "mute" ? " is-mute" : "") + (v.state === "none" ? " is-none" : "")
    + (range && inSpan(v, range[0], range[1]) ? " is-in" : "") + (busy.has(v.id) ? " is-busy" : "");
}
function drawClips() {
  if (!ST) return;
  scrubStale = true;
  const busy = busyLines(), seen = new Set();
  const lanes = Object.fromEntries($$("#tlRows .tl__row").map(r => [r.dataset.who, r.querySelector(".tl__lane")]));
  if (lines.some(v => !(v.who in lanes))) {
    if (people.some(p => p.id && !(p.id in lanes) && (p.now || p.added))) { buildTimeline(); return; }
  }
  for (const v of lines) {
    const lane = lanes[v.who]; if (!lane) continue;
    let el = clipEls.get(v.id);
    if (!el) {
      el = document.createElement("button"); el.type = "button"; el.dataset.id = v.id; el.tabIndex = -1;
      el.innerHTML = '<i class="clip__start"></i><span></span><i class="clip__end"></i>';
      clipEls.set(v.id, el);
    }
    if (el.parentNode !== lane) lane.appendChild(el);
    el.className = clipClass(v, busy);
    el.style.left = `${lanePx(v.at)}px`; el.style.width = `${Math.max(3, lanePx(clipLen(v)) - 1)}px`;
    el.children[1].textContent = v.text || v.src;
    el.title = `${fmt(v.at)} ${v.text || v.src}`;
    seen.add(v.id);
  }
  for (const [id, el] of clipEls) if (!seen.has(id)) { el.remove(); clipEls.delete(id); }
  const on = new Set(group().map(v => v.who));
  for (const r of $$("#tlRows .tl__row")) {
    r.classList.toggle("is-on", on.has(r.dataset.who));
    const p = person(r.dataset.who), n = r.querySelector(".th__name small"); if (p && n) n.textContent = p.now;
  }
}
function fit(c, h0) {
  const dpr = window.devicePixelRatio || 1, w = c.id === "cScrub" || c.classList.contains("wave2") ? Math.max(50, c.clientWidth) : laneW();
  const h = h0 || c.clientHeight || c.closest(".tl__row").clientHeight;
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); if (c.closest(".tl__lane")) c.style.width = `${w}px`; }
  const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  return [g, w, h];
}
function drawWaves() {
  if (!ST || drawQueued) return;
  drawQueued = true;
  requestAnimationFrame(() => {
    drawQueued = false;
    const x0 = scroll.scrollLeft, dim = css("--ed-text-3"), rule = css("--ed-line-2"), accent = css("--ed-accent"), warn = css("--ed-warn"), bad = css("--ed-bad"), text = css("--ed-text");
    let [g, w, h] = fit($("#cRuler"));
    const step = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1200].find(s => s * pps >= 76) || 1800;
    g.fillStyle = dim; g.strokeStyle = rule; g.font = `11px ${css("--font-ui")}`; g.textBaseline = "middle";
    for (let t = Math.floor(x0 / pps / step) * step; t * pps < x0 + w; t += step) {
      const x = Math.round(t * pps - x0) + 0.5;
      g.beginPath(); g.moveTo(x, h - 7); g.lineTo(x, h); g.stroke();
      g.fillText(fmt(t, 0), x + 4, h / 2);
    }
    const t0 = x0 / pps, t1 = (x0 + w) / pps;
    for (const v of lines) {  // what asks for attention, as marks on the ruler
      if (v.at > t1) break;
      if (v.until < t0 || !(v.unclear || v.stale || v.state === "todo" || v.state === "none")) continue;
      g.fillStyle = v.unclear ? bad : warn; g.fillRect(Math.round(v.at * pps - x0), h - 3, Math.max(2, (v.until - v.at) * pps), 3);
    }
    if (range) { g.fillStyle = accent; g.fillRect(range[0] * pps - x0, 0, Math.max(2, (range[1] - range[0]) * pps), 3); }
    [g, w, h] = fit($("#cOrig"));
    if (peaks) wave(g, peaks, ST.peaks.per_s, 0, x0, w, h, dim);
    [g, w, h] = fit($("#cDub"));
    g.strokeStyle = dim; g.lineWidth = 1; g.setLineDash([3, 3]);
    for (const [a, b] of gaps) {                              // a voice in the original that nobody dubs: a dashed box
      if (a > t1) break;
      if (b >= t0 && (b - a) * pps >= 4) g.strokeRect(Math.round(a * pps - x0) + 0.5, 7.5, Math.round((b - a) * pps), h - 15);
    }
    g.setLineDash([]);
    for (const v of lines) {
      if (v.at > t1 + Math.abs(moveBy)) break;
      if (!hasDub(v) || v.at + v.clip.dur < t0 - Math.abs(moveBy)) continue;
      const on = picks.has(v.id), by = moveBy && on ? moveBy : 0;
      const show = trimShow && trimShow.id === v.id ? trimShow : {a: v.at + by, b: v.at + v.clip.dur + by, by};
      g.globalAlpha = on ? 0.3 : 0.16; g.fillStyle = LAB[v.col];                    // the take as a clip on its track
      g.fillRect(show.a * pps - x0, 2, Math.max(2, (show.b - show.a) * pps), h - 4);
      g.globalAlpha = 1;
      wave(g, v.clip.peaks || [], 50, v.at + (show.by || 0), x0, w, h, on ? text : LAB[v.col], show.a, show.b);
    }
    drawScrub();
  });
}
function wave(g, p, per, at, x0, w, h, colour, lo, hi) {  // an outline (0-255 per sample) starting at `at` seconds, as bars
  g.fillStyle = colour;                                     // lo, hi: only what is between these seconds
  const from = Math.max(0, Math.floor(Math.max(at, lo ?? at) * pps - x0)), to = Math.min(w, Math.min(at + p.length / per, hi ?? Infinity) * pps - x0);
  for (let x = from; x < to; x++) {
    const a = Math.floor(((x0 + x) / pps - at) * per), b = Math.max(a + 1, Math.floor(((x0 + x + 1) / pps - at) * per));
    let top = 0; for (let k = Math.max(0, a); k < b && k < p.length; k++) if (p[k] > top) top = p[k];
    if (top) { const y = top / 255 * (h - 6); g.fillRect(x, (h - y) / 2, 1, Math.max(1, y)); }
  }
}
function drawScrub() {  // the whole video under the monitor: every line in its character's colour, the stretch, the playhead
  const c = $("#cScrub"); if (!ST || !c.clientWidth) return;
  const dpr = window.devicePixelRatio || 1, w = c.clientWidth, h = 20;
  if (scrubStale || !scrubBase || scrubBase.width !== Math.round(w * dpr)) {
    scrubStale = false;
    scrubBase = document.createElement("canvas"); scrubBase.width = Math.round(w * dpr); scrubBase.height = Math.round(h * dpr);
    const b = scrubBase.getContext("2d"); b.setTransform(dpr, 0, 0, dpr, 0, 0);
    b.fillStyle = css("--ed-lane"); b.fillRect(0, 6, w, 10);
    const k = w / Math.max(1, DUR), warn = css("--ed-warn"), bad = css("--ed-bad");
    for (const v of lines) {
      b.fillStyle = LAB[v.col]; b.globalAlpha = v.state === "dub" ? 1 : 0.4;
      b.fillRect(v.at * k, 8, Math.max(1, (v.until - v.at) * k), 6);
      b.globalAlpha = 1;
      if (v.unclear || v.stale || v.state === "todo" || v.state === "none") { b.fillStyle = v.unclear ? bad : warn; b.fillRect(v.at * k, 2, Math.max(2, (v.until - v.at) * k), 3); }
    }
    if (range) { b.fillStyle = css("--ed-accent"); b.globalAlpha = 0.3; b.fillRect(range[0] * k, 4, Math.max(2, (range[1] - range[0]) * k), 14); b.globalAlpha = 1; }
  }
  const [g] = fit(c, h);
  g.drawImage(scrubBase, 0, 0, w, h);
  const x = Math.round((M.currentTime || 0) / Math.max(1, DUR) * w);
  g.fillStyle = css("--ed-accent"); g.fillRect(x, 0, 1, h);
  g.beginPath(); g.moveTo(x - 5, 0); g.lineTo(x + 6, 0); g.lineTo(x + 0.5, 7); g.closePath(); g.fill();
}
function drawPlayhead(t) {
  ph.style.transform = `translateX(${lanePx(t)}px)`;
  for (const el of phs) el.style.transform = `translateX(${lanePx(t)}px)`;
  $("#tc").textContent = $("#tcTl").textContent = fmt(t);
  if (playing && $("#follow").checked) {
    const x = lanePx(t) - scroll.scrollLeft, w = laneW();
    if (x < 0 || x > w - 40) scroll.scrollLeft = Math.max(0, lanePx(t) - w * 0.15);
  }
  drawScrub();
}
function paintRange(span) { for (const el of $$(".tl__range")) { el.hidden = !span; if (span) { el.style.left = `${lanePx(span[0])}px`; el.style.width = `${Math.max(2, lanePx(span[1] - span[0]))}px`; } } }
function drawRange() {
  paintRange(range);
  tl.toggleAttribute("data-held", !!lent && !picking);
  $("#tlNote").textContent = picking ? T.pickHint : lent && tool === "pick" ? say(T.heldNote, {voice: lent.label})
    : range ? say(T.marked, {a: fmt(range[0]), b: fmt(range[1])}) : many() ? say(T.pickedNote, {n: picks.size}) : "";
  for (const id of ["bToIn", "bToOut", "bClear"]) $(`#${id}`).disabled = !range;
}
function setRange(a, b, quiet) {  // the stretch of the timeline the next action is for
  range = a != null && b - a >= 0.3 ? [r2(clamp(a, 0, DUR)), r2(clamp(b, 0, DUR))] : null;
  scrubStale = true; drawRange(); drawClips(); drawWaves();
  if (range && !quiet) setTab("prop", "range");
  else if (!range && sel && tabs.prop === "range") setTab("prop", "line");  // the stretch is gone: back to the picked line
  else drawProps(true);
  drawSource(); drawCast();
}
function drawTransport() {
  const b = $("#bPlay"); b.innerHTML = `${playing ? ICON.pause : ICON.play}<span class="visually-hidden">${esc(playing ? T.pause : T.play)}</span>`;
  b.title = `${playing ? T.pause : T.play} (Space)`;
}

// the tools: what a click and a drag on the tracks do
function setTool(next) {
  tool = next; tl.dataset.tool = next;
  for (const b of $$("#tools .tool")) b.setAttribute("aria-pressed", b.dataset.tool === next);
  if (next !== "pick" && picking) { picking = null; drawSource(); drawProps(); drawCast(); }
  $("#hint").textContent = T[`hint_${next}`] || "";
  if (ST) drawRange();
}
let drag = null, lastClick = {id: null, at: 0};
const boxEl = document.createElement("div");                           // the box dragged over the tracks to pick lines
boxEl.className = "tl__box"; boxEl.hidden = true; inner.appendChild(boxEl);
const ghostEl = document.createElement("div");                         // a new line while it is dragged out, on its track
ghostEl.className = "tl__ghost"; ghostEl.hidden = true;
const innerXY = ev => { const b = inner.getBoundingClientRect(); return [ev.clientX - b.left, ev.clientY - b.top]; };
scroll.addEventListener("pointerdown", ev => {
  if (ev.button !== 0 || !ST) return;
  const lane = ev.target.closest(".tl__lane"), row = ev.target.closest(".tl__row");
  if (!lane || !row) return;                                           // the track heads have their own buttons
  const clip = ev.target.closest(".clip"), t = timeAt(ev.clientX), more = ev.shiftKey || ev.metaKey || ev.ctrlKey;
  let v = clip && byId.get(clip.dataset.id), onDub = false, kind = "empty";
  if (!v && row.dataset.track === "dub") { v = dubAt(t); onDub = !!v; }  // the Dub track: its takes are clips too
  if (v) {  // the edges of a dubbed line cut the sound of its take; of a line not dubbed, its end moves its place
    const edge = 6 / pps, len = hasDub(v) ? v.clip.dur : Math.max(v.until - v.at, 0.2);
    const first = ev.target.classList.contains("clip__start") || (onDub && t - v.at <= edge);
    const last = ev.target.classList.contains("clip__end") || (onDub && v.at + len - t <= edge);
    kind = more ? "move" : first && hasDub(v) ? "head" : last ? (hasDub(v) ? "tail" : "end") : "move";  // with Shift a line is picked, not cut
  }
  else if (row.dataset.who || row.dataset.track === "dub") kind = "box";  // between the lines: a box that picks them
  if (row.classList.contains("tl__row--ruler")) kind = "seek";
  else if (tool === "zoom") kind = "zoom";
  else if (tool === "razor") { if (v && !onDub) cutLine(v, t); return; }
  else if (tool === "text") { if (v) { editText(v.id); ev.preventDefault(); } return; }
  else if (tool === "hand") kind = "pan";
  else if (tool === "add" && v) kind = "tap";                           // a line stands here: it is picked, no new one over it
  else if (tool !== "select") kind = tool;                              // range, pick, add
  const [cx, cy] = innerXY(ev);
  drag = {kind, id: v ? v.id : null, x: ev.clientX, y: ev.clientY, cx, cy, t, at: v && v.at, until: v && v.until, moved: false, onDub, more, alt: ev.altKey,
          len: v && hasDub(v) ? v.clip.dur : 0, k: v && hasDub(v) ? v.clip.speed || 1 : 1, d: 0,
          head0: v ? v.audio.head || 0 : 0, tail0: v ? v.audio.tail || 0 : 0,
          who: row.dataset.who || null, track: row.dataset.track || null, sl: scroll.scrollLeft, st: scroll.scrollTop};
  if (kind === "move" && !more && many() && picks.has(v.id)) {          // one of the lines picked together: they move as one
    drag.kind = "moveAll"; drag.items = group().map(x => ({id: x.id, at: x.at, until: x.until}));
  }
  if (kind === "box") {
    drag.rows = $$("#tlRows .tl__row").map(r => ({who: r.dataset.who, top: r.offsetTop, bottom: r.offsetTop + r.offsetHeight}));
    drag.picks0 = picks; drag.before = more ? [...picks] : []; drag.hit = new Set(drag.before);
    drag.auto = setInterval(boxScroll, 30);
  }
  if (kind === "add") { drag.lane = lane; drag.room = roomAt(t, drag.who); }  // a new line is drawn on its own track, as far as it is free
  scroll.setPointerCapture(ev.pointerId);
});
function boxTo(ev) {  // the box as far as the pointer, and the lines it touches: on the Dub track its takes, whoever says them
  const d = drag, [x, y] = innerXY(ev), edge = inner.getBoundingClientRect();
  const x0 = Math.max(labelW, Math.min(d.cx, x)), x1 = Math.max(labelW, d.cx, x), t0 = (x0 - labelW) / pps, t1 = (x1 - labelW) / pps;
  let y0 = Math.min(d.cy, y), y1 = Math.max(d.cy, y), who = null;
  if (d.track === "dub") { const r = $(".tl__row.is-d").getBoundingClientRect(); y0 = r.top - edge.top + 2; y1 = r.bottom - edge.top - 2; }
  else who = new Set(d.rows.filter(r => r.bottom > y0 && r.top < y1).map(r => r.who));
  boxEl.style.left = `${x0}px`; boxEl.style.top = `${y0}px`; boxEl.style.width = `${Math.max(1, x1 - x0)}px`; boxEl.style.height = `${Math.max(1, y1 - y0)}px`;
  boxEl.hidden = false;
  const hit = new Set(d.before);
  for (const v of lines) {
    if (v.at > t1) break;
    if (v.at + clipLen(v) >= t0 && (who ? who.has(v.who) : hasDub(v))) hit.add(v.id);
  }
  for (const [id, el] of clipEls) { const on = hit.has(id); if (on !== el.classList.contains("is-sel")) el.classList.toggle("is-sel", on); }
  d.hit = picks = hit; d.last = ev;
  drawWaves();
}
function boxScroll() {  // the box lent at an edge of the timeline: the tracks come to it
  const d = drag, e = d && d.last;
  if (!e || d.kind !== "box") return;
  const b = scroll.getBoundingClientRect(), top = b.top + $("#tlRows").offsetTop - scroll.scrollTop > b.top ? b.top : b.top + 99;
  const dx = e.clientX > b.right - 28 ? 16 : e.clientX < b.left + labelW + 28 ? -16 : 0;
  const dy = d.track === "dub" ? 0 : e.clientY > b.bottom - 24 ? 12 : e.clientY < top + 20 ? -12 : 0;
  const sl = scroll.scrollLeft, st = scroll.scrollTop;
  if (dx) scroll.scrollLeft += dx;
  if (dy) scroll.scrollTop += dy;
  if (scroll.scrollLeft !== sl || scroll.scrollTop !== st) boxTo(e);
}
function cancelDrag(ev) {  // a drag given up: nothing changes
  if (drag && drag.kind === "box") { clearInterval(drag.auto); boxEl.hidden = true; picks = drag.picks0; }
  if (ev && scroll.hasPointerCapture(ev.pointerId)) scroll.releasePointerCapture(ev.pointerId);
  drag = null; trimShow = null; moveBy = 0; ghostEl.hidden = true; drawClips(); drawWaves(); paintRange(range);
}
scroll.addEventListener("pointermove", ev => {
  if (!drag) return;
  if (ev.pointerType === "mouse" && !ev.buttons) { cancelDrag(ev); return; }  // the button was let go where the page did not see it
  const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
  if (!drag.moved && Math.hypot(dx, dy) < 4) return;
  drag.moved = true;
  const d = drag;
  if (d.kind === "seek") seek(timeAt(ev.clientX));
  else if (d.kind === "pan") { scroll.scrollLeft = d.sl - dx; scroll.scrollTop = d.st - dy; }
  else if (d.kind === "box") boxTo(ev);
  else if (d.kind === "moveAll") {
    moveBy = clamp(dx / pps, -Math.min(...d.items.map(x => x.at)), DUR - 0.2 - Math.max(...d.items.map(x => x.at)));
    for (const x of d.items) { const el = clipEls.get(x.id); if (el) el.style.left = `${lanePx(x.at + moveBy)}px`; }
    drawWaves();
  }
  else if (d.kind === "move") {
    const el = clipEls.get(d.id); d.newAt = clamp(d.at + dx / pps, 0, DUR - 0.2);
    if (el) el.style.left = `${lanePx(d.newAt)}px`;
    if (d.len) { trimShow = {id: d.id, a: d.newAt, b: d.newAt + d.len, by: d.newAt - d.at}; drawWaves(); }
  }
  else if (d.kind === "end") { const el = clipEls.get(d.id), v = byId.get(d.id); d.newUntil = Math.max(v.at + 0.3, d.until + dx / pps); el.style.width = `${Math.max(3, lanePx(d.newUntil - v.at) - 1)}px`; }
  else if (d.kind === "head" || d.kind === "tail") {  // how much is cut (back: how much of an earlier cut returns)
    const back = (d.kind === "head" ? d.head0 : d.tail0) / d.k;
    d.d = clamp((d.kind === "head" ? dx : -dx) / pps, -back, d.len - 0.15);
    trimShow = d.kind === "head" ? {id: d.id, a: d.at + d.d, b: d.at + d.len} : {id: d.id, a: d.at, b: d.at + d.len - d.d};
    const el = clipEls.get(d.id);
    if (el) { el.style.left = `${lanePx(trimShow.a)}px`; el.style.width = `${Math.max(3, lanePx(trimShow.b - trimShow.a) - 1)}px`; }
    drawWaves();
  }
  else if (d.kind === "add") {  // the new line as long as it is dragged, and no further than the character's next line
    if (!d.room) return;
    const t = timeAt(ev.clientX);
    d.a = clamp(Math.min(d.t, t), d.room[0], d.room[1]); d.b = clamp(Math.max(d.t, t), d.room[0], d.room[1]);
    if (ghostEl.parentNode !== d.lane) d.lane.appendChild(ghostEl);
    ghostEl.style.left = `${lanePx(d.a)}px`; ghostEl.style.width = `${Math.max(2, lanePx(d.b - d.a))}px`; ghostEl.hidden = false;
  }
  else if (d.kind !== "tap") { const t = timeAt(ev.clientX); d.a = Math.min(d.t, t); d.b = Math.max(d.t, t); paintRange([d.a, d.b]); }
});
function endDrag(ev) {
  const d = drag; drag = null;
  if (!d) return;
  if (scroll.hasPointerCapture(ev.pointerId)) scroll.releasePointerCapture(ev.pointerId);
  if (d.kind === "seek") { if (!d.moved) seek(d.t); }
  else if (d.kind === "pan") return;
  else if (d.kind === "box") {
    clearInterval(d.auto); boxEl.hidden = true; picks = d.picks0;
    if (d.moved) { pickLines([...d.hit]); return; }
    seek(d.t);                                                         // a click between the lines: the playhead goes there
    const gap = d.track === "dub" && gapAt(d.t);
    if (gap) setRange(gap[0], gap[1]);                                 // on a voice nobody dubs: that place is marked
  }
  else if (d.kind === "zoom") {  // a click comes closer (Alt: steps back), a drag fills the timeline with that stretch
    paintRange(range);
    if (d.moved && d.b - d.a >= 0.2) zoomSpan(d.a, d.b); else if (!d.moved) zoomTo(zoomGoal() * (d.alt || d.more ? 0.5 : 2), d.x);
  }
  else if (d.kind === "empty") { if (d.moved) setRange(d.a, d.b); else seek(d.t); }
  else if (d.kind === "range") {
    if (d.moved) setRange(d.a, d.b);
    else if (d.id) { const v = byId.get(d.id); select(v.id); setRange(v.at, v.until); }
    else { setRange(null); seek(d.t); }
  }
  else if (d.kind === "pick") {
    paintRange(range);
    if (d.moved) { const s = spanSample(d.a, d.b); if (s) takeVoice({spec: s, span: [s.start, s.end], label: say(T.fromSpan, {a: fmt(s.start), b: fmt(s.end)})}); return; }
    const own = d.track === "orig", v = d.id ? byId.get(d.id) : own ? lines.find(x => x.src && d.t >= x.start && d.t <= x.end) : null;
    if (!v) return;
    if (lent && !picking && !d.alt && !own) giveVoice(many() && picks.has(v.id) ? [...picks] : [v.id]);
    else takeVoice(own ? ownVoice(v) : voiceOf(v));
  }
  else if (d.kind === "add") {
    ghostEl.hidden = true;
    const spot = d.moved && d.room && d.b - d.a >= 0.3 ? [r2(d.a), r2(d.b)] : spotAt(d.t, d.who);
    if (!spot) { notice(say(T.addNoRoom, {name: (person(lineWho(d.who)) || {name: ""}).name}), true); return; }
    addLine(...spot, d.who);
    toolBefore = "select"; setTool("select");                          // the line stands: the next click picks, it adds no other
  }
  else if (d.kind === "tap") { if (d.more) togglePick(d.id); else select(d.id, true); }
  else if (!d.moved) {
    const now = Date.now(), twice = lastClick.id === d.id && now - lastClick.at < 400;
    lastClick = {id: d.id, at: now};
    if (d.more) togglePick(d.id);                                      // Shift or Ctrl and a click: one more line, or one less
    else if (d.onDub) { select(d.id, true); setTab("prop", "audio"); }  // picked by its sound: the sound is what is edited
    else if (twice) editText(d.id); else select(d.id, true);
  }
  else if (d.kind === "moveAll") {
    const by = moveBy, ids = d.items.map(x => x.id);
    moveBy = 0;
    if (Math.abs(by) < 0.01) { drawClips(); drawWaves(); return; }
    linesEdit(ids, (e, id) => {
      const x = d.items.find(q => q.id === id), at = r2(x.at + by), until = r2(at + (x.until - x.at));
      if (isAdded(id)) { e.start = at; e.end = until; } else { e.at = at; e.until = until; }
    });
    placeSoon(ids);
  }
  else if (d.kind === "head" || d.kind === "tail") {
    const v = byId.get(d.id);
    trimShow = null;
    if (Math.abs(d.d) < 0.01) { drawClips(); drawWaves(); return; }
    if (sel !== d.id) select(d.id);
    audioEdit(d.id, (a, e) => { if (d.kind === "tail") a.tail = d.tail0 + d.d * d.k; else headTo(v, a, e, d.head0 + d.d * d.k); });
  }
  else {
    const v = byId.get(d.id);
    trimShow = null;
    lineEdit(d.id, e => {
      if (d.kind === "move") { const len = v.until - v.at; e.at = r2(d.newAt); e.until = r2(d.newAt + len); }
      else { e.at = r2(v.at); e.until = r2(d.newUntil); }
      if (isAdded(v.id)) { e.start = e.at; e.end = e.until; delete e.at; delete e.until; }
    });
    placeSoon(d.id);
  }
}
scroll.addEventListener("pointerup", endDrag);
scroll.addEventListener("pointercancel", ev => {
  if (!drag || (!drag.moved && drag.kind !== "add")) { endDrag(ev); return; }
  cancelDrag(ev);
});
const dubAt = t => lines.find(v => hasDub(v) && t >= v.at - 0.02 && t <= v.at + v.clip.dur + 0.02) || null;
$("#cDub").addEventListener("pointermove", ev => {  // over a take: it can be picked and moved; at its edge, shortened
  if (drag || !ST) return;
  const t = timeAt(ev.clientX), v = tool === "select" ? dubAt(t) : null, edge = 6 / pps, gap = !v && tool !== "hand" && tool !== "zoom" && gapAt(t);
  ev.currentTarget.style.cursor = v ? (t - v.at <= edge || v.at + v.clip.dur - t <= edge ? "ew-resize" : "pointer") : gap && tool === "select" ? "pointer" : "";
  ev.currentTarget.title = gap ? T.gapTitle : "";
});
scroll.addEventListener("scroll", () => { closeMenu(); drawWaves(); }, {passive: true});
scroll.addEventListener("wheel", ev => {  // Ctrl or Alt and the wheel, a pinch on a trackpad: closer or further, at the pointer
  if (!ST || !(ev.ctrlKey || ev.metaKey || ev.altKey)) return;
  ev.preventDefault();
  const d = clamp(ev.deltaY * (ev.deltaMode === 1 ? 16 : ev.deltaMode === 2 ? 400 : 1), -240, 240);
  zoomTo(zoomGoal() * Math.exp(-d * (Math.abs(d) < 40 ? 0.01 : 0.0035)), ev.clientX);  // a pinch comes in small steps
}, {passive: false});
inner.addEventListener("click", ev => {  // the track heads: mute and solo while listening, open the character
  const ms = ev.target.closest("[data-ms]"), open = ev.target.closest("[data-open]");
  if (open) { castSel = open.dataset.open; setTab("proj", "cast"); return; }
  if (!ms) return;
  const row = ms.closest(".tl__row"), track = row.dataset.track, who = row.dataset.who;
  if (track) mon[track] = !mon[track];
  else { const bag = ms.dataset.ms === "m" ? mon.off : mon.solo; if (bag.has(who)) bag.delete(who); else bag.add(who); }
  for (const r of $$(".tl__row[data-track]")) { r.querySelector("[data-ms]").setAttribute("aria-pressed", mon[r.dataset.track]); r.classList.toggle("is-off", mon[r.dataset.track]); }
  for (const r of $$("#tlRows .tl__row")) {
    r.querySelector('[data-ms="m"]').setAttribute("aria-pressed", mon.off.has(r.dataset.who));
    r.querySelector('[data-ms="s"]').setAttribute("aria-pressed", mon.solo.has(r.dataset.who));
    r.classList.toggle("is-off", !audible(r.dataset.who));
  }
  stopClips(); applyMon();
});
const scrub = $("#cScrub");
let scrubbing = false;
const scrubTo = ev => { const b = scrub.getBoundingClientRect(); seek(clamp((ev.clientX - b.left) / b.width, 0, 1) * DUR); };
scrub.addEventListener("pointerdown", ev => { if (!ST) return; scrubbing = true; scrub.setPointerCapture(ev.pointerId); scrubTo(ev); });
scrub.addEventListener("pointermove", ev => { if (scrubbing) scrubTo(ev); });
scrub.addEventListener("pointerup", () => { scrubbing = false; reveal(M.currentTime); });
function reveal(t) { const x = lanePx(t) - scroll.scrollLeft, w = laneW(); if (x < 0 || x > w - 60) scroll.scrollLeft = Math.max(0, lanePx(t) - w * 0.3); }

// the menu under the right button: what can be done with the line, or with the marked stretch, right where it is
const menu = document.createElement("div");
menu.className = "menu"; menu.hidden = true; menu.setAttribute("role", "menu"); $("#app").appendChild(menu);
let menuItems = [];
function openMenu(x, y, items) {
  menuItems = items;
  menu.innerHTML = items.map((it, n) => it ? `<button type="button" role="menuitem" data-n="${n}"${it.off ? " disabled" : ""}${it.on ? ' class="is-on"' : ""}>${esc(it.label)}${it.key ? `<kbd>${esc(it.key)}</kbd>` : ""}</button>` : "<hr>").join("");
  menu.hidden = false;
  menu.style.left = `${Math.max(4, Math.min(x, innerWidth - menu.offsetWidth - 6))}px`; menu.style.top = `${Math.max(4, Math.min(y, innerHeight - menu.offsetHeight - 6))}px`;
}
function closeMenu() { menu.hidden = true; }
menu.addEventListener("click", ev => { const b = ev.target.closest("button"); if (!b) return; closeMenu(); menuItems[+b.dataset.n].run(); });
document.addEventListener("pointerdown", ev => { if (!menu.hidden && !menu.contains(ev.target)) closeMenu(); });
function lineMenu(v, t, x, y) {
  const mode = m => () => lineEdit(v.id, e => { if (m === (v.auto === "original" ? "original" : "dub")) delete e.mode; else e.mode = m; });
  const to = q => () => { setTab("prop", "line"); const el = $(q); if (el) el.focus(); };
  const dubbed = ["dub", "todo", "none"].includes(v.state), can = v.text && v.state !== "original" && v.state !== "mute";
  openMenu(x, y, [
    {label: T.playInPlace, key: "Enter", run: () => playLine(v, "dub")},
    {label: T.playOriginal, run: () => playRange(Math.max(0, v.start - 0.3), Math.min(DUR, v.end + 0.3), "orig")},
    null,
    {label: v.take ? T.voiceAgain : T.voice, off: !can, run: () => ask("voice", {lines: [v.id]})},
    {label: T.mnOtherVoice, run: to("#iVoiceOf")},
    {label: T.mnText, run: () => editText(v.id)},
    {label: T.mnAudio, off: !hasDub(v), run: () => setTab("prop", "audio")},
    ...(lent && lent.from !== v.id ? [{label: T.mnGiveVoice, run: () => giveVoice([v.id])}] : []),
    {label: T.mnTakeVoice, run: () => takeVoice(voiceOf(v))},
    {label: T.sTranslate, off: !v.src, run: () => redo(["translate"], {lines: [v.id]})},
    {label: T.sHear, run: () => redo(["hear"], {lines: [v.id]})},
    {label: T.sWho, off: !v.src, run: () => redo(["who"], {lines: [v.id]})},
    null,
    {label: `${T.inMix}: ${T.modeDub}`, on: dubbed, run: mode("dub")},
    {label: `${T.inMix}: ${T.modeOriginal}`, on: v.state === "original", run: mode("original")},
    {label: `${T.inMix}: ${T.modeMute}`, on: v.state === "mute", run: mode("mute")},
    null,
    {label: T.mnCut, off: t < v.at + 0.2 || t > v.until - 0.2, run: () => cutLine(v, t)},
    {label: T.markLine, run: () => setRange(v.at, v.until)},
    {label: T.dropLine, key: "Del", run: () => removeLines([v.id])},
  ]);
}
function stretchMenu(x, y) {
  const [a, b] = range, got = inRange(), part = {start: a, end: b}, none = !got.length;
  openMenu(x, y, [
    {label: T.playOriginal, run: () => playRange(a, b, "orig")},
    {label: T.playDub, run: () => playRange(a, b, "dub")},
    null,
    {label: T.sHear, run: () => redo(["hear"], part)},
    {label: T.sWho, off: none, run: () => redo(["who"], part)},
    {label: T.sTranslate, off: none, run: () => redo(["translate"], part)},
    {label: T.sVoice, off: none, run: () => redo(["voice"], part)},
    {label: T.sAll, run: () => redo(["hear", "translate", "voice"], part)},
    null,
    {label: T.addHere, run: () => addLine(a, b)},
    {label: T.clearRange, key: "X", run: () => setRange(null)},
  ]);
}
function groupMenu(x, y) {  // the lines picked together: the studio's steps for them alone
  const got = group(), ids = got.map(v => v.id), part = {lines: ids}, [a, b] = spanOf(got);
  openMenu(x, y, [
    {label: T.playOriginal, run: () => playRange(...spanOf(got, true), "orig")},
    {label: T.playDub, run: () => playRange(a, b, "dub")},
    null,
    {label: T.sHear, run: () => redo(["hear"], part)},
    {label: T.sWho, run: () => redo(["who"], part)},
    {label: T.sTranslate, run: () => redo(["translate"], part)},
    {label: T.sVoice, run: () => redo(["voice"], part)},
    {label: T.sAll, run: () => redo(["hear", "translate", "voice"], part)},
    ...(lent ? [null, {label: T.mnGiveVoice, run: () => giveVoice(ids)}] : []),
    null,
    {label: T.markPicked, run: () => setRange(a, b)},
    {label: T.removeLines, key: "Del", run: dropPicked},
    {label: T.clearPicks, key: "Esc", run: () => select(sel)},
  ]);
}
function placeMenu(t, who, x, y) {  // an empty place of a track: a voice the dub passed by can be added there
  const spot = spotAt(t, who), gap = gapAt(t), p = who && person(who);  // no spot: the character has a line of his own there
  const [a, b] = who && spot ? spot : gap ? [r2(Math.max(0, gap[0] - 0.1)), r2(Math.min(DUR, gap[1] + 0.1))] : [r2(Math.max(0, t - 0.2)), r2(Math.min(DUR, t + 2.3))];
  openMenu(x, y, [
    {label: T.playHere, run: () => playRange(a, b, "orig")},
    null,
    {label: p ? say(T.dubHereAs, {name: p.name}) : T.dubHere, off: !!who && !spot, run: () => dubHere(a, b, who)},
    {label: T.addEmpty, off: !spot, run: () => addLine(...spot, who)},
    {label: T.markHere, run: () => setRange(a, b)},
  ]);
}
scroll.addEventListener("contextmenu", ev => {
  if (!ST) return;
  const clip = ev.target.closest(".clip"), lane = ev.target.closest(".tl__lane"), row = ev.target.closest(".tl__row"), t = timeAt(ev.clientX);
  const v = clip ? byId.get(clip.dataset.id) : row && lane && row.dataset.track === "dub" ? dubAt(t) : null;
  if (v) { ev.preventDefault(); if (many() && picks.has(v.id)) groupMenu(ev.clientX, ev.clientY); else { select(v.id); lineMenu(v, t, ev.clientX, ev.clientY); } }
  else if (lane && range && t >= range[0] && t <= range[1]) { ev.preventDefault(); stretchMenu(ev.clientX, ev.clientY); }
  else if (lane && !row.classList.contains("tl__row--ruler")) { ev.preventDefault(); placeMenu(t, row.dataset.who || null, ev.clientX, ev.clientY); }
});

// ------------------------------------------------------------------ picking a line, a voice sample, cutting, adding
function select(id, andSeek) {
  sel = id; picks = new Set(id ? [id] : []);
  const v = byId.get(id);
  if (v && tabs.prop === "range") { tabs.prop = "line"; for (const b of $$("#propTabs button")) b.setAttribute("aria-selected", b.dataset.tab === "line"); }
  drawClips(); drawSource(true); drawProps(true); drawRows(); drawWaves(); drawRange();
  if (!v) return;
  const el = clipEls.get(id);
  if (el) {
    reveal(v.at);
    const row = el.closest(".tl__row"), top = row.offsetTop - scroll.scrollTop;
    if (top < 100 || top > scroll.clientHeight - 40) scroll.scrollTop = Math.max(0, row.offsetTop - 130);
  }
  const item = $(`#rows .row3[data-id="${CSS.escape(id)}"]`);
  if (item) { const box = $("#paneLines"), y = item.getBoundingClientRect().top - box.getBoundingClientRect().top; if (y < 70 || y > box.clientHeight - 70) box.scrollTop = Math.max(0, box.scrollTop + y - 110); }
  if (andSeek && !playing) seek(v.at);
}
function pickLines(ids, lead) {  // several lines picked together; the panels show `lead`, else the one they showed, else the first
  picks = new Set(ids.filter(i => byId.has(i)));
  sel = lead && picks.has(lead) ? lead : sel && picks.has(sel) ? sel : picks.size ? lines.find(v => picks.has(v.id)).id : null;
  if (picks.size && tabs.prop === "range") { tabs.prop = "line"; for (const b of $$("#propTabs button")) b.setAttribute("aria-selected", b.dataset.tab === "line"); }
  drawClips(); drawSource(true); drawProps(true); drawRows(); drawWaves(); drawRange();
}
function togglePick(id) { const next = new Set(picks); if (next.has(id)) next.delete(id); else next.add(id); pickLines([...next], next.has(id) ? id : null); }
function spanOf(got, original) {  // from the first of these lines to the end of the last: of their dub, or of their original words
  return original ? [Math.max(0, Math.min(...got.map(v => v.start)) - 0.3), Math.min(DUR, Math.max(...got.map(v => v.end)) + 0.3)]
    : [Math.max(0, Math.min(...got.map(v => v.at)) - 0.3), Math.min(DUR, Math.max(...got.map(v => v.at + clipLen(v))) + 0.3)];
}
function editText(id) {  // the line's words, open for writing: a double click, the text tool, the line's menu
  if (sel !== id) select(id, true);
  setTab("prop", "line");
  const box = $("#iText");
  if (box) { box.focus(); box.setSelectionRange(box.value.length, box.value.length); }
}
function step(d) {
  if (!lines.length) return;
  let i = sel ? lines.findIndex(v => v.id === sel) + d : lines.findIndex(v => v.at >= M.currentTime - 0.05);
  if (i < 0) i = d > 0 ? 0 : lines.length - 1;
  select(lines[clamp(i, 0, lines.length - 1)].id, true);
}
let toolBefore = "select";
function startPicking(target) {  // the next click on the timeline is the voice sample of this line or character
  picking = target;
  if (target) { if (tool !== "pick") toolBefore = tool; setTool("pick"); } else if (tool === "pick") setTool(toolBefore);
  drawRange(); drawSource(); drawProps(); drawCast();
}
// The voice picker. Free: the first click takes the voice a line is dubbed with, the next clicks dub other lines
// with it, at once. For a line, the picked lines or a character that asked for a voice (the button in their panel):
// the click gives it that voice and the tool goes back.
function takeVoice(got) {
  if (!got) { notice(T.heldNone, true); return; }
  if (got.made) { notice(T.heldMade, true); return; }
  if (picking) {
    const to = picking;
    picking = null; setTool(toolBefore === "pick" ? "select" : toolBefore);
    if (to.who) change(ed => { for (const l of (person(to.who) || {labels: [to.who]}).labels) delete ed.characters[l]; ed.characters[to.who] = {sample: got.spec}; });
    else { linesEdit(to.lines || [to.line], e => { e.sample = got.spec; }); setTab("src", "sample"); }
    return;
  }
  lent = got;
  drawRange(); drawProps(); drawSource();
}
function giveVoice(ids) {  // these lines are cloned from the voice taken, and voiced with it at once
  if (!lent) return;
  const to = ids.filter(i => byId.has(i) && i !== lent.from);
  if (!to.length) { notice(T.heldSelf); return; }
  linesEdit(to, e => { e.sample = lent.spec; });
  const can = to.filter(i => { const v = byId.get(i); return v.text && v.state !== "original" && v.state !== "mute"; });
  if (can.length) ask("voice", {lines: can}); else notice(T.heldNoWords, true);
}
// how a line of the original sounds against its character's calm voice: a clone is as high as its sample
const mannerOf = id => { const x = id && byId.get(id); return x && x.manner ? {manner: x.manner, words: say(T[{calm: "vCalm", raised: "vRaised", shout: "vShout"}[x.manner]], {hz: Math.round(x.hz)})} : {}; };
function sampleAs(key) {  // a sample the studio keeps, as a clip a line can be cloned from (null: a made voice has no clip)
  const s = key && (ST.samples || {})[key];
  if (!s) return null;
  const line = s.line && byId.get(s.line);
  const spec = line ? {line: s.line} : s.start != null ? {start: r2(s.start), end: r2(s.end), text: s.text || ""} : null;
  return spec && {spec, file: s.file, span: s.start != null ? [s.start, s.end] : line ? [line.start, line.end] : null, ...(line && s.kind !== "dubbed" ? mannerOf(s.line) : {})};
}
// The voice a line is dubbed with: the clip the take that sounds now was cloned from - whatever was chosen for the
// line since and is not voiced yet, and whoever says the line now (a take made before the line went to another
// character is the first one's voice); a line with no take: the clip it would be cloned from.
function voiceOf(v) {
  const p = person(v.who), main = p && p.samples && p.samples[0];
  const key = v.take && v.take.sample ? v.take.sample : v.sample ? null : main;
  if (key && ((ST.samples || {})[key] || {}).kind === "made") return {made: true};
  const got = (key && sampleAs(key)) || (v.sample ? {spec: v.sample} : null) || (v.src && v.end - v.start >= 0.5 ? {spec: {line: v.id}} : null);
  return got && voiceAs(got, v.id, p ? p.name : v.who);
}
function ownVoice(v) {  // a line as it sounds in the original
  if (v.end - v.start < 0.5) { notice(T.sampleLen, true); return null; }
  return voiceAs({spec: {line: v.id}}, null, (person(v.who) || {name: v.who}).name);
}
function voiceAs(got, from, name) {  // named by whose line the clip is: it may not be the character of the line it was taken from
  const of = got.spec.line && byId.get(got.spec.line), span = got.span || (of ? [of.start, of.end] : [got.spec.start, got.spec.end]);
  const words = got.words || mannerOf(got.spec.line).words, whose = of && person(of.who);
  return {spec: got.spec, span, file: got.file, from, label: [whose ? whose.name : name, words, fmt(span[0])].filter(Boolean).join(" · ")};
}
function spanSample(a, b) {  // a stretch of the original as a voice sample: its words are those of the lines in it
  if (b - a < 0.5) { notice(T.sampleLen, true); return null; }
  b = Math.min(b, a + 30);
  const said = lines.filter(v => v.src && v.start < b && v.end > a).map(v => v.src).join(" ");
  return {start: r2(a), end: r2(b), text: said};
}
function sampleWords(key, spec) {  // what a voice sample is, in words: its kind and where it is in the film
  const s = key ? (ST.samples || {})[key] : null;
  const where = x => x && x.start != null ? say(T.fromSpan, {a: fmt(x.start), b: fmt(x.end)}) : "";
  if (spec) {
    const of = spec.line && byId.get(spec.line);
    return {what: T.kPicked, where: of ? say(T.fromSpan, {a: fmt(of.start), b: fmt(of.end)}) : where(spec), text: of ? of.src : spec.text, span: of ? [of.start, of.end] : spec.start != null ? [spec.start, spec.end] : null};
  }
  if (!s) return {what: T.kNone, where: "", text: ""};
  const kind = {mid: T.kMid, spare: T.kSpare, high: T.kHigh, low: T.kLow, picked: T.kPicked, dubbed: T.kDubbed, made: T.kMade, own: T.kOwn}[s.kind] || s.kind;
  return {what: kind, where: s.kind === "dubbed" && s.line ? say(T.fromDub, {a: fmt((byId.get(s.line) || {}).at)}) : where(s), text: s.text, file: s.file,
          span: s.start != null ? [s.start, s.end] : null};
}
function voiceChoices(v, many) {  // the voices a line can be cloned from: its own character's first, the calm ones before the shouts
  const p = person(v.who), out = [], how = mannerOf, of = sampleAs;  // many: for lines picked together ("mixed": of several characters)
  const mine = many === "mixed" ? [] : ((p && p.samples) || []).map(key => ({key, ...(of(key) || {})}));
  const cast = (edits.characters[v.label] || {}).sample, castLine = cast && cast.line && byId.get(cast.line);
  const own = many === "mixed" ? {}
    : cast ? {span: castLine ? [castLine.start, castLine.end] : cast.start != null ? [cast.start, cast.end] : null, ...how(cast.line)}  // chosen for the character by hand
    : mine[0] || of(v.take && v.take.sample) || {};
  out.push({group: T.vHers, label: T.vAuto, spec: null, file: own.file, span: own.span, manner: own.manner});
  const hers = [];
  for (const m of mine) if (m.spec) { const w = sampleWords(m.key); hers.push({label: m.words ? `${m.words} · ${fmt(m.span[0])} · ${w.what}` : `${w.what}${w.where ? `, ${w.where}` : ""}`, ...m}); }
  const calm = many !== "mixed" && p && p.calmLine && byId.get(p.calmLine);  // the character's calm line, when no sample of his is it
  if (calm && !hers.some(o => o.spec.line === calm.id)) hers.push({label: `${how(calm.id).words || T.vCalmLine} · ${fmt(calm.start)}`, spec: {line: calm.id}, span: [calm.start, calm.end], ...how(calm.id)});
  if (!many && v.src && v.end - v.start >= 0.5 && !hers.some(o => o.spec.line === v.id)) hers.push({label: `${T.vThisLine}${how(v.id).words ? ` · ${how(v.id).words}` : ""}`, spec: {line: v.id}, span: [v.start, v.end], ...how(v.id)});
  const rank = {calm: 0, raised: 1, shout: 2};
  hers.sort((x, y) => (rank[x.manner] ?? 1) - (rank[y.manner] ?? 1));     // within one manner: the studio's order
  for (const o of hers) out.push({group: T.vHers, ...o});
  for (const q of people) { const o = (many === "mixed" || q.id !== v.who) && of((q.samples || [])[0]); if (o) out.push({group: T.vOthers, ...o, label: `${q.name}${o.words ? ` · ${o.words}` : ""}`}); }
  if (lent && !out.some(o => o.spec && sameSample(o.spec, lent.spec))) out.push({group: T.vTaken, label: lent.label, spec: lent.spec, span: lent.span, file: lent.file});
  if (many) return [out, -1];
  let at = v.e.sample ? out.findIndex(o => o.spec && sameSample(o.spec, v.e.sample)) : 0;
  if (at < 0) { const w = sampleWords(null, v.e.sample), of2 = v.e.sample.line && byId.get(v.e.sample.line), name = of2 && (person(of2.who) || {}).name;
    out.push({group: T.vPicked, label: [name, how(v.e.sample.line).words, w.where || w.what].filter(Boolean).join(" · "), spec: v.e.sample, span: w.span, ...how(v.e.sample.line)}); at = out.length - 1; }
  return [out, at];
}
function hearChoice(o) { if (!o) return; if (o.file) solo(o.file); else if (o.span) playRange(o.span[0], o.span[1], "orig"); }
function splitAt(v, mid, words, src) {  // one line as two: the first keeps the start, the second the end
  const id = nextId("N");
  change(ed => {
    if (v.id in ed.added) delete ed.added[v.id]; else ed.lines[v.id] = {...(ed.lines[v.id] || {}), mode: "mute", hidden: true};
    ed.added[id(1)] = {start: r2(v.at), end: r2(mid), speaker: v.label, text: words[0], text_src: src[0]};
    ed.added[id(2)] = {start: r2(mid), end: r2(v.until), speaker: v.label, text: words[1], text_src: src[1]};
  });
  select(id(1));
}
function splitLine(v, caret) {  // at the cursor in the translation: two people's sentences in one line
  const text = v.text, cut = clamp(caret || 0, 0, text.length), a = text.slice(0, cut).trim(), b = text.slice(cut).trim();
  if (!a || !b) { notice(T.splitHint, true); return; }
  splitAt(v, v.at + (v.until - v.at) * a.length / (a.length + b.length), [a, b], [v.src, ""]);
}
function cutLine(v, t) {  // the razor: at this moment, the words shared out by where the cut falls
  if (t < v.at + 0.2 || t > v.until - 0.2) { notice(T.cutHint, true); return; }
  const share = (t - v.at) / (v.until - v.at);
  const halves = s => { const w = (s || "").trim().split(/\s+/).filter(Boolean); if (w.length < 2) return [w.join(" "), ""]; const k = clamp(Math.round(w.length * share), 1, w.length - 1); return [w.slice(0, k).join(" "), w.slice(k).join(" ")]; };
  splitAt(v, t, halves(v.text), halves(v.src));
}
function addLine(a, b, who, quiet) {
  a = a ?? (range ? range[0] : M.currentTime); b = b ?? (range && a === range[0] ? range[1] : Math.min(DUR, a + 2.5));
  const id = nextId("N")(1), label = who || (sel && byId.get(sel) ? byId.get(sel).label : people[0].id);
  change(ed => { ed.added[id] = {start: r2(a), end: r2(Math.max(a + 0.3, b)), speaker: label, text: ""}; });
  select(id); setTab("prop", "line");
  const el = clipEls.get(id); if (el && !quiet) el.focus({preventScroll: true});  // on the timeline still: Delete takes it away, Space plays
  return id;
}
const lineWho = who => who || (sel && byId.get(sel) ? byId.get(sel).who : (people[0] || {}).id);  // whose a new line is
function roomAt(t, who) {  // the free time around a moment of a character's track: a new line never lies over another of his
  const mine = lines.filter(v => v.who === lineWho(who));
  if (mine.some(v => t >= v.at && t <= v.at + clipLen(v))) return null;
  const lo = Math.max(0, ...mine.filter(v => v.at <= t).map(v => v.at + clipLen(v) + 0.05));
  const hi = Math.min(DUR, ...mine.filter(v => v.at > t).map(v => v.at - 0.05));
  return hi - lo >= 0.3 ? [lo, hi] : null;
}
function spotAt(t, who) {  // where a new line at this moment stands: the voice nobody dubs there, else 2.5 s; nowhere when the character speaks
  const room = roomAt(t, who), gap = gapAt(t);
  if (!room) return null;
  const a = clamp(gap ? gap[0] - 0.1 : t - 0.2, room[0], room[1] - 0.3);
  return [r2(a), r2(clamp(gap ? gap[1] + 0.1 : a + 2.5, a + 0.3, room[1]))];
}
function dubHere(a, b, who) {  // a place the dub passed by: its words are heard, translated and voiced
  if (b - a > HEAR_MOST) { notice(say(T.hearTooLong, {s: Math.round(b - a), n: HEAR_MOST / 60}), true); return; }
  if (who) redo(["hear", "translate", "voice"], {lines: [addLine(a, b, who, true)]});   // on a character's track: his line
  else redo(["hear", "translate", "voice"], {start: r2(a), end: r2(b)});              // elsewhere the studio finds who speaks
}

// the studio's steps for a stretch or for lines: recognise, find who speaks, translate, voice
const inRange = () => range ? lines.filter(v => inSpan(v, range[0], range[1])) : [];
const HEAR_MOST = 600;                           // s of sound recognised again at once (the server's own limit)
function redo(steps, part) {
  if (steps.includes("hear") && part.lines) {    // lines are heard by themselves, a quarter of a second around each
    const s = part.lines.map(i => byId.get(i)).filter(Boolean).reduce((sum, v) => sum + v.end - v.start + 0.5, 0);
    if (s > HEAR_MOST) { notice(say(T.hearTooLong, {s: Math.round(s), n: HEAR_MOST / 60}), true); return; }
  }
  if (steps.includes("translate")) {
    const own = (part.lines ? part.lines.map(i => byId.get(i)).filter(Boolean) : inRange()).filter(v => (v.e.text || "").trim()).length;
    if (own && !confirm(say(T.askTranslate, {n: own}))) return;
  }
  ask("redo", {steps, ...part});
}

// ------------------------------------------------------------------ the top bar, the status, the gate
function counts() { return {stale: lines.filter(v => v.stale || v.state === "todo").length, work: lines.filter(needsWork).length}; }
function drawHead() {
  if (!ED) return;
  const run = (ED.queue || []).find(q => q.running), waiting = (ED.queue || []).length - (run ? 1 : 0), st = $("#status");
  const name = q => q.action === "redo" ? (q.steps || []).map(s => T[`st_${s}`] || s).join(", ") : ({prepare: T.aPrepare, voice: T.aVoice, place: T.aPlace, take: T.aTake, build: T.aBuild}[q.action] || q.action);
  let text = "", cls = "";
  if (flash && Date.now() < flash.until) { text = flash.text; cls = flash.bad ? "is-error" : ""; }
  else if (ED.error) { text = ED.error.split("\n").pop(); cls = "is-error"; st.title = ED.error; }
  else if (run) {  // how far the voicing is: the script counts the lines it has done ("@@done 2/6")
    const done = [...(ED.progress || "").matchAll(/@@done (\d+)\/(\d+)/g)].pop();
    const lent = (ED.progress || "").trim().split("\n").pop();  // "waiting for 10 GB of GPU memory - in use by ..."
    text = `${name(run)}${done ? `: ${done[1]} ${T.of} ${done[2]}` : run.lines ? ` (${run.lines.length})` : ""}${/^waiting for /.test(lent) ? `: ${lent}` : ""}`; cls = "is-busy";
    if (waiting > 0) text += `, ${T.waiting.toLowerCase()}: ${waiting}`;
  }
  else if (waiting > 0) { text = `${T.waiting}: ${name(ED.queue[0])}`; cls = "is-busy"; }
  if (!ED.error) st.removeAttribute("title");
  st.className = cls; st.textContent = text;
  $("#saved").textContent = saving || JSON.stringify(edits) !== savedBody ? T.saving : undoStack.length || revision ? T.saved : "";
  $("#bUndo").disabled = !undoStack.length; $("#bRedo").disabled = !redoStack.length;
  if (!ST) return;
  const c = counts(), building = (ED.queue || []).some(q => q.action === "build");
  $("#bVoiceAll").disabled = !c.stale; $("#bVoiceAll").textContent = c.stale ? `${T.voiceChanged} (${c.stale})` : T.voiceChanged;
  $("#bBuild").disabled = building || !ED.dirty; $("#bBuild").setAttribute("aria-busy", building);
  $("#buildNote").textContent = building ? T.building : ED.dirty ? T.notInVideo : T.inVideo;
  const size = n => n > 1e9 ? `${(n / 1e9).toFixed(2)} GB` : n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} kB`;
  $("#outs").innerHTML = (ED.outputs || []).map(o => `<li><a href="${esc(o.url)}${o.url.includes("?") ? "&" : "?"}v=${ED.version}" download><span>${esc(o.name)}</span><span>${size(o.size || 0)}</span></a></li>`).join("");
  const tab = $("#tabNotes"); tab.innerHTML = `${esc(T.toCheck)}${c.work ? `<b>${c.work}</b>` : ""}`;
}
function drawGate() {
  const g = $("#gate"), failed = ED.state === "failed";
  $("#work").hidden = true; g.hidden = false;
  g.innerHTML = failed
    ? `<p class="gate__head">${esc(T.gateFailed)}</p><p class="gate__line">${esc(ED.error || "")}</p><button class="btn2 btn2--main" id="bRetry" type="button">${esc(T.retry)}</button>`
    : `<p class="gate__head">${esc(T.gateHead)}</p><p class="gate__line">${esc(T.gateLine)}</p>${ED.progress ? `<pre class="log">${esc(ED.progress)}</pre>` : ""}<div class="skel" aria-hidden="true"><span></span><span></span><span></span></div>`;
  const b = $("#bRetry"); if (b) b.onclick = () => api("prepare/", {method: "POST", json: {}}).then(onEditor).catch(e => notice(e.message, true));
}
function marks(v) {
  const m = [];
  if (busyLines().has(v.id)) m.push(["new", T.mBusy]);
  if (v.state === "none") m.push(["new", v.src ? T.mNoText : T.mNone]);
  else if (v.state === "todo") m.push(["new", T.mTodo]); else if (v.stale) m.push(["new", T.mStale]);
  if (v.unclear) m.push(["bad", T.mUnclear]);
  if (v.take && v.take.again_error) m.push(["bad", T.mAgainFailed]);
  if (v.state === "original") m.push(["quiet", v.why === "song" ? T.mSong : T.mOriginal]);
  if (v.state === "mute") m.push(["quiet", T.mMute]);
  for (const f of v.flags || []) if (T[`f_${f}`]) m.push(["quiet", T[`f_${f}`]]);
  if (Object.keys(v.e).length && !(v.flags || []).includes("added")) m.push(["", T.mEdited]);
  return m.map(([k, t]) => `<span class="mark${k ? ` mark--${k}` : ""}">${esc(t)}</span>`).join("");
}
const whoHtml = v => { const p = person(v.who); return `<span class="who2 lab-${v.col}"><i></i>${esc(p ? p.name : v.who)}</span>`; };
const none = (head, hint, more = "") => `<div class="none2"><p>${esc(head)}</p>${hint ? `<p class="said--sm">${esc(hint)}</p>` : ""}${more}</div>`;
// a panel is not drawn again under the cursor of someone typing in it: it is drawn when the cursor leaves
function typingIn(box) { const a = document.activeElement; return !!a && box.contains(a) && (a.tagName === "TEXTAREA" || (a.tagName === "INPUT" && /^(text|number|search)$/.test(a.type))); }
function keep(box, force, draw) {
  if (!force && typingIn(box)) { box.dataset.stale = "1"; return true; }
  delete box.dataset.stale;
  if (!box.dataset.wired) { box.dataset.wired = "1"; box.addEventListener("focusout", () => setTimeout(() => { if (box.dataset.stale && !box.contains(document.activeElement)) draw(true); }, 250)); }
  return false;
}

// ------------------------------------------------------------------ the source panel: the original of the picked line
function drawSource(force) {
  const box = $("#srcBody"), v = sel && byId.get(sel);
  if (!ST || keep(box, force, drawSource)) return;
  if (!v) { box.innerHTML = none(T.noLine, T.noLineSrc); return; }
  const added = isAdded(v.id), on = (q, ev, f) => { const el = $(q, box); if (el) el.addEventListener(ev, f); };
  if (tabs.src === "orig") {
    box.innerHTML = `
      <div class="head2"><span class="when">${fmt(v.start)} – ${fmt(v.end)}</span>${whoHtml(v)}</div>
      <canvas class="wave2" id="sWave" title="${esc(T.playOriginal)}"></canvas>
      <div class="f"><label for="sSrc">${esc(T.original)} (${esc(CFG.src_lang)})</label>
        <textarea class="in in--src" id="sSrc" name="src" spellcheck="false">${esc(v.src)}</textarea></div>
      <div class="row2"><button class="btn2" id="sPlay" type="button">${esc(T.playOriginal)}</button>
        ${!added && v.src !== v.src0 ? `<button class="btn2" id="sBack" type="button">${esc(T.srcBack)}</button>` : ""}</div>
      <div class="sec"><h2 class="sec__h">${esc(T.stepsLine)}</h2><div class="row2">
        <button class="btn2" id="sHear" type="button">${esc(T.sHear)}</button>
        <button class="btn2" id="sWho" type="button">${esc(T.sWho)}</button>
        <button class="btn2" id="sTr" type="button"${v.src ? "" : " disabled"}>${esc(T.sTranslate)}</button></div></div>`;
    on("#sSrc", "input", ev => lineEdit(v.id, e => {
      const t = ev.target.value;
      if (added) e.text_src = t; else if (!t.trim() || t.trim() === v.src0) delete e.src; else e.src = t;
    }, {key: `src:${v.id}`, light: v.id}));
    const playIt = () => playRange(Math.max(0, v.start - 0.3), Math.min(DUR, v.end + 0.3), "orig");
    on("#sPlay", "click", playIt); on("#sWave", "click", playIt);
    on("#sBack", "click", () => lineEdit(v.id, e => { delete e.src; }));
    on("#sHear", "click", () => redo(["hear"], {lines: [v.id]}));
    on("#sWho", "click", () => redo(["who"], {lines: [v.id]}));
    on("#sTr", "click", () => redo(["translate"], {lines: [v.id]}));
    const c = $("#sWave", box);
    if (c && peaks) { const [g, w, h] = fit(c, 56), per = ST.peaks.per_s, a = Math.floor(v.start * per), b = Math.ceil(v.end * per); g.fillStyle = LAB[v.col];
      for (let x = 0; x < w; x++) { const i = a + Math.floor(x / w * (b - a)), j = Math.max(i + 1, a + Math.floor((x + 1) / w * (b - a))); let top = 0; for (let k = i; k < j && k < peaks.length; k++) if (peaks[k] > top) top = peaks[k]; if (top) { const y = top / 255 * (h - 8); g.fillRect(x, (h - y) / 2, 1, Math.max(1, y)); } } }
  } else if (tabs.src === "sample") {
    const sw = sampleWords(v.take && !v.sample ? v.take.sample : null, v.sample);
    // every character's voice, to hear one after another and give to this line (or to the lines picked together)
    const cast = people.map(q => ({q, kept: (ST.samples || {})[(q.samples || [])[0]], o: sampleAs((q.samples || [])[0])})).filter(x => x.kept);
    box.innerHTML = `
      <div class="head2">${whoHtml(v)}<span class="mark mark--quiet">${esc(T.voiceFrom)}</span></div>
      <p class="said">${esc(sw.what)}${sw.where ? `, ${esc(sw.where)}` : ""}</p>
      ${sw.text ? `<p class="said said--sm">${esc(sw.text)}</p>` : ""}
      <div class="row2">${sw.file || sw.span ? `<button class="btn2" id="sHearS" type="button">${esc(T.hearSample)}</button>` : ""}
        <button class="btn2" id="sPick" type="button" aria-pressed="${!!(picking && picking.line === v.id)}">${esc(T.pickSample)}</button>
        ${range ? `<button class="btn2" id="sRange" type="button">${esc(T.fromMarked)}</button>` : ""}
        ${v.e.sample ? `<button class="btn2" id="sOwn" type="button">${esc(T.ownSample)}</button>` : ""}</div>
      <p class="said said--sm">${esc(T.sampleHint)}</p>
      <div class="sec"><h2 class="sec__h">${esc(many() ? say(T.voicesFor, {n: picks.size}) : T.voicesAll)}</h2>
        <ul class="takes voices">${cast.map(({q, o, kept}, n) => `<li class="lab-${q.col}"><span class="who2"><i></i>${esc(q.name)}</span>
          <span class="takes__heard">${esc(o && o.words ? o.words : kept.kind === "made" ? T.kMade : "")}</span>
          <span class="row2"><button class="btn2" data-vh="${n}" type="button">${esc(T.hear)}</button><button class="btn2" data-vu="${n}" type="button"${o ? "" : ` disabled title="${esc(T.heldMade)}"`}>${esc(T.useVoice)}</button></span></li>`).join("")}</ul></div>`;
    on("#sHearS", "click", () => sw.file ? solo(sw.file) : playRange(sw.span[0], sw.span[1], "orig"));
    on("#sPick", "click", () => startPicking(picking && picking.line === v.id ? null : {line: v.id}));
    on("#sRange", "click", () => { const s = spanSample(range[0], range[1]); if (s) lineEdit(v.id, e => { e.sample = s; }); });
    on("#sOwn", "click", () => lineEdit(v.id, e => { delete e.sample; }));
    for (const b of $$("[data-vh]", box)) b.onclick = () => { const {o, kept} = cast[+b.dataset.vh]; if (kept.file) solo(kept.file); else if (o && o.span) playRange(o.span[0], o.span[1], "orig"); };
    for (const b of $$("[data-vu]", box)) b.onclick = () => {  // a character's own lines go back to the studio's choice of his sample
      const {q, o} = cast[+b.dataset.vu];
      linesEdit(many() ? [...picks] : [v.id], (e, id) => { if (byId.get(id).who === q.id) delete e.sample; else e.sample = o.spec; });
    };
  } else if (tabs.src === "takes") {
    const versions = v.versions || [];
    box.innerHTML = versions.length ? `<ul class="takes">${versions.map(x => `<li class="${v.take && x.n === v.take.n ? "is-on" : ""}">
        <span class="takes__n">${esc(say(T.takeN, {n: x.n}))}</span><span class="takes__heard" title="${esc(x.heard || "")}">${esc(x.text || x.heard || "")}</span>
        <span class="row2"><button class="btn2" data-hear="${esc(x.file || "")}" type="button">${esc(T.hear)}</button>${v.take && x.n === v.take.n ? "" : `<button class="btn2" data-use="${x.n}" type="button">${esc(T.useTake)}</button>`}</span></li>`).join("")}</ul>`
      : none(T.noTakes, T.noTakesHint);
    if (v.take && v.take.heard && v.take.unclear) box.insertAdjacentHTML("beforeend", `<div class="sec"><h2 class="sec__h">${esc(T.heard)}</h2><p class="said said--sm">${esc(v.take.heard)}</p></div>`);
    for (const b of $$("[data-hear]", box)) b.onclick = () => b.dataset.hear && solo(b.dataset.hear);
    for (const b of $$("[data-use]", box)) b.onclick = () => {  // the line becomes what that take was made from
      const x = versions.find(t => t.n === +b.dataset.use), was = x.recipe || {text: v.base, speaker: v.label0, sample: null, pitch: 1};
      lineEdit(v.id, e => {
        if (added || (was.text && was.text !== v.base)) e.text = was.text; else delete e.text;
        if (was.speaker && was.speaker !== v.label0) e.speaker = was.speaker; else if (!added) delete e.speaker;
        if (was.sample && !sameSample(was.sample, (edits.characters[was.speaker] || {}).sample)) e.sample = was.sample; else delete e.sample;
        if (was.pitch && Math.abs(was.pitch - 1) > 0.002) e.pitch = was.pitch; else delete e.pitch;
      });
      ask("take", {line: v.id, n: x.n});
    };
  } else {
    const k = v.take || {}, c = v.clip || {}, row = (name, value) => value == null || value === "" ? "" : `<dt>${esc(name)}</dt><dd>${esc(value)}</dd>`;
    box.innerHTML = `<dl class="meta">
      ${row(T.dLine, v.id)}${row(T.dWords, `${fmt(v.start, 2)} – ${fmt(v.end, 2)}`)}${row(T.dDub, `${fmt(v.at, 2)} – ${fmt(v.until, 2)}`)}
      ${row(T.dPitch, v.hz ? `${Math.round(v.hz)} ${T.hz}` : "")}${row(T.dTake, k.n)}${row(T.dHeard, k.heard)}
      ${row(T.dCer, k.cer != null ? `${Math.round(k.cer * 100)} %` : "")}${row(T.dSim, k.sim != null ? k.sim.toFixed(2) : "")}
      ${row(T.dLength, c.dur ? `${c.dur.toFixed(2)} ${T.sec}` : "")}${row(T.dSpeed, c.speed && c.speed !== 1 ? `× ${c.speed}` : "")}
      ${row(T.dCut, c.cut_s ? `${c.cut_s} ${T.sec}` : "")}${row(T.dGain, c.gain_db != null ? `${c.gain_db > 0 ? "+" : ""}${c.gain_db} ${T.db}` : "")}
      ${row(T.dSample, k.ref)}</dl>`;
  }
}

// ------------------------------------------------------------------ the properties: the dub of the picked line, the stretch
function drawProps(force) {
  const box = $("#propBody");
  if (!ST || keep(box, force, drawProps)) return;
  if (tabs.prop === "range") { drawStretch(box); return; }
  if (tabs.prop === "audio") { drawAudio(box); return; }
  if (many()) { drawGroup(box); return; }
  const v = sel && byId.get(sel);
  if (!v) { box.innerHTML = none(T.noLineProps, T.noLineHint); return; }
  const added = isAdded(v.id), st = x => Math.round(12 * Math.log2(x) * 10) / 10;
  const can = v.text && v.state !== "original" && v.state !== "mute";
  const wordless = !v.text.trim() && v.state !== "original" && v.state !== "mute";   // a line the dub passed by, just added
  const [voices, voiceAt] = voiceChoices(v), groups = [...new Set(voices.map(o => o.group))];
  box.innerHTML = `
    <div class="head2"><span class="when">${fmt(v.at)} – ${fmt(v.until)}</span><div class="marks" id="iMarks">${marks(v)}</div></div>
    <div class="prop prop--2"><label for="iWho">${esc(T.says)}</label><select class="in" id="iWho" name="who">${people.map(p => `<option value="${esc(p.id)}"${p.id === v.who ? " selected" : ""}>${esc(p.name)}${p.gender ? ` (${esc(T[p.gender] || p.gender)})` : ""}</option>`).join("")}</select></div>
    <div class="prop prop--v"><label for="iVoiceOf">${esc(T.voiceFrom)}</label><select class="in" id="iVoiceOf" name="voice">${groups.map(g => `<optgroup label="${esc(g)}">${voices.map((o, n) => o.group === g ? `<option value="${n}"${n === voiceAt ? " selected" : ""}>${esc(o.label)}</option>` : "").join("")}</optgroup>`).join("")}</select>
      <span class="row2"><button class="tb" id="iHearV" type="button" title="${esc(T.hearChosen)}">${ICON.play}<span class="visually-hidden">${esc(T.hearChosen)}</span></button>
        <button class="tb" id="iPickV" type="button" aria-pressed="${!!(picking && picking.line === v.id)}" title="${esc(T.pickSample)}">${ICON.pick}<span class="visually-hidden">${esc(T.pickSample)}</span></button></span></div>
    ${voices[voiceAt].manner === "shout" ? `<p class="said said--sm mark--new" id="iShout">${esc(voiceAt ? T.vShoutNote : T.vShoutAuto)}</p>` : ""}
    ${lent && lent.from !== v.id ? `<div class="row2"><button class="btn2" id="iGive" type="button">${esc(say(T.giveVoice, {voice: lent.label}))}</button><button class="btn2" id="iDropV" type="button">${esc(T.heldDrop)}</button></div>` : ""}
    ${wordless ? `<div class="sec" id="iAutoBox"><p class="said said--sm">${esc(v.src ? T.autoNoText : T.autoNoWords)}</p>
      <div class="row2"><button class="btn2 btn2--main" id="iAuto" type="button">${esc(v.src ? T.autoTranslate : T.autoHear)}</button></div></div>` : ""}
    <div class="f"><label for="iText">${esc(T.translation)} (${esc(CFG.lang)})</label><textarea class="in" id="iText" name="text" spellcheck="true">${esc(v.text)}</textarea></div>
    <div class="row2"><button class="btn2${wordless ? "" : " btn2--main"}" id="iVoice" type="button"${can ? "" : " disabled"}>${esc(v.take ? T.voiceAgain : T.voice)}</button>
      <button class="btn2" id="iPlay" type="button">${esc(T.playInPlace)}</button>
      <button class="btn2" id="iTr" type="button"${v.src ? "" : " disabled"}>${esc(T.sTranslate)}</button></div>
    <div class="row2">${v.base ? `<button class="btn2" id="iRevert" type="button"${v.text !== v.base ? "" : " hidden"}>${esc(T.revert)}</button>` : ""}<button class="btn2" id="iSplit" type="button">${esc(T.split)}</button><button class="btn2" id="iDrop" type="button">${esc(T.dropLine)}</button></div>
    <div class="sec"><h2 class="sec__h">${esc(T.inMix)}</h2>
      <div class="seg2" id="iMode">${[["dub", T.modeDub], ["original", T.modeOriginal], ["mute", T.modeMute]].map(([k, t]) => { const on = v.state === k || (k === "dub" && ["todo", "none"].includes(v.state)); return `<button type="button" data-m="${k}" class="${on ? "on" : ""}" aria-pressed="${on}">${esc(t)}</button>`; }).join("")}</div>
      <div class="prop"><label for="iGain">${esc(T.gain)}</label><input class="sl" type="range" id="iGain" name="gain" min="-12" max="12" step="1" value="${v.gain}"><output id="oGain" for="iGain">${v.gain > 0 ? "+" : ""}${v.gain} ${esc(T.db)}</output></div>
      <div class="prop"><label for="iPitch">${esc(T.pitch)}</label><input class="sl" type="range" id="iPitch" name="pitch" min="-4" max="4" step="0.5" value="${st(v.pitch)}"><output id="oPitch" for="iPitch">${st(v.pitch) > 0 ? "+" : ""}${st(v.pitch)} ${esc(T.semitones)}</output></div>
      <div class="prop prop--2"><label for="iAt">${esc(T.startsAt)}</label><input class="in" type="number" id="iAt" name="at" min="0" max="${DUR.toFixed(2)}" step="0.05" value="${v.at.toFixed(2)}" inputmode="decimal"></div>
      <div class="prop prop--2"><label for="iUntil">${esc(T.endsAt)}</label><input class="in" type="number" id="iUntil" name="until" min="0" max="${(DUR + 5).toFixed(2)}" step="0.05" value="${v.until.toFixed(2)}" inputmode="decimal"></div>
    </div>`;
  const on = (q, ev, f) => { const el = $(q, box); if (el) el.addEventListener(ev, f); };
  on("#iWho", "change", ev => lineEdit(v.id, e => { if (ev.target.value === (personOf[v.label0] || v.label0) && !added) delete e.speaker; else e.speaker = ev.target.value; }));
  on("#iVoiceOf", "change", ev => { const o = voices[+ev.target.value]; lineEdit(v.id, e => { if (o.spec) e.sample = o.spec; else delete e.sample; }); });
  on("#iHearV", "click", () => hearChoice(voices[+$("#iVoiceOf", box).value]));
  on("#iPickV", "click", () => startPicking(picking && picking.line === v.id ? null : {line: v.id}));
  on("#iGive", "click", () => giveVoice([v.id]));
  on("#iDropV", "click", () => { lent = null; drawRange(); drawProps(true); });
  on("#iAuto", "click", () => redo(v.src ? ["translate", "voice"] : ["hear", "translate", "voice"], {lines: [v.id]}));
  on("#iText", "input", ev => lineEdit(v.id, e => { const t = ev.target.value; if (!added && (t.trim() === v.base || !t.trim())) delete e.text; else e.text = t; }, {key: `text:${v.id}`, light: v.id}));
  on("#iRevert", "click", () => lineEdit(v.id, e => { delete e.text; }));
  on("#iSplit", "click", () => splitLine(v, $("#iText", box).selectionStart));
  on("#iDrop", "click", () => removeLines([v.id]));
  on("#iTr", "click", () => redo(["translate"], {lines: [v.id]}));
  for (const b of $$("#iMode button", box)) b.onclick = () => lineEdit(v.id, e => { const m = b.dataset.m; if (m === (v.auto === "original" ? "original" : "dub")) delete e.mode; else e.mode = m; });
  on("#iGain", "input", ev => { $("#oGain", box).textContent = `${+ev.target.value > 0 ? "+" : ""}${ev.target.value} ${T.db}`; });
  on("#iGain", "change", ev => { lineEdit(v.id, e => { if (+ev.target.value) e.gain = +ev.target.value; else delete e.gain; }); placeSoon(v.id); });
  on("#iPitch", "input", ev => { $("#oPitch", box).textContent = `${+ev.target.value > 0 ? "+" : ""}${ev.target.value} ${T.semitones}`; });
  on("#iPitch", "change", ev => lineEdit(v.id, e => { const k = Math.round(2 ** (+ev.target.value / 12) * 1000) / 1000; if (k !== 1) e.pitch = k; else delete e.pitch; }));
  const timing = () => {
    const at = clamp(+$("#iAt", box).value || 0, 0, DUR - 0.2), until = Math.max(at + 0.2, +$("#iUntil", box).value || at + 0.2);
    lineEdit(v.id, e => { if (added) { e.start = at; e.end = until; } else if (at === v.start && until === v.end) { delete e.at; delete e.until; } else { e.at = at; e.until = until; } });
    placeSoon(v.id);
  };
  on("#iAt", "change", timing); on("#iUntil", "change", timing);
  on("#iVoice", "click", () => ask("voice", {lines: [v.id]}));
  on("#iPlay", "click", () => playLine(byId.get(v.id), "dub"));
}
// the sound of the picked line's take: what is cut at its ends, taken out, silenced; its tempo and fades
let asel = null, aselFor = null;                 // the piece of the take selected on its waveform, s of the take
function drawAudio(box) {
  const v = sel && byId.get(sel);
  if (!v) { box.innerHTML = none(T.noLineProps, T.noLineHint); return; }
  if (!hasDub(v)) { box.innerHTML = none(T.aNone, T.aNoneHint); return; }
  if (aselFor !== v.id) { asel = null; aselFor = v.id; }
  const tk = takeOf(v), a = v.audio, k = v.clip.speed || 1, busy = busyLines().has(v.id) || toPlace.has(v.id);
  const num = (id, label, value, max, step = 0.05) => `<div class="prop prop--2"><label for="${id}">${esc(label)}</label><input class="in" type="number" id="${id}" name="${id}" min="0" max="${max}" step="${step}" value="${(+value || 0).toFixed(2)}" inputmode="decimal"></div>`;
  box.innerHTML = `
    <div class="head2"><span class="when">${fmt(v.at)} – ${fmt(v.at + v.clip.dur)}</span><span class="mark${busy ? " mark--new" : ""}">${esc(busy ? T.mBusy : say(T.aLen, {now: v.clip.dur.toFixed(2), take: tk.dur.toFixed(2)}))}</span></div>
    <canvas class="wave2 wave2--big" id="aWave" title="${esc(T.aDrag)}"></canvas>
    <p class="said said--sm" id="aSel"></p>
    <div class="row2"><button class="btn2" id="aKeep" type="button">${esc(T.aKeep)}</button><button class="btn2" id="aCut" type="button">${esc(T.aCut)}</button><button class="btn2" id="aMute" type="button">${esc(T.aMute)}</button></div>
    <div class="row2"><button class="btn2" id="aPlay" type="button">${esc(T.aPlay)}</button><button class="btn2" id="aPlace" type="button">${esc(T.playInPlace)}</button>
      <button class="btn2" id="aReset" type="button"${Object.keys(a).length ? "" : " disabled"}>${esc(T.aReset)}</button></div>
    ${v.clip.edit_ignored ? `<p class="said mark--bad">${esc(T.aIgnored)}</p>` : ""}
    <div class="sec">
      ${num("aHead", T.aHead, a.head, tk.dur.toFixed(2))}${num("aTail", T.aTail, a.tail, tk.dur.toFixed(2))}
      <div class="prop"><label for="aSpeed">${esc(T.aSpeed)}</label><input class="sl" type="range" id="aSpeed" name="speed" min="0.7" max="1.5" step="0.05" value="${a.speed || 1}"><output id="oSpeed" for="aSpeed">${a.speed ? `× ${a.speed}` : k !== 1 ? `${esc(T.aAuto)} × ${k.toFixed(2)}` : "× 1"}</output></div>
      ${num("aIn", T.aFadeIn, a.fade_in, 3)}${num("aOut", T.aFadeOut, a.fade_out, 3)}
    </div>
    <p class="said said--sm">${esc(T.aHint)}</p>`;
  const c = $("#aWave", box), on = (q, ev, f) => { const el = $(q, box); if (el) el.addEventListener(ev, f); };
  const paint = () => {  // the whole take; what is cut is dimmed, what is taken out or silenced is marked, the selection on top
    const [g, w, h] = fit(c, 84), px = t => t / tk.dur * w, p = tk.peaks, lane = css("--ed-void");
    const a = (byId.get(v.id) || v).audio;
    g.fillStyle = LAB[v.col];
    for (let x = 0; x < w; x++) {
      const i = Math.floor(x / w * p.length), j = Math.max(i + 1, Math.floor((x + 1) / w * p.length));
      let top = 0; for (let n = i; n < j && n < p.length; n++) if (p[n] > top) top = p[n];
      if (top) { const y = top / 255 * (h - 10); g.fillRect(x, (h - y) / 2, 1, Math.max(1, y)); }
    }
    const over = (from, to, colour, alpha) => { g.globalAlpha = alpha; g.fillStyle = colour; g.fillRect(px(from), 0, Math.max(1, px(to) - px(from)), h); g.globalAlpha = 1; };
    if (a.head) over(0, a.head, lane, 0.75);
    if (a.tail) over(tk.dur - a.tail, tk.dur, lane, 0.75);
    for (const [x, y] of a.cuts || []) over(x, y, css("--ed-bad"), 0.4);
    for (const [x, y] of a.mutes || []) over(x, y, css("--ed-text-3"), 0.45);
    if (asel) { over(asel[0], asel[1], css("--ed-accent"), 0.3); g.fillStyle = css("--ed-accent"); g.fillRect(px(asel[0]), 0, 1, h); g.fillRect(px(asel[1]) - 1, 0, 1, h); }
    $("#aSel", box).textContent = asel ? say(T.aSel, {a: asel[0].toFixed(2), b: asel[1].toFixed(2), s: (asel[1] - asel[0]).toFixed(2)}) : T.aSelNone;
    for (const q of ["#aKeep", "#aCut", "#aMute"]) $(q, box).disabled = !asel;
  };
  paint();
  let from = null;
  const at = ev => { const b = c.getBoundingClientRect(); return clamp((ev.clientX - b.left) / b.width, 0, 1) * tk.dur; };
  c.addEventListener("pointerdown", ev => { from = at(ev); asel = null; c.setPointerCapture(ev.pointerId); paint(); });
  c.addEventListener("pointermove", ev => { if (from == null) return; const t = at(ev); asel = Math.abs(t - from) >= 0.03 ? [Math.min(from, t), Math.max(from, t)] : null; paint(); });
  c.addEventListener("pointerup", () => { from = null; });
  const used = () => { const pick = asel; asel = null; return pick; };
  on("#aKeep", "click", () => { const [x, y] = used(); audioEdit(v.id, (a2, e) => { headTo(v, a2, e, x); a2.tail = tk.dur - y; }); });
  on("#aCut", "click", () => { const pick = used(); audioEdit(v.id, e => { e.cuts = [...(e.cuts || []), pick]; }); });
  on("#aMute", "click", () => { const pick = used(); audioEdit(v.id, e => { e.mutes = [...(e.mutes || []), pick]; }); });
  on("#aPlay", "click", () => solo(v.clip.file));
  on("#aPlace", "click", () => playLine(byId.get(v.id), "dub"));
  on("#aReset", "click", () => { asel = null; audioEdit(v.id, (a2, e) => { headTo(v, a2, e, 0); for (const key of Object.keys(a2)) delete a2[key]; }); });
  const ends = () => {  // at least 0.15 s of the take is left
    const head = clamp(+$("#aHead", box).value || 0, 0, tk.dur - 0.15), tail = clamp(+$("#aTail", box).value || 0, 0, tk.dur - 0.15 - head);
    audioEdit(v.id, (a2, e) => { headTo(v, a2, e, head); a2.tail = tail; });
    paint();
  };
  on("#aHead", "change", ends); on("#aTail", "change", ends);
  on("#aSpeed", "input", ev => { $("#oSpeed", box).textContent = `× ${(+ev.target.value).toFixed(2)}`; });
  on("#aSpeed", "change", ev => audioEdit(v.id, e => { e.speed = +ev.target.value; }));
  on("#aIn", "change", ev => audioEdit(v.id, e => { e.fade_in = clamp(+ev.target.value || 0, 0, 3); }));
  on("#aOut", "change", ev => audioEdit(v.id, e => { e.fade_out = clamp(+ev.target.value || 0, 0, 3); }));
}
function removeLines(ids) {  // a pipeline's line is hidden and silent; a line added here is gone
  change(ed => { for (const id of ids) { if (id in ed.added) delete ed.added[id]; else ed.lines[id] = {...(ed.lines[id] || {}), mode: "mute", hidden: true}; } });
  notice(say(T.removed, {n: ids.length}));
}
function dropPicked() {  // Delete: the picked line, or the lines picked together - asked first when there is something in them
  const got = many() ? group() : sel && byId.get(sel) ? [byId.get(sel)] : [];
  if (!got.length) return;
  const bare = v => isAdded(v.id) && !v.text && !v.src && !v.take;      // an empty line just added: nothing goes with it
  if (got.length > 1 && !got.every(bare) && !confirm(say(T.askRemovePicked, {n: got.length}))) return;
  removeLines(got.map(v => v.id));
}
// Several lines at once - those of the marked stretch, or the ones picked together: the studio's steps for them, and
// what can be set for all of them.
function stepsHtml(n, voiced, head, hint) {
  const off = n ? "" : " disabled";
  return `<div class="sec"><h2 class="sec__h">${esc(head)}</h2>
      <div class="row2"><button class="btn2" data-go="hear" type="button">${esc(T.sHear)}</button><button class="btn2" data-go="who" type="button"${off}>${esc(T.sWho)}</button>
        <button class="btn2" data-go="translate" type="button"${off}>${esc(T.sTranslate)}</button><button class="btn2" data-go="voice" type="button"${off}>${esc(T.sVoice)}</button>
        <button class="btn2" id="gPlace" type="button"${voiced ? "" : " disabled"}>${esc(T.sPlace)}</button></div>
      <div class="row2"><button class="btn2 btn2--main" data-go="hear,translate,voice" type="button">${esc(T.sAll)}</button></div>
      <p class="said said--sm">${esc(hint)}</p></div>`;
}
function linesHtml(got, voices) {
  const groups = voices ? [...new Set(voices.map(o => o.group))] : [];
  return `
      <div class="prop prop--2"><label for="gWho">${esc(T.says)}</label><select class="in" id="gWho" name="who"><option value="">${esc(T.asIs)}</option>${people.map(p => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join("")}</select></div>
      ${voices ? `<div class="prop prop--v"><label for="gVoice">${esc(T.voiceFrom)}</label><select class="in" id="gVoice" name="voice"><option value="">${esc(T.asIs)}</option>${groups.map(g => `<optgroup label="${esc(g)}">${voices.map((o, n) => o.group === g ? `<option value="${n}">${esc(o.label)}</option>` : "").join("")}</optgroup>`).join("")}</select>
        <span class="row2"><button class="tb" id="gHearV" type="button" title="${esc(T.hearChosen)}">${ICON.play}<span class="visually-hidden">${esc(T.hearChosen)}</span></button>
          <button class="tb" id="gPickV" type="button" aria-pressed="${!!(picking && picking.lines)}" title="${esc(T.pickSample)}">${ICON.pick}<span class="visually-hidden">${esc(T.pickSample)}</span></button></span></div>` : ""}
      <div class="prop prop--2"><span>${esc(T.inMix)}</span><div class="seg2" id="gMode">${[["dub", T.modeDub], ["original", T.modeOriginal], ["mute", T.modeMute]].map(([k, t]) => { const on = got.every(v => v.state === k || (k === "dub" && ["todo", "none"].includes(v.state))); return `<button type="button" data-m="${k}" class="${on ? "on" : ""}" aria-pressed="${on}">${esc(t)}</button>`; }).join("")}</div></div>
      <div class="prop"><label for="gGain">${esc(T.gain)}</label><input class="sl" type="range" id="gGain" name="gain" min="-12" max="12" step="1" value="${got[0].gain}"><output id="oGGain" for="gGain">${got[0].gain > 0 ? "+" : ""}${got[0].gain} ${esc(T.db)}</output></div>
      <div class="prop prop--2"><span>${esc(T.nudge)}</span><div class="row2"><button class="btn2" data-nudge="-0.1" type="button">${esc(T.earlier)}</button><button class="btn2" data-nudge="0.1" type="button">${esc(T.later)}</button></div></div>
      <div class="row2"><button class="btn2" id="gReset" type="button">${esc(T.resetEdits)}</button><button class="btn2" id="gDrop" type="button">${esc(T.removeLines)}</button></div>`;
}
function wireLines(box, got, part, opt = {}) {  // opt: voices - the list of linesHtml; moved(d) - after the lines went d s; ask - before they are removed
  const ids = got.map(v => v.id), voiced = got.filter(v => v.take).map(v => v.id), on = (q, ev, f) => { const el = $(q, box); if (el) el.addEventListener(ev, f); };
  for (const btn of $$("[data-go]", box)) btn.onclick = () => redo(btn.dataset.go.split(","), part);
  on("#gPlace", "click", () => ask("place", {lines: voiced}));
  on("#gWho", "change", ev => { const to = ev.target.value; if (to) linesEdit(ids, (e, id) => { const v = byId.get(id); if (to === (personOf[v.label0] || v.label0) && !isAdded(id)) delete e.speaker; else e.speaker = to; }); });
  on("#gVoice", "change", ev => { const o = opt.voices[+ev.target.value]; if (ev.target.value !== "") linesEdit(ids, e => { if (o.spec) e.sample = o.spec; else delete e.sample; }); });
  on("#gHearV", "click", () => hearChoice(opt.voices[+$("#gVoice", box).value]));
  on("#gPickV", "click", () => startPicking(picking && picking.lines ? null : {lines: ids}));
  for (const btn of $$("#gMode button", box)) btn.onclick = () => linesEdit(ids, (e, id) => { const m = btn.dataset.m, v = byId.get(id); if (m === (v.auto === "original" ? "original" : "dub")) delete e.mode; else e.mode = m; });
  on("#gGain", "input", ev => { $("#oGGain", box).textContent = `${+ev.target.value > 0 ? "+" : ""}${ev.target.value} ${T.db}`; });
  on("#gGain", "change", ev => { linesEdit(ids, e => { if (+ev.target.value) e.gain = +ev.target.value; else delete e.gain; }); placeSoon(voiced); });
  for (const btn of $$("[data-nudge]", box)) btn.onclick = () => {
    const d = +btn.dataset.nudge;
    linesEdit(ids, (e, id) => { const v = byId.get(id), at = r2(Math.max(0, v.at + d)), until = r2(at + (v.until - v.at)); if (isAdded(id)) { e.start = at; e.end = until; } else { e.at = at; e.until = until; } });
    if (opt.moved) opt.moved(d);
    placeSoon(voiced);
  };
  on("#gReset", "click", () => change(ed => { for (const id of ids) if (!(id in ed.added)) delete ed.lines[id]; }));
  on("#gDrop", "click", () => { if (confirm(say(opt.ask || T.askRemove, {n: ids.length}))) removeLines(ids); });
}
function drawGroup(box) {  // the lines picked together: hear them, run the studio's steps for them alone, change them at once
  const got = group(), ids = got.map(v => v.id), [a, b] = spanOf(got);
  const names = [...new Set(got.map(v => (person(v.who) || {name: v.who}).name))];
  const [voices] = voiceChoices(got[0], got.every(v => v.who === got[0].who) ? "one" : "mixed");
  box.innerHTML = `
    <div class="head2"><span class="when">${fmt(Math.min(...got.map(v => v.at)))} – ${fmt(Math.max(...got.map(v => v.at + clipLen(v))))}</span><span class="mark">${esc(say(T.pickedN, {n: got.length}))}</span></div>
    <p class="said said--sm">${esc(names.slice(0, 8).join(", "))}</p>
    <div class="row2"><button class="btn2" id="gOrig" type="button">${esc(T.playOriginal)}</button><button class="btn2" id="gDub" type="button">${esc(T.playDub)}</button><button class="btn2" id="gClear" type="button">${esc(T.clearPicks)}</button></div>
    ${lent ? `<div class="row2"><button class="btn2" id="gGive" type="button">${esc(say(T.giveVoice, {voice: lent.label}))}</button><button class="btn2" id="gDropV" type="button">${esc(T.heldDrop)}</button></div>` : ""}
    ${stepsHtml(got.length, got.some(v => v.take), T.stepsPicked, T.stepsHintPicked)}
    <div class="sec"><h2 class="sec__h">${esc(say(T.linesPicked, {n: got.length}))}</h2>${linesHtml(got, voices)}</div>`;
  $("#gOrig", box).onclick = () => playRange(...spanOf(got, true), "orig");
  $("#gDub", box).onclick = () => playRange(a, b, "dub");
  $("#gClear", box).onclick = () => select(sel);
  if (lent) { $("#gGive", box).onclick = () => giveVoice(ids); $("#gDropV", box).onclick = () => { lent = null; drawRange(); drawProps(true); }; }
  wireLines(box, got, {lines: ids}, {voices, ask: T.askRemovePicked});
}
function drawStretch(box) {  // the marked stretch: hear it, run the studio's steps for it, change all its lines at once
  if (!range) {
    box.innerHTML = none(T.rangeNone, T.rangeNoneHint, `<div class="row2"><button class="btn2" id="gLine" type="button"${sel ? "" : " disabled"}>${esc(T.markLine)}</button><button class="btn2" id="gAll" type="button">${esc(T.markAll)}</button></div>`);
    $("#gLine", box).onclick = () => { const v = byId.get(sel); if (v) setRange(v.at, v.until); };
    $("#gAll", box).onclick = () => setRange(0, DUR);
    return;
  }
  const [a, b] = range, got = inRange();
  const names = [...new Set(got.map(v => (person(v.who) || {name: v.who}).name))];
  const passed = !got.length && gaps.some(([x, y]) => x < b && y > a);     // a voice nobody dubs, and no line: the dub passed it by
  box.innerHTML = `
    <div class="head2"><span class="when">${fmt(a)} – ${fmt(b)}</span><span class="mark">${esc(say(T.rangeLen, {s: (b - a).toFixed(1), n: got.length}))}</span></div>
    ${names.length ? `<p class="said said--sm">${esc(names.slice(0, 8).join(", "))}</p>` : passed ? `<p class="said said--sm mark--new">${esc(T.gapHint)}</p>` : ""}
    <div class="row2"><button class="btn2" id="gOrig" type="button">${esc(T.playOriginal)}</button><button class="btn2" id="gDub" type="button">${esc(T.playDub)}</button><button class="btn2" id="gClear" type="button">${esc(T.clearRange)}</button></div>
    ${stepsHtml(got.length, got.some(v => v.take), T.stepsRange, T.stepsHint)}
    <div class="sec"><h2 class="sec__h">${esc(say(T.linesOfRange, {n: got.length}))}</h2>
      ${got.length ? linesHtml(got) : `<p class="said said--sm">${esc(T.noLinesInRange)}</p>`}
      <div class="row2"><button class="btn2" id="gAdd" type="button">${esc(T.addHere)}</button>${got.length > 1 ? `<button class="btn2" id="gPick" type="button">${esc(T.pickThese)}</button>` : ""}</div></div>
    <div class="sec"><h2 class="sec__h">${esc(T.sampleFor)}</h2>
      <div class="row2"><select class="in grow" id="gSample" name="sample" aria-label="${esc(T.sampleFor)}">${sel && byId.get(sel) ? `<option value="line">${esc(T.thePickedLine)}</option>` : ""}${people.map(p => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join("")}</select>
        <button class="btn2" id="gUse" type="button"${b - a >= 0.5 ? "" : " disabled"}>${esc(T.apply)}</button></div></div>`;
  const on = (q, ev, f) => { const el = $(q, box); if (el) el.addEventListener(ev, f); };
  on("#gOrig", "click", () => playRange(a, b, "orig")); on("#gDub", "click", () => playRange(a, b, "dub"));
  on("#gClear", "click", () => setRange(null));
  wireLines(box, got, {start: a, end: b}, {moved: d => { range = [r2(Math.max(0, a + d)), r2(Math.min(DUR, b + d))]; drawRange(); drawProps(true); }});
  on("#gAdd", "click", () => addLine(a, b));
  on("#gPick", "click", () => { const ids = got.map(v => v.id); range = null; scrubStale = true; pickLines(ids); });
  on("#gUse", "click", () => {
    const s = spanSample(a, b), to = $("#gSample", box).value; if (!s) return;
    if (to === "line") lineEdit(sel, e => { e.sample = s; });
    else change(ed => { for (const l of (person(to) || {labels: [to]}).labels) delete ed.characters[l]; ed.characters[to] = {sample: s}; });
  });
}

// ------------------------------------------------------------------ the project: the lines, the characters
function shown() {
  if (tabs.proj === "notes") return lines.filter(needsWork);
  const q = $("#fText").value.trim().toLowerCase(), who = $("#fWho").value, what = $("#fWhat").value;
  return lines.filter(v => (!who || v.who === who)
    && (!q || v.text.toLowerCase().includes(q) || (v.src || "").toLowerCase().includes(q))
    && (!what || (what === "stale" ? v.stale || v.state === "todo" || v.state === "none" : what === "unclear" ? v.unclear : what === "edited" ? Object.keys(v.e).length > 0 : v.state === "original" || v.state === "mute")));
}
function drawRows() {
  if (!ST || tabs.proj === "cast") return;
  const name = Object.fromEntries(people.map(p => [p.id, p.name])), rows = shown();
  $("#fCount").textContent = say(T.nLines, {n: rows.length, all: lines.length});
  $("#rows").innerHTML = rows.length ? rows.map(v => `<button type="button" class="row3 lab-${v.col}${picks.has(v.id) ? " is-sel" : ""}" data-id="${esc(v.id)}">
    <span class="row3__t">${fmt(v.at)}</span><span class="row3__who"><i></i>${esc(name[v.who] || v.who)}</span>
    <span class="row3__src">${esc(v.src)}</span><span class="row3__txt">${esc(v.text)}</span><span class="marks">${marks(v)}</span></button>`).join("")
    : none(tabs.proj === "notes" ? T.noNotes : T.noRows, "");
}
function drawCast() {
  if (!ST || tabs.proj !== "cast") return;
  $("#bins").innerHTML = people.map(p => `<button type="button" class="bin lab-${p.col}${p.id === castSel ? " is-on" : ""}" data-who="${esc(p.id)}" title="${esc(p.about || p.name)}">
    <span class="bin__sw">${esc(p.name.slice(0, 2))}</span><span class="bin__name">${esc(p.name)}</span><span class="bin__n">${esc(say(T.linesN, {n: p.now}))}</span></button>`).join("");
  const p = castSel && person(castSel), box = $("#castOne");
  if (!p) { box.innerHTML = `<p class="said said--sm">${esc(T.castHint)}</p>`; return; }
  const picked = p.labels.map(l => (edits.characters[l] || {}).sample).find(Boolean);
  const sw = sampleWords(p.samples && p.samples[0], picked);
  const stale = lines.filter(x => x.who === p.id && (x.stale || x.state === "todo")).length;
  // how the sample sounds against the character's calm voice: all his lines are cloned from it
  const main = (ST.samples || {})[p.samples && p.samples[0]] || {};
  const from = byId.get(picked ? picked.line : main.kind !== "dubbed" && main.line), calm = p.calmLine && byId.get(p.calmLine);
  const how = from && from.manner ? say(T[{calm: "vCalm", raised: "vRaised", shout: "vShout"}[from.manner]], {hz: Math.round(from.hz)}) : "";
  box.innerHTML = `<div class="sec lab-${p.col}">
    <div class="head2"><span class="who2"><i></i>${esc(p.name)}${p.gender ? `, ${esc(T[p.gender] || p.gender)}` : ""}</span><span class="mark mark--quiet">${p.calm || p.pitch ? esc(say(T.speaksAt, {hz: p.calm || p.pitch})) : ""}</span></div>
    ${p.about ? `<p class="said said--sm">${esc(p.about)}</p>` : ""}
    <h2 class="sec__h">${esc(T.voiceFrom)}</h2>
    <p class="said">${esc(sw.what)}${sw.where ? `, ${esc(sw.where)}` : ""}${how ? ` · ${esc(how)}` : ""}</p>
    ${sw.text ? `<p class="said said--sm">${esc(sw.text)}</p>` : ""}
    ${from && from.manner === "shout" ? `<p class="said said--sm mark--new">${esc(calm ? T.vShoutCast : T.vShoutOnly)}</p>` : ""}
    <div class="row2">${sw.file || sw.span ? `<button class="btn2" data-a="hear" type="button">${esc(T.hearSample)}</button>` : ""}
      <button class="btn2" data-a="pick" type="button" aria-pressed="${!!(picking && picking.who === p.id)}">${esc(T.pickSample)}</button>
      ${range ? `<button class="btn2" data-a="range" type="button">${esc(T.fromMarked)}</button>` : ""}
      ${calm && !(from && from.id === calm.id) ? `<button class="btn2" data-a="calm" type="button">${esc(say(T.useCalm, {at: fmt(calm.start)}))}</button>` : ""}
      ${picked ? `<button class="btn2" data-a="own" type="button">${esc(T.ownSample)}</button>` : ""}</div>
    <div class="row2"><button class="btn2" data-a="lines" type="button">${esc(T.showLines)}</button>
      <button class="btn2" data-a="voice" type="button"${p.now ? "" : " disabled"}>${esc(stale ? `${T.voiceAllOf} (${stale})` : T.voiceAllOf)}</button></div></div>`;
  const act = (a, f) => { const b = $(`[data-a="${a}"]`, box); if (b) b.onclick = f; };
  act("hear", () => sw.file ? solo(sw.file) : playRange(sw.span[0], sw.span[1], "orig"));
  act("pick", () => startPicking(picking && picking.who === p.id ? null : {who: p.id}));
  act("range", () => { const s = spanSample(range[0], range[1]); if (s) change(ed => { for (const l of p.labels) delete ed.characters[l]; ed.characters[p.id] = {sample: s}; }); });
  act("calm", () => change(ed => { for (const l of p.labels) delete ed.characters[l]; ed.characters[p.id] = {sample: {line: calm.id}}; }));
  act("own", () => change(ed => { for (const l of p.labels) delete ed.characters[l]; }));
  act("lines", () => { $("#fWho").value = p.id; setTab("proj", "lines"); });
  act("voice", () => { const ids = lines.filter(x => x.who === p.id && x.text && (x.state === "dub" || x.state === "todo")).map(x => x.id); if (ids.length && confirm(say(T.voiceAllAsk, {n: ids.length, name: p.name}))) ask("voice", {lines: ids}); });
}
function drawLight(id) {  // while typing: the line's clip, its row and its marks, nothing that would take the caret away
  const v = byId.get(id); if (!v) return;
  drawClips();
  const m = $("#iMarks"); if (m && id === sel) m.innerHTML = marks(v);
  const back = $("#iRevert"); if (back && id === sel) back.hidden = v.text === v.base;  // no redraw under the pointer
  const go = $("#iVoice"); if (go && id === sel) go.disabled = !(v.text && v.state !== "original" && v.state !== "mute");
  const auto = $("#iAutoBox"); if (auto && id === sel) auto.hidden = !!v.text.trim();   // words written by hand: nothing to hear
  for (const q of ["#iTr", "#sTr"]) { const b = $(q); if (b && id === sel) b.disabled = !v.src; }
  const item = $(`#rows .row3[data-id="${CSS.escape(id)}"]`);
  if (item) { item.querySelector(".row3__txt").textContent = v.text; item.querySelector(".row3__src").textContent = v.src; item.querySelector(".marks").innerHTML = marks(v); }
  drawHead();
}
function drawAll(force) { drawClips(); drawSource(force); drawProps(force); drawRows(); drawCast(); drawHead(); drawRange(); drawWaves(); }
function setTab(group, t) {
  tabs[group] = t;
  for (const b of $$(`#${group}Tabs button`)) b.setAttribute("aria-selected", b.dataset.tab === t);
  if (group === "src") drawSource(true);
  else if (group === "prop") drawProps(true);
  else {
    $("#paneLines").hidden = t === "cast"; $("#paneCast").hidden = t !== "cast";
    $(".sift2").hidden = t === "notes";
    drawRows(); drawCast();
  }
}

// the panels' sizes: dragged, kept in this browser
const LAYOUT = "dubbing-editor-layout";
function applyLayout(sizes) {
  const ws = $("#work");
  for (const [k, v] of Object.entries(sizes || {})) if (/^(h-top|w-left|w-right|w-proj)$/.test(k) && v > 5 && v < 90) ws.style.setProperty(`--${k}`, `${v}%`);
}
for (const bar of $$(".split[data-split]")) {
  bar.addEventListener("pointerdown", ev => {
    bar.setPointerCapture(ev.pointerId);
    const ws = $("#work"), key = {top: "h-top", left: "w-left", right: "w-right", proj: "w-proj"}[bar.dataset.split];
    const move = e => {
      const box = ws.getBoundingClientRect();
      const share = key === "h-top" ? (e.clientY - box.top) / box.height : key === "w-right" ? (box.right - e.clientX) / box.width : (e.clientX - box.left) / box.width;
      ws.style.setProperty(`--${key}`, `${clamp(share * 100, key === "h-top" ? 28 : 12, key === "h-top" ? 72 : 42).toFixed(1)}%`);
      refit();
    };
    const up = () => {
      bar.removeEventListener("pointermove", move); bar.removeEventListener("pointerup", up);
      const sizes = {}; for (const k of ["h-top", "w-left", "w-right", "w-proj"]) { const v = parseFloat(ws.style.getPropertyValue(`--${k}`)); if (v) sizes[k] = v; }
      try { localStorage.setItem(LAYOUT, JSON.stringify(sizes)); } catch (e) { /* private mode */ }
    };
    bar.addEventListener("pointermove", move); bar.addEventListener("pointerup", up);
  });
}
function refit() { if (!ST) return; drawWaves(); drawPlayhead(M.currentTime); drawMeter(); if (tabs.src === "orig") drawSource(); }
window.addEventListener("resize", () => { if (ST) setZoom(pps, true); drawMeter(); });

// ------------------------------------------------------------------ start
async function start() {
  DUR = ST.duration;
  $("#gate").hidden = true; $("#work").hidden = false;
  try { applyLayout(JSON.parse(localStorage.getItem(LAYOUT) || "{}")); } catch (e) { /* no saved sizes */ }
  aBg.src = fileUrl(ST.background); aVo.src = fileUrl(ST.voice);
  if (ED.video_url) { vid.src = ED.video_url; vid.muted = true; M = vid; slaves = [aBg, aVo]; }
  else { $("#monitor").classList.add("is-audio"); M = aBg; slaves = [aVo]; }
  $("#tcDur").textContent = fmt(DUR, 0); $("#vClip").textContent = CFG.title;
  $("#fWho").innerHTML = `<option value="">${esc(T.everyone)}</option>` + people.map(p => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join("");
  for (const lane of $$(".tl__row--ruler .tl__lane, .tl__row--wave .tl__lane")) lane.insertAdjacentHTML("beforeend", '<i class="tl__ph"></i>');
  phs = $$(".tl__ph");
  setTool("select"); buildTimeline(); drawAll(true); drawTransport(); drawPlayhead(0); drawMeter();
  fetch(fileUrl(ST.peaks.file)).then(r => r.arrayBuffer()).then(b => { peaks = new Uint8Array(b); findGaps(); drawWaves(); drawSource(); }).catch(() => {});
  const want = new URLSearchParams(location.hash.slice(1)).get("line");
  if (want && byId.has(want)) select(want, true);
}
$("#bPlay").onclick = () => playing ? pause() : play();
vid.onclick = () => playing ? pause() : play();
for (const b of $$("#prog button")) b.onclick = () => setProgram(b.dataset.p);
$("#bAB").onclick = () => setProgram(program === "dub" ? "orig" : "dub");
$("#bPrev").onclick = () => step(-1); $("#bNext").onclick = () => step(1);
$("#bBack").onclick = () => seek(M.currentTime - 1); $("#bFwd").onclick = () => seek(M.currentTime + 1);
const markIn = () => { const t = M.currentTime, b = range && range[1] > t + 0.3 ? range[1] : Math.min(DUR, t + 5); setRange(t, b, true); };
const markOut = () => { const t = M.currentTime, a = range && range[0] < t - 0.3 ? range[0] : Math.max(0, t - 5); setRange(a, t); };
$("#bIn").onclick = markIn; $("#bOut").onclick = markOut; $("#bClear").onclick = () => setRange(null);
$("#bToIn").onclick = () => { if (range) { seek(range[0]); reveal(range[0]); } };
$("#bToOut").onclick = () => { if (range) { seek(range[1]); reveal(range[1]); } };
const playMarked = () => { if (range) playRange(range[0], range[1]); else if (sel && byId.get(sel)) playLine(byId.get(sel)); };
$("#bPlayRange").onclick = playMarked;
$("#zoomIn").onclick = () => zoomBy(1); $("#zoomOut").onclick = () => zoomBy(-1); $("#zoomFit").onclick = zoomFit;
const zoomBar = $("#zoomBar");                   // the scale under the hand: it follows the slider as it is dragged
zoomBar.addEventListener("input", () => { if (!ST) return; zoomDrag = true; zoomAim = null; const lo = zoomMin(); setZoom(lo * (ZOOM_MAX / lo) ** (zoomBar.value / 1000)); });
zoomBar.addEventListener("change", () => { zoomDrag = false; });
zoomBar.addEventListener("pointerup", () => { zoomDrag = false; });
$("#bUndo").onclick = () => restore(undoStack, redoStack); $("#bRedo").onclick = () => restore(redoStack, undoStack);
$("#bVoiceAll").onclick = () => { const ids = lines.filter(v => (v.stale || v.state === "todo") && v.text).map(v => v.id); if (ids.length) ask("voice", {lines: ids}); };
$("#bBuild").onclick = () => ask("build");
const exportBox = $("#export"), exportBtn = $("#bExport");
const showExport = on => { exportBox.hidden = !on; exportBtn.setAttribute("aria-expanded", on); };
exportBtn.onclick = () => showExport(exportBox.hidden);
document.addEventListener("pointerdown", ev => { if (!exportBox.hidden && !exportBox.contains(ev.target) && ev.target !== exportBtn) showExport(false); });
for (const b of $$("#tools .tool")) b.onclick = () => { toolBefore = b.dataset.tool; setTool(b.dataset.tool); };
for (const group of ["src", "prop", "proj"]) for (const b of $$(`#${group}Tabs button`)) b.onclick = () => setTab(group, b.dataset.tab);
for (const el of [$("#fText"), $("#fWho"), $("#fWhat")]) el.addEventListener("input", drawRows);
$("#rows").addEventListener("click", ev => {  // Ctrl and a click: one more line, or one less; Shift: all from the picked one to this
  const item = ev.target.closest(".row3"), id = item && item.dataset.id;
  if (!item) return;
  const ids = shown().map(v => v.id), from = ids.indexOf(sel), to = ids.indexOf(id);
  if (ev.metaKey || ev.ctrlKey) togglePick(id);
  else if (ev.shiftKey && from >= 0 && to >= 0) pickLines(ids.slice(Math.min(from, to), Math.max(from, to) + 1), sel);
  else { select(id, true); setTab("prop", "line"); }
});
$("#rows").addEventListener("dblclick", ev => { const item = ev.target.closest(".row3"); if (item && byId.has(item.dataset.id)) editText(item.dataset.id); });
$("#rows").addEventListener("contextmenu", ev => { const item = ev.target.closest(".row3"), v = item && byId.get(item.dataset.id); if (v) { ev.preventDefault(); select(v.id, true); lineMenu(v, (v.at + v.until) / 2, ev.clientX, ev.clientY); } });
$("#bins").addEventListener("click", ev => { const b = ev.target.closest(".bin"); if (b) { castSel = b.dataset.who; drawCast(); } });
$("#newCast").addEventListener("submit", ev => {
  ev.preventDefault();
  const name = $("#ncName").value.trim(), g = $("#ncGender").value;
  if (!name) return;
  const n = 1 + Math.max(0, ...Object.keys(edits.roles).concat(Object.keys(personOf)).filter(l => /^NEW_\d+$/.test(l)).map(l => +l.slice(4)));
  change(ed => { ed.roles[`NEW_${n}`] = `${name}${g ? `, a ${g}` : ""}`; });
  $("#ncName").value = ""; castSel = `NEW_${n}`; buildTimeline(); drawCast();
});
const TOOL_KEYS = {v: "select", r: "range", c: "razor", e: "pick", p: "add", h: "hand", z: "zoom", t: "text"};
document.addEventListener("keydown", ev => {
  if (!ST) return;
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(ev.target.tagName);
  if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "z" && !typing) { ev.preventDefault(); if (ev.shiftKey) restore(redoStack, undoStack); else restore(undoStack, redoStack); return; }
  if (ev.key === "Escape") {
    if (!menu.hidden) closeMenu(); else if (!exportBox.hidden) showExport(false); else if (picking) startPicking(null);
    else if (tool === "pick" && lent) { lent = null; setTool("select"); drawProps(); drawSource(); }   // the voice taken is let go
    else if (tool !== "select") setTool("select"); else if (many()) select(sel); else if (range) setRange(null); else if (typing) ev.target.blur();
    return;
  }
  if (typing || ev.metaKey || ev.ctrlKey || ev.altKey) return;
  const k = ev.key.toLowerCase(), onButton = ev.target.tagName === "BUTTON" && !ev.target.classList.contains("clip");  // a line on the timeline is no button to press
  if (ev.key === " " || k === "k") { if (ev.key === " " && onButton) return; ev.preventDefault(); if (playing) pause(); else play(); }
  else if (ev.key === "Delete" || ev.key === "Backspace") { ev.preventDefault(); dropPicked(); }
  else if (k === "l") { if (!playing) play(); }
  else if (k === "j") seek(M.currentTime - 2);
  else if (ev.key === "ArrowDown") { ev.preventDefault(); step(1); }
  else if (ev.key === "ArrowUp") { ev.preventDefault(); step(-1); }
  else if (ev.key === "ArrowLeft") { ev.preventDefault(); seek(M.currentTime - (ev.shiftKey ? 5 : 1)); }
  else if (ev.key === "ArrowRight") { ev.preventDefault(); seek(M.currentTime + (ev.shiftKey ? 5 : 1)); }
  else if (k === "i") markIn();
  else if (k === "o") markOut();
  else if (k === "x") setRange(null);
  else if (k === "b") setProgram(program === "dub" ? "orig" : "dub");
  else if (ev.key === "Enter" && !onButton) { ev.preventDefault(); playMarked(); }
  else if (ev.key === "+" || ev.key === "=") zoomBy(1);
  else if (ev.key === "-") zoomBy(-1);
  else if (ev.key === "\\") zoomFit();
  else if (TOOL_KEYS[k]) { toolBefore = TOOL_KEYS[k]; setTool(TOOL_KEYS[k]); }
});
window.addEventListener("beforeunload", ev => { if (JSON.stringify(edits) !== savedBody) { save(); ev.preventDefault(); } });

api("open/", {method: "POST", json: {}}).then(e => { adopt(e); onEditor(e); connect(); })
  .catch(e => { $("#gate").innerHTML = `<p class="gate__head">${esc(T.gateFailed)}</p><p class="gate__line">${esc(e.message)}</p>`; });
})();
{% endverbatim %}
