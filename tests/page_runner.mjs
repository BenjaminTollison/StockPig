// Runs the phone app's page without a browser: a tiny stand-in for the document, the real planner.
// stdin: two-league data file. stdout: JSON results that test_phone_page.py checks.
import fs from "node:fs";
import vm from "node:vm";

const root = new URL("../", import.meta.url);
const file = JSON.parse(fs.readFileSync(0, "utf8"));

class Element {
  constructor(tag) { this.tag = tag; this.attributes = {}; this.children = []; this.events = {}; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  addEventListener(name, act) { this.events[name] = act; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  get textContent() { return this.children.map(c => c instanceof Element ? c.textContent : String(c)).join(" "); }
  set textContent(value) { this.children = [value]; }
}
const find = (e, test) => !(e instanceof Element) ? null : test(e) ? e : e.children.map(c => find(c, test)).find(Boolean) || null;

async function open(saved, now, starter = null) {
  const body = new Element("body"), store = new Map(), timers = new Map();
  for (const id of ["paper", "tab-nfl", "tab-college"]) { const e = new Element("div"); e.setAttribute("id", id); body.append(e); }
  let ready, clock = now, ids = 0;
  const loaded = new Promise(done => { ready = done; });
  class Clock extends Date { static now() { return clock; } }
  const page = {
    Element, Date: Clock, Intl, JSON, Math, Map, Set, WeakMap, WebAssembly, TextEncoder, TextDecoder, Uint8Array, performance, URL,
    console: { warn() {}, error() {} }, scrollY: 0, scrollTo() {},
    document: { getElementById: id => find(body, e => e.attributes.id === id), createElement: t => new Element(t), createElementNS: (_, t) => new Element(t) },
    localStorage: { getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) },
    katex: { render(tex, e) { e.append(tex); } },
    fetch: async () => ({ arrayBuffer: async () => fs.readFileSync(new URL("blood/stockpig.wasm", root)) }),
    setTimeout: (act, wait) => { timers.set(++ids, { act, at: clock + wait }); return ids; }, clearTimeout: id => timers.delete(id),
    Phone: { savedData: () => saved, starterData: () => starter, canUpdate: () => true, pageReady: () => ready() },
  };
  page.window = page;
  vm.runInNewContext(fs.readFileSync(new URL("android/app/src/main/assets/app.js", root), "utf8"), page);
  await loaded;
  return {
    accept: d => page.accept(typeof d === "string" ? d : JSON.stringify(d)),
    tab(name) { page.document.getElementById("tab-" + name).events.click(); return this.text(); },
    // The planner's own run time differs at every draw.
    text: () => page.document.getElementById("paper").textContent.replace(/(Blood on this phone) [\d.]+ ms/g, "$1"),
    timers: () => timers.size,
    pass(ms) { clock += ms; for (const [id, t] of [...timers]) if (t.at <= clock) { timers.delete(id); t.act(); } },
  };
}

const copy = x => structuredClone(x), now = Date.parse("2026-12-31T12:00:00Z"), good = JSON.stringify(file), results = {};

// Every field that is taken away from either league must stop the whole file.
const app = await open(good, now), before = { nfl: app.tab("nfl"), college: app.tab("college") };
results.first = before;
results.accepted_damage = [];
for (const seen of ["nfl", "college"]) {
  app.tab(seen);
  for (const league of ["nfl", "college"]) {
    const optional = ["others", "all_errors", "published"];
    const cuts = Object.keys(file[league]).filter(k => !optional.includes(k)).map(k => d => { delete d[league][k]; return k; });
    for (const part of ["model", "rules", "training"]) {
      for (const k of Object.keys(file[league][part]).filter(k => !["settings", "trained_at"].includes(k))) cuts.push(d => { delete d[league][part][k]; return `${part}.${k}`; });
    }
    for (const list of ["games", "teams", "accuracy"]) {
      for (const k of Object.keys(file[league][list][0]).filter(k => !k.startsWith("Margin") && !k.startsWith("Higher"))) cuts.push(d => { delete d[league][list].at(-1)[k]; return `${list}.${k}`; });
    }
    for (const cut of cuts) {
      const d = copy(file); d.nfl.season = d.college.season = 2030; const what = cut(d);
      if (app.accept(d) !== null) results.accepted_damage.push(`${league}.${what}, seen from ${seen}`);
    }
  }
}
results.unchanged = app.tab("nfl") === before.nfl && app.tab("college") === before.college;

// A league missing from a new file keeps its old data.
const half = copy(file); half.nfl = null; half.college.season = 2031;
const kept = JSON.parse(app.accept(half));
results.half = [kept.nfl.season, kept.college.season, app.tab("nfl").includes("2026"), app.tab("college").includes("2031")];

// A damaged saved file falls back to the packed one; with neither, the page still opens.
results.fallback = (await open("{", now, good)).text() === (await open(good, now)).text();
results.empty = (await open(null, now)).text();

// Kickoff passes while the page stays open.
const soon = copy(file);
for (const g of soon.nfl.games) { g.final = null; g.kickoff = new Date(now + (g.week === soon.nfl.week ? 2000 : 7 * 86400000)).toISOString(); }
soon.nfl.replay = false;
const live = await open(JSON.stringify(soon), now), plan = () => /For the pick'em, take .*? in (Week \d+)/.exec(live.text())?.[1] ?? null;
results.kickoff = [plan()]; live.pass(1000); results.kickoff.push(plan()); live.pass(1100); results.kickoff.push(plan(), live.timers());
soon.nfl.replay = true;
const replay = await open(JSON.stringify(soon), now); results.replay_timers = replay.timers();

// A favourite that has never lost in the sample is still not certain.
const sure = copy(file);
for (const g of sure.nfl.games) g.expected = [900, 100];
results.sure = (await open(JSON.stringify(sure), now)).text();

process.stdout.write(JSON.stringify(results));
