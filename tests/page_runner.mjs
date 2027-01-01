// Runs the phone app's page without a browser: a tiny stand-in for the document and for the
// model's worker, with the real planner. stdin: {nfl, college} reports as model/brain.js makes them.
// stdout: JSON results that test_phone_page.py checks.
import fs from "node:fs";
import vm from "node:vm";

const root = new URL("../", import.meta.url);
const file = JSON.parse(fs.readFileSync(0, "utf8"));

class Element {
  constructor(tag) { this.tag = tag; this.attributes = {}; this.children = []; this.events = {}; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  addEventListener(name, act) { this.events[name] = act; }
  scrollIntoView() {}
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  get textContent() { return this.children.map(c => c instanceof Element ? c.textContent : String(c)).join(" "); }
  set textContent(value) { this.children = [value]; }
}
const find = (e, test) => !(e instanceof Element) ? null : test(e) ? e : e.children.map(c => find(c, test)).find(Boolean) || null;
const settled = async () => { for (let i = 0; i < 20; i++) await new Promise(setImmediate); };

/** `answers` maps a question to its answer, an Error, or a function of the league and a progress reporter. */
async function open(answers, now) {
  const body = new Element("body"), store = new Map(), timers = new Map(), questions = [], busy = [], look = { now: "phone" };
  for (const id of ["paper", "tab-nfl", "tab-college", "gear"]) { const e = new Element("div"); e.setAttribute("id", id); body.append(e); }
  let clock = now, ids = 0;
  class Clock extends Date { static now() { return clock; } }
  class Worker {
    async postMessage({ id, name, args }) {
      questions.push([name, ...args]);
      try {
        const answer = answers[name], reply = typeof answer === "function" ? await answer(args[0], (...progress) => this.onmessage({ data: { id, progress } })) : answer;
        if (reply instanceof Error) throw reply;
        this.onmessage({ data: { id, result: structuredClone(reply) } });
      } catch (error) { this.onmessage({ data: { id, error: error.message } }); }
    }
  }
  const page = {
    Element, Worker, Date: Clock, Intl, JSON, Math, Map, Set, WeakMap, WebAssembly, TextEncoder, TextDecoder, Uint8Array, performance, URL,
    console: { warn() {}, error() {} }, scrollY: 0, scrollTo() {},
    document: { visibilityState: "visible", getElementById: id => find(body, e => e.attributes.id === id), createElement: t => new Element(t), createElementNS: (_, t) => new Element(t) },
    localStorage: { getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) },
    katex: { render(tex, e) { e.append(tex); } },
    fetch: async () => ({ arrayBuffer: async () => fs.readFileSync(new URL("blood/stockpig.wasm", root)) }),
    setTimeout: (act, wait) => { timers.set(++ids, { act, at: clock + wait }); return ids; }, clearTimeout: id => timers.delete(id),
    Phone: { busy: on => busy.push(on), appearance: () => look.now, setAppearance: value => { look.now = value; } },
  };
  page.window = page;
  vm.runInNewContext(fs.readFileSync(new URL("android/app/src/main/assets/app.js", root), "utf8"), page);
  const text = () => page.document.getElementById("paper").textContent.replace(/(win chances) [\d.]+ ms/g, "$1").replace(/ +/g, " ");
  const press = async name => {
    const button = find(page.document.getElementById("paper"), e => e.tag === "button" && e.textContent.trim() === name);
    if (!button) return false;
    button.events.click({ stopPropagation() {} });
    await settled();
    return true;
  };
  await new Promise(done => setTimeout(done, 50));
  await settled();
  const all = (e, test) => e instanceof Element ? [...(test(e) ? [e] : []), ...e.children.flatMap(c => all(c, test))] : [];
  return {
    all: test => all(page.document.getElementById("paper"), test),
    async choose(label, value) {
      all(page.document.getElementById("paper"), e => e.tag === "label" && e.children[0] === label)[0].children[1].events.change({ target: { value: String(value) } });
      await settled();
    },
    text, press, questions, busy, look, find: test => find(body, test), back: () => page.goBack(),
    async gear() { page.document.getElementById("gear").events.click(); await settled(); return text(); },
    bar: () => ["tab-nfl", "tab-college", "gear"].map(id => page.document.getElementById(id).attributes).map(a => a["aria-current"] ?? a["aria-pressed"]),
    async tab(name) { page.document.getElementById("tab-" + name).events.click(); await settled(); return text(); },
    async pass(ms) { clock += ms; for (const [id, t] of [...timers]) if (t.at <= clock) { timers.delete(id); t.act(); } await settled(); },
  };
}

const now = Date.parse("2026-12-31T12:00:00Z"), results = {};
const quiet = { changed: false, problem: null, checked: now }, report = league => file[league];
const usual = { report, refresh: quiet, saveSettings: null, stop: null, estimate: { weeks: 0, seconds: 2 }, train: { seconds: 2 } };

// Both leagues, every page, and going back.
const app = await open(usual, now);
results.nfl = app.text();
results.order = app.all(e => e.attributes.role === "tab").map(e => e.textContent);
results.college = await app.tab("college");
await app.press("Team rankings");
results.sec_ranking = app.text();
await app.press("Survival report");
results.sec_report = app.text();
await app.tab("nfl");
results.nfl_report = app.text();
await app.press("Team rankings");
results.nfl_ranking = app.text();
results.back = [app.back(), app.text() === results.nfl, app.back()];
// Checks for new results come back every five minutes and never train.
await app.pass(6 * 60_000);
results.asked = app.questions.map(([name]) => name);

// Without a model there is a schedule and a button, and the rankings page says why it is empty.
const bare = Object.fromEntries(Object.entries(file).map(([name, d]) => [name, { ...d, record: undefined, games: undefined, rankings: null }]));
let trained = false;
const steps = [];
const first = await open({
  ...usual, report: league => (trained ? file : bare)[league], estimate: { weeks: 60, seconds: 80 },
  train: async (league, progress) => {
    progress(5, 61);
    steps.push(first.text());
    await first.gear();
    steps.push(first.text());
    await first.gear();
    trained = true;
    return { seconds: 80 };
  },
}, now);
results.untrained = first.text();
await first.press("Team rankings");
results.untrained_ranking = first.text();
await first.press("Survival report");
results.untrained_report = first.text();
await first.press("Train it in Settings");
await first.press("Train");
results.offer = [first.text(), first.questions.filter(([name]) => name === "train").length];
await first.press("Start");
for (let i = 0; i < 5; i++) await settled();
results.progress = steps;
results.after = [first.text(), await first.gear(), first.busy];

// A stopped or failed run says that the model in use is unchanged.
const stopped = await open({ ...usual, train: new Error("Stopped.") }, now);
await stopped.gear();
await stopped.press("Train");
const failed = await open({ ...usual, train: new Error("The phone doesn't have enough free memory for this.") }, now);
await failed.gear();
await failed.press("Train");
results.stopped = [stopped.text(), failed.text(), failed.busy, await failed.gear()];

// Stop while the time is still being worked out: nothing starts and no time is offered.
results.early = [];
for (const [weeks, takes] of [[0, 2], [60, 80]]) {
  let answer;
  const early = await open({ ...usual, estimate: () => new Promise(done => { answer = done; }) }, now);
  await early.gear();
  await early.press("Train");
  await early.press("Stop");
  answer({ weeks, seconds: takes });
  await settled();
  results.early.push([early.questions.some(([name]) => name === "train"), early.busy.includes(true), early.text().includes("This will take"),
    early.text().includes("Training stopped. The model in use hasn't changed"), await early.press("Train")]);
}

// The sentence about the last training agrees with the figures in it.
results.compared = [];
for (const [before, after] of [[7.484, 7.476], [7.486, 7.484], [7.2, 7.5]]) {
  const d = structuredClone(file.nfl);
  d.record.previous = { settings: d.settings, accuracy: { ...d.record.accuracy, MAE: before } };
  d.record.accuracy.MAE = after;
  results.compared.push(/The last training .*? (?:points|now)\./.exec(await (await open({ ...usual, report: league => league === "nfl" ? d : file[league] }, now)).gear())?.[0]);
}

// The app's settings open from either league, change the look at once and close again.
const own = await open(usual, now);
await own.press("Team rankings");
const reported = own.text(), bars = [own.bar()], page = await own.gear(), dark = own.find(e => e.tag === "input" && e.attributes.value === "dark");
const before = own.find(e => "checked" in e.attributes).attributes.value;
dark.events.change();
bars.push(own.bar());
results.settings = [page, before, own.look.now, own.back(), own.text() === reported, (await own.gear()) === page, (await own.gear()) === reported,
  (await own.gear()) === page, (await own.tab("nfl")) === reported, (await own.gear()) === page, (await own.tab("college")).includes("SEC Team Rankings")];
await own.gear();
results.bars = [...bars, own.bar()];

// The league pages say when training matters, and nothing about it otherwise.
const changed = structuredClone(file);
changed.nfl.changes = ["Settings changed since you trained."];
changed.nfl.settings = { ...changed.nfl.settings, history_games: 20 };
changed.college.changes = ["New results since you trained: 3 games."];
const stale = await open({ ...usual, report: league => changed[league] }, now);
results.stale = [stale.text(), await stale.tab("college")];

// While one league trains, the other's button waits.
let finish;
const both = await open({ ...usual, train: () => new Promise(done => { finish = done; }) }, now);
await both.gear();
await both.press("Train");
const trainButton = () => both.all(e => e.tag === "button" && e.textContent.trim() === "Train").at(-1).attributes;
results.waiting = ["disabled" in trainButton(), both.text().includes("NFL is training or testing now"), !(await both.gear()).includes("NFL is training or testing now"), both.text().includes("A new model is being trained")];
await both.gear();
finish({ seconds: 2 });
await settled();
results.waiting.push("disabled" in trainButton());

// Trying out settings: one trial, asked about first, then shown beside the current settings.
const trial_figures = (off, change, margin) => ({ games: 200, off, right: .6, brier: .22, change, margin });
const trial_row = (text, verdict, ...rows) => ({ id: text, text, verdict, settings: { ...file.nfl.settings, history_games: 20 }, figures: Object.fromEntries(["earlier", "check", "all", "2025", "2026"].map((key, i) => [key, trial_figures(...rows[Number(i === 1 || i === 4)])])) });
let tried = { trials: [], kept: 0 };
const bench = await open({
  ...usual, estimate: { weeks: 120, seconds: 80 }, trials: league => (league === "nfl" ? tried : { trials: [], kept: 0 }),
  backtest: () => {
    tried = {
      check: 2026, seasons: [2025, 2026], games: 400, tried: 7, kept: 3, old: 1, average: { earlier: 7.9, check: 7.8 }, line: { earlier: 7.2, check: null },
      trials: [trial_row("24 games back", "current", [7.5, 0, 0], [7.6, 0, 0]), trial_row("20 games back", "unconfirmed", [7.3, -.2, .1], [7.7, .1, .2]), trial_row("10 games back", "same", [7.49, -.01, .1], [7.5, -.1, .2])],
    };
    return null;
  },
  forgetTrials: () => { tried = { trials: [], kept: 0 }; return null; },
}, now);
await bench.gear();
await bench.press("Run backtest");
results.trials = [bench.text()];
await bench.press("Start");
results.trials.push(bench.text());
await bench.press("Use these settings");
results.trials.push(bench.text());
await bench.press("Clear all trials");
results.trials.push(bench.text());
results.trial_questions = bench.questions.filter(([name]) => ["estimate", "backtest", "train", "saveSettings", "forgetTrials"].includes(name));

// Searching for the best settings: an unfinished search, then the finished one.
const searched = (verdict, rest) => ({
  from: [2026, 1], to: [2026, 16], span: "2026 Week 1 to 2026 Week 16", settings: file.nfl.settings, chosen: { ...file.nfl.settings, history_games: 16 }, changed: false, top: 7.51,
  text: "16 games back", current_text: "24 games back", default_text: "24 games back", trials: [7.6, 7.7, 7.51].map(error => ({ settings: file.nfl.settings, error })),
  tried: 3, result: verdict && { verdict, frame: { games: 240, best: 7.52, current: 7.6, standard: 7.6, change: -.08, margin: .1 }, rest },
});
let hunted = searched(null);
const hunt = await open({
  ...usual, estimateSearch: { weeks: 20, seconds: 80 }, best: league => (league === "nfl" ? hunted : null),
  optimize: async (league, heard) => {
    heard(4, 20, { trial: 3, trials: 20, best: { text: "16 games back", error: 7.512 }, left: 42 });
    await settled();
    results.search_progress = hunt.text();
    results.search_page = await hunt.gear();
    await hunt.gear();
    hunted = searched("same", { games: 530, best: 7.5, current: 7.49, standard: 7.49, change: .01, margin: .04 });
    return null;
  },
}, now);
results.search = [await hunt.gear()];
await hunt.press("Optimize");
results.search.push(hunt.text());
await hunt.press("Start");
for (let i = 0; i < 9; i++) await settled();
results.search.push(hunt.text());
results.search_questions = hunt.questions.filter(([name]) => ["estimate", "estimateSearch", "optimize", "train", "saveSettings"].includes(name));

// Reads of what the phone keeps can fail: always, for a piece damaged when the power went, or for a moment.
const later = answer => { const request = {}; setTimeout(() => answer(request)); return request; };
const good = (request, value) => { request.result = value; request.onsuccess(); };
const saved = { files: { "college-plays-2025": { version: 0, rows: [1, 2] } }, held: {}, models: { a: "first", bad: "second", c: "third" }, settings: { nfl: { history_games: 12, half_life_games: 10, train_seasons: 5 } } };
const failures = { bad: Infinity };
const kinds = name => ({
  getAllKeys: () => later(request => good(request, Object.keys(saved[name]))),
  put: (value, key) => { saved[name][key] = value; },
  get: key => later(request => failures[key]-- > 0 ? (request.error = new Error("Failed to read"), request.onerror()) : good(request, saved[name][key])),
});
globalThis.indexedDB = { open: () => later(request => good(request, {
  transaction() { const change = { objectStore: kinds }; setTimeout(() => change.oncomplete?.()); return change; },
})) };
globalThis.postMessage = () => {};
globalThis.onmessage = null;
const wasm = fs.readFileSync(new URL("blood/stockpig.wasm", root));
globalThis.fetch = async path => ({ arrayBuffer: async () => wasm, json: async () => String(path).endsWith("index.json") ? { files: ["college-plays-2023"] } : {} });
const model = new URL("android/app/src/main/assets/model/", root), store = await import(new URL("store.js", model)), brain = await import(new URL("brain.js", model));
await new Promise(done => setTimeout(done, 100));
saved.files["college-plays-2025"].version = Number(/VERSION = (\d+)/.exec(fs.readFileSync(new URL("brain.js", model), "utf8"))[1]);
results.unreadable = [await store.all("models"), await store.get("models", "bad").catch(problem => problem instanceof store.Unreadable), await store.get("models", "none") ?? null];
// Once is made good by trying again; for longer, it is said and nothing is remembered as missing.
failures.nfl = 1;
results.moment = [await brain.settingsOf("nfl")];
failures.nfl = 3;
results.moment.push(await brain.settingsOf("nfl"), await brain.settingsOf("nfl"));
failures["college-plays-2025"] = 3;
results.rows = [await brain.rowsOf("college-plays-2025"), (await brain.rowsOf("college-plays-2025"))?.rows ?? null];
// A fresh download makes good a copy that can't be read, without a restart.
const plays = "college-plays-2024", ports = [], known = () => brain.anyUnread([plays]);
failures[plays] = Infinity;
saved.files[plays] = { version: 1, rows: [1] };
globalThis.postMessage = ({ hire, port }) => { if (hire) { ports.push(port); port.onmessage = ({ data: { id } }) => port.postMessage({ id, result: [[7]] }); } };
globalThis.fetch = async () => ({ json: async () => ({ state: "ok", etag: "new", size: 9, checked: 1 }) });
results.recovered = [await brain.rowsOf(plays), known()];
const said = { changed: false, problem: null, checked: 0 };
await brain.update("college", plays, false, said);
results.recovered.push(said.changed, said.problem, (await brain.rowsOf(plays)).rows, known());
// So does the copy shipped with the app, once the server says it is the current one, even if it was asked today.
const shipped = "college-plays-2023";
failures[shipped] = Infinity;
saved.files[shipped] = { version: 1, rows: [1] };
saved.settings["looked-" + shipped] = Date.now();
globalThis.fetch = async path => ({ json: async () => String(path).startsWith("../pack/") ? { etag: "same", rows: [[8]] } : { state: "ok", etag: "same", size: 9, checked: 1 } });
results.confirmed = [(await brain.rowsOf(shipped)).rows, brain.anyUnread([shipped])];
await brain.update("college", shipped, true, said);
results.confirmed.push(brain.anyUnread([shipped]), (await brain.rowsOf(shipped)).rows, saved.files[shipped]);
ports.forEach(port => port.close());
const lost = structuredClone(file);
lost.nfl.settings_lost = true;
results.lost = await (await open({ ...usual, report: league => lost[league] }, now)).gear();

// One game's graphs: picked from the list box or the table, and kept while the app is open.
const game = await open(usual, now), shownGame = () => game.all(e => e.tag === "b" && / at Team/.test(e.textContent))[0]?.textContent.trim();
const figures = () => game.all(e => e.tag === "svg" && /^Chance of each/.test(e.attributes["aria-label"])).map(e => e.attributes["aria-label"]);
results.graphs = [shownGame(), figures()];
await game.choose("Game", 1);
results.graphs.push(shownGame());
await game.press("Team rankings");
await game.press("Score Predictor");
results.graphs.push(shownGame());
await game.tab("college");
await game.tab("nfl");
results.graphs.push(shownGame());
game.all(e => e.tag === "button" && /^Graphs for/.test(e.attributes["aria-label"] || ""))[0].events.click({ stopPropagation() {} });
results.graphs.push(shownGame());
// The bars of each graph, from the table under it, add up to the whole, and the margin's to the win chance.
const bar = e => e.tag === "rect" && /-fill$/.test(e.attributes.class || "");
results.heights = game.all(e => e.tag === "svg" && /^Chance of each/.test(e.attributes["aria-label"])).map(svg => {
  const rects = svg.children.filter(e => e instanceof Element && bar(e)), sum = name => rects.filter(e => e.attributes.class === name).reduce((n, e) => n + +e.attributes.height, 0);
  return ["away-fill", "tie-fill", "home-fill"].map(sum);
});
results.game = game.text();
// Tapping the highest bar's place reads its chance, for the team above the axis and the one below it.
const shared = game.all(e => e.tag === "svg" && /^Chance of each score/.test(e.attributes["aria-label"]))[0], drawn = shared.children.filter(e => e instanceof Element);
results.taps = ["away", "home"].map(side => {
  const tallest = drawn.filter(e => e.attributes.class === side + "-fill").reduce((a, b) => +b.attributes.height > +a.attributes.height ? b : a);
  const hit = drawn.filter(e => e.events.click && Math.abs(e.attributes.x - tallest.attributes.x + 1) < .01)[side === "away" ? 0 : 1];
  hit.events.click();
  return /Team \w+ scores \d+ to \d+: [\d.]+%|\w+ scores \d+ to \d+: [\d.]+%/.exec(game.text())?.[0];
});

// A finished game shows its final score; a week without games gives way to the next that has some.
const over = structuredClone(file), gap = structuredClone(file);
over.nfl.games[0].final = [31, 10];
results.over = (await open({ ...usual, report: league => over[league] }, now)).text();
gap.college.games = gap.college.games.filter(g => g.week === 18);
const later_week = await open({ ...usual, report: league => gap[league] }, now);
results.gap = await later_week.tab("college");
gap.college.games = [];
results.none = await (await open({ ...usual, report: league => gap[league] }, now)).tab("college");

// The bowls and playoffs: every game to come, whatever its week, then the finished ones and the rounds without teams.
const bowls = structuredClone(file), [first_bowl, second_bowl, semifinal, last_bowl] = bowls.college.games;
Object.assign(first_bowl, { final: [21, 14], bowl: "Citrus Bowl", neutral: true });
Object.assign(second_bowl, { bowl: "Gator Bowl", neutral: true });
Object.assign(semifinal, { bowl: "Playoff semifinal, Rose Bowl", neutral: true });
Object.assign(last_bowl, { bowl: "Liberty Bowl", neutral: true });
bowls.college.rules.last_week = 13;
bowls.college.last_plan_week = 13;
bowls.college.past = [{ ...first_bowl, season: 2026, week: 16, game_id: "early", bowl: "Sun Bowl", expected: null, final: null, kickoff: "2026-12-20T18:00Z" }];
Object.assign(first_bowl, { sec: false, playoff: true });
Object.assign(second_bowl, { sec: true, playoff: false });
bowls.college.games.forEach(game => { game.regular = false; });
bowls.college.postseason = { undecided: [{ round: "Playoff semifinal", games: 1, kickoff: null }] };
const season_end = await open({ ...usual, report: league => bowls[league] }, now);
results.bowls = [await season_end.tab("college")];
await season_end.press("Survival report");
results.bowls.push(season_end.text());
await season_end.press("bowls and playoffs");
results.bowls.push(season_end.text());
results.shown = [];
for (const kind of ["SEC", "Playoff"]) { await season_end.press(kind); results.shown.push(season_end.text()); }

// Looking back: the week before, the last Super Bowl, and back to now.
const lookback = await open(usual, now), at_first = lookback.text(), marks = () => lookback.all(e => e.tag === "svg" && /^Chance of each/.test(e.attributes["aria-label"]))
  .map(svg => svg.children.filter(e => e instanceof Element && e.attributes.class === "actual").length);
await lookback.choose("Week", 16);
results.weeks = [lookback.text(), lookback.text().split("How it did")[1].split("Point distributions")[0]];
await lookback.choose("Season", 2025);
results.weeks.push(lookback.text(), marks());
await lookback.choose("Season", 2026);
results.weeks.push(lookback.text(), at_first);

// Two equal teams at a neutral site have equal chances, whatever the past errors of home sides.
const level = structuredClone(file);
Object.assign(level.nfl.games[0], { neutral: true, regular: false, expected: [20, 20] });
const levelled = await open({ ...usual, report: league => level[league] }, now);
results.even = levelled.look && /Wins .*?(\d+)% .*?(\d+)%/.exec(levelled.text()).slice(1, 3).map(value => value / 100);

// A model from an earlier version of the app isn't described as if it were this version's.
const aged = structuredClone(file);
aged.nfl.old_method = true;
results.aged = (await open({ ...usual, report: league => aged[league] }, now)).text();

// Between two rounds of the playoffs, and after the last.
results.between = [];
for (const more of [{ waiting: "Wild Card", over: false }, { waiting: null, over: true }]) {
  const pause = structuredClone(file);
  Object.assign(pause.nfl, more);
  pause.nfl.games = pause.nfl.games.filter(g => g.week === 17).map(g => ({ ...g, final: [20, 10] }));
  results.between.push((await open({ ...usual, report: league => pause[league] }, now)).text());
}

// The NFL's playoffs in the selector: before the bracket, with two rounds under way, after the Super Bowl, and last season's.
results.playoffs = [];
const bracket = await open(usual, now), options = () => bracket.all(e => e.tag === "option").map(e => e.textContent);
results.playoff_options = options();
await bracket.choose("Week", 100);
results.playoffs.push(bracket.text());
await bracket.choose("Week", 22);
results.playoffs.push(bracket.text());
await bracket.choose("Season", 2025);
results.playoffs.push(bracket.text());
const staged = async (week, games, missing, over = false) => {
  const stage = structuredClone(file), rows = stage.nfl.games;
  Object.assign(stage.nfl, { week, over, games: games.map(([number, final], i) => ({ ...rows[i], week: number, regular: false, neutral: number === 22, final })) });
  stage.nfl.rounds[2026].forEach((round, i) => { round[2] = missing[i]; });
  return (await open({ ...usual, report: league => stage[league] }, now)).text();
};
results.playoffs.push(await staged(19, [[19, [20, 17]], [19, null], [20, null]], [0, 3, 2, 1]), await staged(22, [[22, [20, 17]]], [0, 0, 0, 0], true));

// What counts as a predicted game, and what the playoff rounds are called.
const league_model = await import(new URL("college.js", model));
const listed = (week, home, away, bowl, more) => ({ season: 2026, id: week * 1000 + home + away, week, home, away, home_team: "H" + home, away_team: "A" + away, sec: [home === 333, false], score: [null, null], start: week * 6048e5, neutral: true, bowl, fbs: [true, true], ...more });
const cfp = "College Football Playoff ", season_games = [
  listed(15, 333, 900), listed(17, 901, 902, cfp + "First Round Game", { score: [7, 3], completed: true }), listed(18, 901, 903, cfp + "Quarterfinal at the Rose Bowl Presented by X"),
  listed(18, 904, 905, "Lower-division bowl", { fbs: [true, false] }), listed(19, 333, 906, "Citrus Bowl"), listed(20, -1, -2, cfp + "Semifinal at the Fiesta Bowl", { home_team: "TBD" }),
];
results.looked_back = league_model.pastGames({ season: 2026, week: 18, games: season_games }, { [season_games[1].id]: [20, 10, 30], [season_games[0].id]: [20, 10, 5] });
const older = [[2026, 700, "New name"], [2025, 700, "Old name"], [2025, 2628, "TCU"]].map(([season, id, name]) => ({ ...listed(19, id, 901, "Alamo Bowl", { home_team: name, away_team: "Other" }), season }));
results.names = league_model.others({ season: 2026, week: 18, games: older });
const summed = week => league_model.postseason({ season: 2026, week, games: season_games });
results.postseason = [season_games.map(league_model.predictedGame), summed(15), summed(18),
  [cfp + "Quarterfinal at the Rose Bowl Presented by X", cfp + "National Championship Presented by AT&T", cfp + "First Round Game", "Las Vegas Bowl Presented by AWM"].map(league_model.bowlName)];

// Offline: the last good copy stays and says so.
const alone = await open({ ...usual, refresh: { changed: false, problem: "no connection", checked: 0 } }, now);
results.offline = [alone.text(), await alone.gear()];
results.damaged = (await open({ ...usual, report: new Error("There is no schedule yet.") }, now)).text();

// Kickoff passes while the page stays open.
const soon = structuredClone(file);
for (const g of soon.nfl.games) { g.final = null; g.kickoff = new Date(now + (g.week === soon.nfl.week ? 2000 : 7 * 86400000)).toISOString(); }
const live = await open({ ...usual, report: league => soon[league] }, now);
await live.press("Survival report");
const plan = () => /For the pick'em, take .*? in (Week \d+)/.exec(live.text())?.[1] ?? null;
results.kickoff = [plan()]; await live.pass(1000); results.kickoff.push(plan()); await live.pass(1100); results.kickoff.push(plan());

// A favourite that has never lost in the sample is still not certain.
const sure = structuredClone(file);
for (const g of sure.nfl.games) g.expected = [900, 100];
const certain = await open({ ...usual, report: league => sure[league] }, now);
results.sure = certain.text();
await certain.press("Survival report");
results.sure += certain.text();

process.stdout.write(JSON.stringify(results));
