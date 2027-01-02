// Runs the phone app's page (see page.mjs). stdin: {nfl, college} reports as model/brain.js makes them.
// stdout: JSON results that test_phone_page.py checks.
import fs from "node:fs";
import { Element, open, settled } from "./page.mjs";

const root = new URL("../", import.meta.url);
const file = JSON.parse(fs.readFileSync(0, "utf8"));

const now = Date.parse("2026-12-31T12:00:00Z"), results = {};
const quiet = { changed: false, problem: null, checked: now }, report = league => file[league];
const usual = { report, refresh: quiet, saveSettings: null, stop: null, estimate: { weeks: 0, seconds: 2 }, train: { seconds: 2 } };

// Refresh stands in each league's part of Settings: opens them, presses it, and gives that part's line.
const line = (app, league) => app.find(e => e.attributes.id === "fresh-" + league).textContent.replace(/\s+/g, " ");
const pressRefresh = async (app, league = "nfl") => {
  if (!app.all(e => e.attributes.id === "fresh-" + league).length) await app.gear();
  const button = app.all(e => e.attributes.id === "fresh-" + league)[0].children.find(e => e.tag === "button");
  if ("disabled" in button.attributes) return false;
  button.events.click();
  await settled();
  return line(app, league);
};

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
  text: "16 games back", current_text: "24 games back", default_text: "24 games back", at: 1, counted: 208,
  trials: [[7.6, 24, .66], [7.7, 30, .7], [7.51, 16, .64]].map(([error, history_games, winners]) => ({ settings: { ...file.nfl.settings, history_games }, error, winners, text: `${history_games} games back` })),
  tried: 3, result: verdict && { verdict, frame: { games: 240, best: 7.52, current: 7.6, standard: 7.6, change: -.08, margin: .1, winners: { games: 240, best: .65, current: .66, standard: .66, change: -.01, margin: .031 } }, rest },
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
    hunted = searched("same", { games: 530, best: 7.5, current: 7.49, standard: 7.49, change: .01, margin: .04, winners: { games: 530, best: .64, current: .63, standard: .63, change: .01, margin: null } });
    return null;
  },
}, now);
results.search = [await hunt.gear()];
await hunt.press("Optimize");
results.search.push(hunt.text());
await hunt.press("Start");
for (let i = 0; i < 9; i++) await settled();
results.search.push(hunt.text());
// Both graphs: a tap on the second one's first dot, another axis, and a search from before winners were counted.
const plots = () => hunt.all(e => e.tag === "svg" && /for each of 3 trials/.test(e.attributes["aria-label"] || ""));
const drawing = () => plots().map(svg => [svg.attributes["aria-label"], ...["trial", "current", "found", "best"].map(kind => svg.children.filter(e => e instanceof Element && e.attributes.class === kind).map(e => Number(e.attributes.cx ?? /M([\d.]+)/.exec(e.attributes.d)[1])))]);
results.graphs_of_search = [drawing()];
plots()[1].events.click({ clientX: 60, clientY: 90 });
results.graphs_of_search.push(hunt.text());
await hunt.choose("Along the bottom", "history_games");
results.graphs_of_search.push(drawing(), hunt.text());
const counted = hunted;
hunted = structuredClone(counted);
hunted.trials.forEach(trial => { delete trial.winners; });
delete hunted.counted;
delete hunted.result.frame.winners;
delete hunted.result.rest.winners;
const aged_search = await open({ ...usual, best: league => (league === "nfl" ? hunted : null) }, now);
results.graphs_of_search.push(await aged_search.gear());
// The licences are read when opened, and stay after closing and opening again.
const licences = () => aged_search.all(e => e.tag === "details" && e.children[0]?.textContent === "Licences")[0];
results.licences = [licences().textContent];
for (const open of [true, false, true]) { licences().events.toggle({ target: { open } }); await settled(); results.licences.push(licences().textContent); }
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

// A season's last bowls are in the next calendar year. Noon, so the date is the same in every American time zone.
const january = structuredClone(bowls);
january.college.past = [["a", 2025, 16, "2025-12-20T18:00Z"], ["b", 2025, 18, "2025-12-30T18:00Z"], ["c", 2025, 18, "2026-01-02T18:00Z"], ["d", 2025, 20, "2026-01-19T18:00Z"], ["e", 2026, 15, "2027-01-02T18:00Z"]]
  .map(([game_id, season, week, kickoff]) => ({ ...first_bowl, game_id, season, week, kickoff, expected: [24, 20], final: [21, 14], seen: 25 }));
const new_year = await open({ ...usual, report: league => january[league] }, now);
await new_year.tab("college");
results.new_year = [];
for (const [season, week] of [[2025, 16], [2025, 18], [2025, 20], [2026, 15]]) {
  await new_year.choose("Season", season);
  await new_year.choose("Week", week);
  results.new_year.push(new_year.text().split("Uses the model")[0]);
}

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

// One game that can't be worked out, and then none that can: everything else is still there.
results.broken = [];
for (const spoil of [d => { d.games[0].expected = [5000, 10]; }, d => { d.errors = [["x", 1]]; }]) {
  const spoilt = structuredClone(file);
  spoil(spoilt.nfl);
  const app_page = await open({ ...usual, report: league => spoilt[league] }, now), texts = [app_page.text()];
  for (const name of ["Team rankings", "Survival report"]) { await app_page.press(name); texts.push(app_page.text()); }
  await app_page.press("Open Settings");
  results.broken.push([...texts, app_page.text()]);
}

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

// A game under way, one that is over at ESPN and one that is put off, in both leagues' ways of listing games.
const scores = structuredClone(file), noon = Date.parse("2026-12-31T20:00:00Z");
Object.assign(scores.nfl.games[0], { kickoff: "2026-12-31T18:00Z" });
Object.assign(scores.nfl.games[1], { kickoff: "2026-12-31T15:00Z" });
const teams = scores.nfl.games.map(game => [game.home, game.away]), entry = (more, which = 0) => ({ teams: teams[which], at: noon, kickoff: 1, score: [21, 14], live: true, over: false, stop: false, text: "3rd quarter, 6:59 left", ...more }), [one, other] = scores.nfl.games.map(game => game.game_id);
const game_lines = app => app.all(e => e.tag === "svg" && /^Chance of each/.test(e.attributes["aria-label"])).map(svg => ["live", "actual"].map(kind => svg.children.filter(e => e instanceof Element && e.attributes.class === kind).length));
let fed = { failed: false, asked: true, games: { [one]: entry(), [other]: entry({ live: false, over: true, stop: true, score: [20, 23], text: "final, after overtime" }, 1) } };
const watching = await open({ ...usual, refresh: { ...quiet, checked: noon }, report: league => scores[league], liveScores: league => (league === "nfl" ? fed : { games: {}, failed: false }) }, noon);
results.live = [watching.text(), game_lines(watching)];
await watching.choose("Game", 1);
results.live.push(watching.text(), game_lines(watching));
await watching.press("Team rankings");
results.live.push(watching.text());
await watching.press("Survival report");
results.live.push(watching.text());
await watching.press("Score Predictor");
// The phone slept: the old score is no longer live. Then the feed fails.
await watching.choose("Game", 0);
results.live.push(watching.text());
fed = { ...fed, failed: true };
results.live_news = [await pressRefresh(watching)];
await watching.gear();
results.live.push(watching.text());
fed = { failed: false, asked: true, games: { [one]: entry({ live: false, stop: true, score: null, text: "postponed" }) } };
results.live_news.push(await pressRefresh(watching));
await watching.gear();
results.live.push(watching.text());
results.live_questions = watching.questions.filter(([name]) => name === "liveScores");
// The feed isn't asked about the league that isn't shown.
const bowl_scores = structuredClone(bowls);
bowl_scores.college.games[1].kickoff = "2026-12-31T18:00Z";
const bowl_page = await open({ ...usual, report: league => bowl_scores[league], liveScores: league => (league === "college" ? { failed: false, games: { [bowl_scores.college.games[1].game_id]: entry({ teams: [bowl_scores.college.games[1].home, bowl_scores.college.games[1].away] }) } } : { games: {} }) }, noon);
results.live_bowls = await bowl_page.tab("college");
// The last bowl is under way: the season isn't over yet.
const final_bowl = structuredClone(bowl_scores);
final_bowl.college.games = final_bowl.college.games.slice(1, 2);
final_bowl.college.postseason.undecided = [];
results.final_bowl = await (await open({ ...usual, report: league => final_bowl[league], liveScores: { failed: false, games: { [final_bowl.college.games[0].game_id]: entry({ teams: [final_bowl.college.games[0].home, final_bowl.college.games[0].away] }) } } }, noon)).tab("college");
// The teams of a listed game changed since ESPN was asked.
results.swapped = (await open({ ...usual, report: league => scores[league], liveScores: { failed: false, games: { [one]: entry({ teams: [...teams[0]].reverse() }) } } }, noon)).text();
// The person leaves Settings, for either league, while the button's answer is on its way.
results.left = [];
for (const away of [page => page.tab("college"), page => page.tab("nfl")]) {
  let answered;
  const leaving = await open({ ...usual, refresh: (league, tell, pressed) => (pressed ? new Promise(done => { answered = done; }) : quiet), liveScores: { games: {}, failed: false } }, noon);
  await pressRefresh(leaving);
  await away(leaving);
  const before = leaving.questions.length;
  answered(quiet);
  await settled();
  results.left.push(leaving.questions.slice(before));
}

// The button: what it says for each outcome, and that it waits while it asks and never trains.
results.pressed = [];
const later_on = now + 3_600_000, said_now = { changed: false, problem: null, checked: now, asked: 2, until: 0, results: 0 };
for (const answer of [{ ...said_now, changed: true, results: 2 }, { ...said_now, changed: true }, said_now, { ...said_now, asked: 0 }, { ...said_now, problem: "no connection" }, { ...said_now, asked: 0, problem: "the server is busy (429)", until: later_on }]) {
  const pressing = await open({ ...usual, refresh: (league, tell, pressed) => (pressed ? answer : quiet), liveScores: { games: {}, failed: false } }, now);
  const said = [await pressRefresh(pressing), line(pressing, "college")], texts = [await pressing.gear()];
  for (const name of ["Team rankings", "Survival report"]) { await pressing.press(name); texts.push(pressing.text()); }
  results.pressed.push([said, texts, pressing.questions.filter(([name]) => !["report", "refresh", "liveScores", "trials", "best"].includes(name)).length]);
}
let reply;
const busy_page = await open({ ...usual, refresh: (league, tell, pressed) => (pressed ? new Promise(done => { reply = done; }) : quiet), liveScores: { games: {}, failed: false } }, now);
await pressRefresh(busy_page);
const button = busy_page.all(e => e.tag === "button" && /^Checking/.test(e.textContent))[0];
results.pressing = ["disabled" in button.attributes, await pressRefresh(busy_page)];
reply(said_now);
await settled();
results.pressing.push(busy_page.text().includes("Nothing new."), await pressRefresh(busy_page) !== false);

// Offline from the start: what the button says replaces "Checking".
const cut_off = await open({ ...usual, refresh: { ...said_now, checked: 0, problem: "no connection" }, liveScores: { games: {}, failed: false } }, now);
results.cut_off = await pressRefresh(cut_off);

// College rankings by group: nothing is worked out before it is chosen, and the choice stays.
const sized = structuredClone(file), ids = Array.from({ length: 60 }, (_, i) => `T${i}`), base = sized.college.rankings;
sized.college.groups = [["all", 60], ["Big Ten", 4], ["SEC", 4]];
sized.college.week_names[17] = "Week 17";
const everyone = {
  ...base, columns: { "All games": Object.fromEntries(ids.map(id => [id, "9-3"])) }, names: Object.fromEntries(ids.map((id, i) => [id, { name: `School ${i}`, conference: i % 2 ? "Big Ten" : "SEC" }])),
  errors: [["all", 1800, 10.26], ["Big Ten", 400, 11.04], ["SEC", 420, 9.01]],
  rows: ids.map((team, i) => ({ ...base.rows[0], team, rank: i + 1, margin: 30 - i, against: Object.fromEntries(ids.filter(id => id !== team).map(id => [id, [20, 10]])) })),
  yardsticks: [{ ...base.yardsticks[0], name: "AP poll", where: "AP poll", places: Object.fromEntries(ids.map((id, i) => [id, i < 25 ? 25 - i : null])), shown: Object.fromEntries(ids.map((id, i) => [id, i < 25 ? String(25 - i) : "unranked"])) }],
};
let deliver, refuse = true;
const choosing = await open({ ...usual, report: league => sized[league], groupRanking: (league, tell, group) => (group === "all" ? new Promise(done => { deliver = done; }) : refuse ? Error("the phone is out of memory.") : { ...everyone, rows: everyone.rows.slice(0, 4) }) }, now);
await choosing.tab("college");
await choosing.press("Team rankings");
const grouped = () => choosing.questions.filter(([name]) => name === "groupRanking").map(([, , group]) => group);
results.groups = { sec: choosing.text(), before: grouped().length };
await choosing.choose("Teams", 0);
results.groups.waiting = choosing.text();
deliver(everyone);
await settled();
results.groups.all = choosing.text();
const visible = () => choosing.all(e => e.tag === "tr" && !e.hidden && /School/.test(e.textContent) && /open-me/.test(e.attributes.class)).length;
const field = choosing.find(e => e.attributes.id === "find-team"), none = choosing.all(e => /^No team or conference/.test(e.textContent))[0];
results.groups.found = [visible()];
for (const text of ["school 7", "big ten", "nobody", ""]) { field.events.input({ target: { value: text } }); results.groups.found.push([visible(), !!none.hidden]); }
// A refresh brings a result: the old order stays, marked, until the new one is there.
const renewed = await open({ ...usual, refresh: (league, tell, pressed) => (pressed ? { ...said_now, changed: true, results: 1 } : quiet), liveScores: { games: {}, failed: false }, report: league => sized[league], groupRanking: () => new Promise(done => { deliver = done; }) }, now);
await renewed.tab("college");
await renewed.press("Team rankings");
await renewed.choose("Teams", 0);
deliver(everyone);
await settled();
results.groups.news = await pressRefresh(renewed, "college");
await renewed.gear();
results.groups.updating = [renewed.text()];
deliver(everyone);
await settled();
results.groups.updating.push(renewed.text());
await choosing.press("Survival report");
await choosing.press("Team rankings");
results.groups.asked = grouped();
await choosing.choose("Teams", 1);
results.groups.failed = choosing.text();
refuse = false;
await choosing.press("Try again");
results.groups.again = choosing.text();

// Kickoff passes while the page stays open.
const soon = structuredClone(file);
for (const g of soon.nfl.games) { g.final = null; g.kickoff = new Date(now + (g.week === soon.nfl.week ? 2000 : 7 * 86400000)).toISOString(); }
const live = await open({ ...usual, report: league => soon[league] }, now);
await live.press("Survival report");
const plan = () => /For the pick'em, take .*? in (Week \d+)/.exec(live.text())?.[1] ?? null;
results.kickoff = [plan()]; await live.pass(1000); results.kickoff.push(plan()); await live.pass(1100); results.kickoff.push(plan());

// Each team's assumed quarterback, and choosing another.
const passing = await open({ ...usual, chooseStarter: null }, now), since = passing.questions.length;
results.starters = { text: passing.text() };
await passing.choose("N0 quarterback", "a1");
await passing.choose("N1 quarterback", "b1");
results.starters.asked = passing.questions.slice(since);
const off = structuredClone(file);
for (const g of off.nfl.games) g.kickoff = new Date(now - 60_000).toISOString();
results.starters.started = (await open({ ...usual, report: league => off[league] }, now)).text();
const ahead = structuredClone(file);
ahead.nfl.old_method = true;
for (const g of ahead.nfl.games) delete g.passers;
const earlier = await open({ ...usual, report: league => ahead[league] }, now);
results.starters.old = earlier.text();
results.starters.old_settings = await earlier.gear();

// A favourite that has never lost in the sample is still not certain.
const sure = structuredClone(file);
for (const g of sure.nfl.games) g.expected = [900, 100];
const certain = await open({ ...usual, report: league => sure[league] }, now);
results.sure = certain.text();
await certain.press("Survival report");
results.sure += certain.text();

process.stdout.write(JSON.stringify(results));
