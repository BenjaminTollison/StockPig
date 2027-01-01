// Runs the phone's model/brain.js on the shipped files with a made-up phone around it: storage in memory
// and quick stand-ins for the forests. For tests/test_phone_trials.py.
import fs from "node:fs";

const assets = new URL("../android/app/src/main/assets/", import.meta.url), pack = new URL("../android/pack/", import.meta.url);
const kept = { files: {}, held: {}, models: {}, settings: {} }, broken = new Set(), writes = [];
let onWrite = () => {}, asked = 0, grown = 0, stopped = false;
const later = answer => { const request = {}; setImmediate(() => answer(request)); return request; };
const good = (request, value) => { request.result = value; request.onsuccess(); };
const kinds = kind => ({
  getAllKeys: () => later(request => good(request, Object.keys(kept[kind]))),
  put: (value, key) => { kept[kind][key] = structuredClone(value); writes.push(key); onWrite(key, value); },
  delete: key => { delete kept[kind][key]; },
  get: key => later(request => broken.has(key) ? (request.error = new Error("Failed to read"), request.onerror()) : good(request, kept[kind][key])),
});
globalThis.indexedDB = { open: () => later(request => good(request, {
  transaction() { const change = { objectStore: kinds }; setImmediate(() => change.oncomplete?.()); return change; },
})) };
globalThis.fetch = async path => {
  const name = String(path);
  if (name.startsWith("/remote/")) return { json: async () => ({ state: "failed", problem: "no connection", checked: 0 }) };
  const file = name.endsWith("stockpig.wasm") ? new URL("../blood/stockpig.wasm", import.meta.url) : new URL(name.replace("../pack/", ""), pack);
  return { arrayBuffer: async () => fs.readFileSync(file), json: async () => JSON.parse(fs.readFileSync(file)) };
};
console.warn = () => {};
// A guess that depends a little on the inputs, so that settings differ.
const grow = ({ y, asked: x, rules }) => {
  const n = y.length, width = x.length / (Math.round(x.length / 17) || 1), centre = y.reduce((sum, value) => sum + value, 0) / n, out = new Float64Array(Math.round(x.length / width));
  grown++;
  return { predicted: out.map((_, i) => centre + 3 * Math.sin(x[Math.floor(i * width)] + rules.trees)) };
};
globalThis.onmessage = null;
const waiting = new Map();
globalThis.postMessage = message => {
  if (message.hire) {
    message.port.onmessage = ({ data: { id, job } }) => message.port.postMessage({ id, result: grow(job) });
    return;
  }
  if (message.fire || message.progress) return;
  const { resolve, reject } = waiting.get(message.id);
  if (message.error) reject(new Error(message.error)); else resolve(message.result);
};
/** The brain as after the app was opened again: it reads everything kept anew. */
async function open() {
  await import(new URL(`model/brain.js?${++asked}`, assets));
  const hear = globalThis.onmessage;
  return (name, ...args) => new Promise((resolve, reject) => { const id = ++asked; waiting.set(id, { resolve, reject }); hear({ data: { id, name, args } }); });
}
const failure = promise => promise.then(() => null, error => error.message);

const out = {}, trial = { history_games: 16, half_life_games: 3, train_seasons: 3 }, frame = { from: [2026, 1], to: [2026, 16], budget: 8, earlier: false };
// The search also learns from seasons that the app would download. Nothing is known of them here.
const { layoutOf } = await import(new URL("model/files.js", assets));
for (const year of [2017, 2018, 2019]) kept.files["nfl-plays-" + year] = { version: layoutOf("nfl-plays-" + year), etag: "x", rows: [] };
let ask = await open();
kept.settings.nfl = { history_games: 24, half_life_games: 6, train_seasons: 3 };
const before = structuredClone(kept.settings.nfl);

// A backtest, and what stays of it.
await ask("backtest", "nfl", trial);
const first = await ask("trials", "nfl");
out.backtest = { trials: first.trials.length, old: first.old, tried: first.tried, verdicts: first.trials.map(each => each.verdict) };
await ask("forgetTrials", "nfl", first.trials.find(each => each.verdict !== "current").id);
await ask("backtest", "nfl", { ...trial, history_games: 10 });
out.removed = await ask("trials", "nfl").then(found => [found.trials.length, found.tried]);

// A list that can't be read is neither shown as empty nor replaced.
broken.add("trials-nfl");
const list = JSON.stringify(kept.settings["trials-nfl"]);
out.unreadable = [(await ask("trials", "nfl")).unreadable, await failure(ask("backtest", "nfl", trial)), JSON.stringify(kept.settings["trials-nfl"]) === list];
broken.clear();

// Stop, while the last answer is being stored.
onWrite = key => { if (!stopped && key !== "trials-nfl") { stopped = true; ask("stop"); } };
out.stopped = [await failure(ask("backtest", "nfl", { ...trial, history_games: 31 })), JSON.stringify(kept.settings["trials-nfl"]) === list];
onWrite = () => {};

// A search, then the same one with everything known already, stopped after its second trial.
await ask("optimize", "nfl", frame);
const whole = await ask("best", "nfl");
out.search = { trials: whole.trials.length, verdict: whole.result.verdict, corrected: whole.corrected, tried: whole.tried };
const again = async limit => {
  const lengths = [], count = grown;
  let over = false;
  onWrite = (key, value) => {
    if (key !== "best-nfl") return;
    lengths.push(value.result ? "result" : value.trials.length);
    if (value.trials.length === limit && !over) { over = true; ask("stop"); }
  };
  const why = await failure(ask("optimize", "nfl", frame));
  onWrite = () => {};
  return [why, lengths, grown - count];
};
out.finished_stays = await again(0);
delete kept.settings["best-nfl"];
out.stop_when_known = await again(3);
out.longer_stays = await again(5);

// A new search, stopped after its fourth trial: what it tried counts.
delete kept.settings["best-nfl"];
delete kept.settings["tried-nfl"];
const early = { ...frame, to: [2026, 12] };
onWrite = (key, value) => { if (key === "best-nfl" && value.trials.length === 4) ask("stop"); };
await failure(ask("optimize", "nfl", early));
onWrite = () => {};
out.counted = [kept.settings["best-nfl"].trials.length, kept.settings["tried-nfl"].names.length];
broken.add("tried-nfl");
out.ledger = [(await ask("trials", "nfl")).unreadable, await failure(ask("optimize", "nfl", early)), kept.settings["tried-nfl"].names.length];
broken.clear();
await ask("optimize", "nfl", early);

// Corrections: to a future game, then to a past score. Then the same trials aren't compared any more.
const games = JSON.parse(fs.readFileSync(new URL("nfl-games.json", pack)));
const correct = async change => {
  const rows = structuredClone(games.rows);
  change(rows);
  kept.files["nfl-games"] = { version: layoutOf("nfl-games"), etag: "x", rows };
  ask = await open();
  const found = await ask("trials", "nfl");
  return [found.trials.length, found.old, found.kept, (await ask("best", "nfl")).corrected];
};
out.future = await correct(rows => { rows.findLast(game => game.home_score === null).spread_line = 9; });
// A week after the time frame has no part in the search, but the best settings are checked on it.
out.check_week = await correct(rows => { rows.find(game => game.season === 2026 && game.week === 13).home_score += 30; });
// A season that only some of the trials learned from.
out.old_season = (await correct(rows => { rows.find(game => game.season === 2018 && game.week === 13).home_score += 30; }))[3];
out.past = await correct(rows => { rows.find(game => game.season === 2025 && game.week === 5).home_score += 7; });
out.cleared = await ask("forgetTrials", "nfl", null).then(() => ask("trials", "nfl")).then(found => found.kept);
out.untouched = [JSON.stringify(kept.settings.nfl) === JSON.stringify(before), Object.keys(kept.models).length];
process.stdout.write(JSON.stringify(out));
process.exit(0);
