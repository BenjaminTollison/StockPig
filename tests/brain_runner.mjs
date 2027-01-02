// Backtests and searches in the phone's model/brain.js (see brain.mjs), with quick stand-ins for the
// forests. For tests/test_phone_trials.py.
import fs from "node:fs";

import { assets, broken, kept, open, pack, phone } from "./brain.mjs";

let grown = 0, stopped = false;
// A guess that depends a little on the inputs, so that settings differ.
const grow = ({ y, asked: x, rules }) => {
  const n = y.length, width = x.length / (Math.round(x.length / 17) || 1), centre = y.reduce((sum, value) => sum + value, 0) / n, out = new Float64Array(Math.round(x.length / width));
  grown++;
  return { predicted: out.map((_, i) => centre + 3 * Math.sin(x[Math.floor(i * width)] + rules.trees)) };
};
phone.grow = grow;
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
phone.onWrite = key => { if (!stopped && key !== "trials-nfl") { stopped = true; ask("stop"); } };
out.stopped = [await failure(ask("backtest", "nfl", { ...trial, history_games: 31 })), JSON.stringify(kept.settings["trials-nfl"]) === list];
phone.onWrite = () => {};

// A search, then the same one with everything known already, stopped after its second trial.
await ask("optimize", "nfl", frame);
const whole = await ask("best", "nfl");
const plainly = found => JSON.stringify([found.trials.map(({ settings, error }) => [settings, error]), found.result.settings, found.result.verdict, found.result.frame.change]);
out.winners = { shares: whole.trials.map(trial => trial.winners), counted: whole.counted, frame: whole.result.frame.winners, games: whole.result.frame.games };
// A search from before winners were counted gets them when it's run again, and picks the same settings.
const aged = kept.settings["best-nfl"];
aged.trials.forEach(trial => { delete trial.winners; });
delete aged.counted;
delete aged.result.frame.winners;
out.winners.old = (await ask("best", "nfl")).trials.every(trial => trial.winners === undefined);
await ask("optimize", "nfl", frame);
const redone = await ask("best", "nfl");
out.winners.again = [plainly(redone) === plainly(whole), JSON.stringify(redone.trials.map(trial => trial.winners)) === JSON.stringify(out.winners.shares)];
out.search = { trials: whole.trials.length, verdict: whole.result.verdict, corrected: whole.corrected, tried: whole.tried };
const again = async limit => {
  const lengths = [], count = grown;
  let over = false;
  phone.onWrite = (key, value) => {
    if (key !== "best-nfl") return;
    lengths.push(value.result ? "result" : value.trials.length);
    if (value.trials.length === limit && !over) { over = true; ask("stop"); }
  };
  const why = await failure(ask("optimize", "nfl", frame));
  phone.onWrite = () => {};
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
phone.onWrite = (key, value) => { if (key === "best-nfl" && value.trials.length === 4) ask("stop"); };
await failure(ask("optimize", "nfl", early));
phone.onWrite = () => {};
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
// ESPN's numbers for the games, which the app keeps since the live scores, aren't results.
out.numbered = await correct(rows => { rows.forEach((game, i) => { game.espn = String(i); }); });
// A week after the time frame has no part in the search, but the best settings are checked on it.
out.check_week = await correct(rows => { rows.find(game => game.season === 2026 && game.week === 13).home_score += 30; });
// A season that only some of the trials learned from.
out.old_season = (await correct(rows => { rows.find(game => game.season === 2018 && game.week === 13).home_score += 30; }))[3];
out.past = await correct(rows => { rows.find(game => game.season === 2025 && game.week === 5).home_score += 7; });
// Quarterbacks count where they moved a tested game: a later game's passing doesn't, an earlier one's does, and so does a file that is missing.
const passers = async (key, change) => {
  const shipped = JSON.parse(fs.readFileSync(new URL(key + ".json", pack)));
  change(shipped.rows);
  kept.files[key] = { ...shipped, etag: "x" };
  const found = (await correct(() => {}))[3];
  delete kept.files[key];
  return found;
};
out.passers = [
  await passers("nfl-passing-2026", rows => { rows.push([rows[0][0], rows[0][1], 2026 * 22 + 18, 40, 9]); }), await passers("nfl-passing-2026", rows => { rows.find(row => row[2] === 2026 * 22 + 3)[4] += 9; }),
  (await correct(rows => { rows.find(game => game.season === 2026 && game.week === 3).home_qb_id = "nobody"; }))[3], await passers("nfl-charts-2025", rows => { rows.length = 0; }),
];
// College trials kept by 1.0.0 still count after an update: their name is made as it was.
const named = value => crypto.subtle.digest("SHA-256", new TextEncoder().encode(JSON.stringify(value))).then(hash => Array.from(new Uint8Array(hash).subarray(0, 16), byte => byte.toString(16).padStart(2, "0")).join(""));
const college = await import(new URL("model/college.js", assets)), shippedRows = name => JSON.parse(fs.readFileSync(new URL(name + ".json", pack))).rows, span = college.seasonsNeeded(2026, college.DEFAULTS);
const played = span.flatMap(year => shippedRows(`college-games-${year}`)).filter(game => 100 * game.season + game.week <= 202612), ids = new Set(played.map(game => game.id));
const fromBefore = { ...kept.settings["trials-nfl"][0], settings: college.DEFAULTS, season: 2026, through: 202612, stamp: await named([played.map(({ espn, conf, ...game }) => game), span.flatMap(year => shippedRows(`college-plays-${year}`)).filter(row => ids.has(row[0]))]) };
kept.settings["trials-college"] = [fromBefore];
ask = await open();
out.college = await ask("trials", "college").then(found => [found.old, found.kept]);
delete kept.settings["trials-college"];
out.cleared = await ask("forgetTrials", "nfl", null).then(() => ask("trials", "nfl")).then(found => found.kept);
out.untouched = [JSON.stringify(kept.settings.nfl) === JSON.stringify(before), Object.keys(kept.models).length];
process.stdout.write(JSON.stringify(out));
process.exit(0);
