// Choosing another quarterback in the phone's model/brain.js (see brain.mjs), on the files shipped with
// the app, with small but real forests. For tests/test_phone_starters.py.
import { assets, kept, open, phone } from "./brain.mjs";

const engine = await import(new URL("model/engine.js", assets)), real = Date.now, moment = Date.parse("2026-12-31T12:00Z") - real();
Date.now = () => real() + moment;
let grown = 0;
phone.grow = job => { grown++; return engine.grow({ ...job, rules: { ...job.rules, trees: 3 } }); };
const ask = await open(), out = {};
await ask("train", "nfl");
const first = await ask("report", "nfl"), before = [grown, JSON.stringify(kept.models)];
const game = first.games.find(each => !each.final && each.passers[0].others.length > 1), id = game.game_id, find = made => made.games.find(each => each.game_id === id);
const other = game.passers[0].others.find(([who]) => who !== game.passers[0].passer);
out.plain = game;
out.other = other;
await ask("chooseStarter", id, 0, other[0]);
const chosen = await ask("report", "nfl");
out.chosen = find(chosen);
// Nothing but this game's prediction moves: not the other games, rankings, tested weeks or the model.
const rest = made => JSON.stringify([made.games.filter(each => each.game_id !== id), made.rankings, made.past, made.errors, made.accuracy]);
out.rest = rest(first) === rest(chosen);
out.trained = [grown - before[0], JSON.stringify(kept.models) === before[1]];
// It is still there after the app was closed, and an unnamed backup works too.
const again = await open();
out.reopened = find(await again("report", "nfl")).passers[0].passer;
await again("chooseStarter", id, 1, "");
out.both = find(await again("report", "nfl")).passers.map(side => [side.passer, side.assumed]);
await again("chooseStarter", id, 0, null);
await again("chooseStarter", id, 1, null);
out.back = [JSON.stringify(find(await again("report", "nfl"))) === JSON.stringify(game), kept.settings.starters];

// Once the game is over, the choice is gone: the past week shows what the app assumed.
await again("chooseStarter", id, 0, other[0]);
const rows = kept.files["nfl-games"]?.rows || JSON.parse((await import("node:fs")).readFileSync(new URL("../android/pack/nfl-games.json", import.meta.url))).rows;
const { layoutOf, extrasOf } = await import(new URL("model/files.js", assets));
kept.files["nfl-games"] = { version: layoutOf("nfl-games"), extras: extrasOf("nfl-games"), etag: "x", rows: rows.map(row => row.game_id === id ? { ...row, home_score: 20, away_score: 17 } : row) };
const later = await open(), over = (await later("report", "nfl")).games.find(each => each.game_id === id);
out.over = over ? [over.passers[0].passer, over.passers[0].assumed === undefined] : "past";

// A model from before: predictions without quarterbacks, as it always made them, and a word about it.
for (const saved of Object.values(kept.models)) if (saved.record) delete saved.record.method;
const old = await (await open())("report", "nfl"), same = old.games.find(each => each.game_id !== id && first.games.some(was => was.game_id === each.game_id && Math.abs(was.passers[0].points) > .2));
const was = first.games.find(each => each.game_id === same.game_id);
out.old = [old.old_method, same.passers === undefined, same.expected[0], was.expected[0] - was.passers[0].points];

process.stdout.write(JSON.stringify(out));
process.exit(0);
