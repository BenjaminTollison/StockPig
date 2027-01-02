// Makes android/pack/: the seasons so far, added up, and the past weeks already tested with the
// default settings. It runs the app's own code on the desktop's downloads, so the phone recognises
// the tested weeks and never has to repeat them. Run: node android/make_pack.mjs
import fs from "node:fs";
import * as engine from "./app/src/main/assets/model/engine.js";
import { extrasOf, layoutOf, readColumns } from "./app/src/main/assets/model/files.js";
import * as nfl from "./app/src/main/assets/model/nfl.js";
import * as quarterbacks from "./app/src/main/assets/model/quarterbacks.js";
import * as college from "./app/src/main/assets/model/college.js";
import { train } from "./app/src/main/assets/model/learn.js";

const root = new URL("../", import.meta.url), out = new URL("pack/", import.meta.url), VERSION = 1;
const DATA = { "nfl-games": "nflverse/games", "nfl-plays": "nflverse/plays_", "nfl-passing": "nflverse/passing_", "nfl-charts": "nflverse/charts_", "nfl-injuries": "nflverse/injuries_", "college-games": "sportsdataverse/schedule_", "college-plays": "sportsdataverse/pbp_" };
await engine.start(fs.readFileSync(new URL("blood/stockpig.wasm", root)));

async function pack(key) {
  const [, kind, year] = /^(\w+-\w+)-?(\d+)?$/.exec(key), path = new URL(`data/${DATA[kind]}${year || ""}`, root).pathname;
  const model = key.startsWith("nfl") ? nfl : college, plays = kind.endsWith("plays"), bytes = fs.readFileSync(path + ".parquet");
  const file = { byteLength: bytes.length, slice: async (from, to = bytes.length) => bytes.buffer.slice(bytes.byteOffset + from, bytes.byteOffset + to) };
  const read = (...names) => readColumns(file, ...names);
  const rows = await quarterbacks.readQuarterbacks(key, read)
    || (plays ? model.addUp(await read(model.PLAY_COLUMNS)) : model.readGames(await read(model.GAME_COLUMNS, model.GAME_EXTRAS)));
  fs.writeFileSync(new URL(key + ".json", out), JSON.stringify({ version: layoutOf(key), extras: extrasOf(key), etag: JSON.parse(fs.readFileSync(path + ".json")).etag, rows }));
  // Read back, so the tested weeks come from exactly what the phone will read.
  return JSON.parse(fs.readFileSync(new URL(key + ".json", out))).rows;
}

const files = [];
async function make(league, model, season, gameKeys, others = []) {
  const plays = model.seasonsNeeded(season, model.DEFAULTS).map(year => `${league}-plays-${year}`), games = [], sums = [];
  for (const key of gameKeys) games.push(...await pack(key));
  for (const key of plays) sums.push(...await pack(key));
  for (const key of others) await pack(key);
  files.push(...gameKeys, ...plays, ...others);
  const week = model.defaultWeek(games, season), lesson = model.lessons(model.prepare(games, sums, season, week, model.DEFAULTS));
  const run = await train(lesson, new Map(), { grow: async job => engine.grow(job), keep() {}, progress() {}, workers: 1 });
  fs.writeFileSync(new URL(`held-${league}.json`, out), JSON.stringify(Object.fromEntries(run.names.map((name, i) => [name, Array.from(run.answers[i])]))));
  console.log(`${league}: ${model.weekName(season, week)}, ${season}; ${run.names.length} past weeks tested`);
}

const now = new Date(), season = now.getUTCFullYear() - (now.getUTCMonth() < 6 ? 1 : 0);
fs.rmSync(out, { recursive: true, force: true });
fs.mkdirSync(out);
await make("nfl", nfl, season, ["nfl-games"], quarterbacks.filesNeeded(season));
await make("college", college, season, college.seasonsNeeded(season, college.DEFAULTS).map(year => `college-games-${year}`));
fs.writeFileSync(new URL("index.json", out), JSON.stringify({ version: VERSION, made: now.toISOString(), files }));
