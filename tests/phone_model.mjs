// Runs the phone app's own model code in Node, for tests/test_phone_model.py.
// Reads a request from stdin: {league, season, week, settings, trees, schedules, plays}. Writes JSON.
import fs from "node:fs";
import * as engine from "../android/app/src/main/assets/model/engine.js";
import { readColumns } from "../android/app/src/main/assets/model/files.js";
import * as nfl from "../android/app/src/main/assets/model/nfl.js";
import * as college from "../android/app/src/main/assets/model/college.js";
import { train } from "../android/app/src/main/assets/model/learn.js";
import { describe, orderTeams, standings } from "../android/app/src/main/assets/model/ranking.js";

const asked = JSON.parse(fs.readFileSync(0));
await engine.start(fs.readFileSync(new URL("../blood/stockpig.wasm", import.meta.url)));
const model = asked.league === "nfl" ? nfl : college;
const read = (path, names) => {
  const bytes = fs.readFileSync(path);
  return readColumns({ byteLength: bytes.length, slice: (from, to) => bytes.buffer.slice(bytes.byteOffset + from, bytes.byteOffset + (to ?? bytes.length)) }, names);
};
const clock = {}, timed = async (name, work) => { const start = performance.now(), out = await work(); clock[name] = Math.round(performance.now() - start); return out; };
const games = [], sums = [];
for (const path of asked.schedules) games.push(...model.readGames(await read(path, model.GAME_COLUMNS)));
await timed("add up plays", async () => { for (const path of asked.plays) sums.push(...model.addUp(await read(path, model.PLAY_COLUMNS))); });
const p = await timed("inputs", () => model.prepare(games, sums, asked.season, asked.week, asked.settings));
const lesson = model.lessons(p);
if (asked.trees) lesson.rules = { ...lesson.rules, trees: asked.trees };
const run = await timed("train", () => train(lesson, new Map(), { grow: async job => engine.grow(job), keep() {}, progress() {}, workers: 1 }));
const made = await timed("sum up", () => model.learned(p, lesson, run.forest, run.answers));
const pairs = asked.league === "nfl" ? nfl.pairings(games, sums, asked.season, asked.week, asked.settings) : college.pairings(p);
const group = (members) => { const found = college.pairings(p, members); return { ranking: orderTeams(found, engine.predict(made.trees, found.x, found.width)), described: describe(found.stats, model.COUNTS) }; };
let groups = null;
if (asked.league === "college") {
  const teams = college.topTeams(games, asked.season), listed = college.groups(teams);
  groups = { teams, listed, errors: college.groupErrors(lesson, run.answers, listed) };
  for (const name of asked.groups) groups[name] = await timed("rank " + name, () => group(listed.find(each => each[0] === name)[1]));
  groups.standings = Object.fromEntries(listed.slice(1).map(([name, members]) => [name, standings(college.finished(games, asked.season, asked.week, members), members)]));
}
const tested_games = model.testedGames(p, lesson, run.answers);
const { trees, ...rest } = made;
process.stdout.write(JSON.stringify({
  ...rest, tested_games, clock, groups, nodes: trees.number.length, x: Array.from(lesson.final.x), y: Array.from(lesson.final.y), weeks: lesson.weeks.length,
  games: model.comingGames(p, trees), results: model.results(p), through: model.through(p), default_week: asked.league === "nfl" ? nfl.defaultWeek(games, asked.season) : null,
  ranking: orderTeams(pairs, engine.predict(made.trees, pairs.x, pairs.width)), described: describe(pairs.stats, model.COUNTS),
}));
