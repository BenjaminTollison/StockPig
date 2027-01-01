// Runs the phone's search for the best settings on made-up errors and games, for tests/test_optimize.py.
import fs from "node:fs";
import { pointOf, pointsOff, search, settingsAt, settle, space } from "../android/app/src/main/assets/model/optimize.js";
import { width } from "../android/app/src/main/assets/model/backtest.js";

const { searches = [], comparisons = [], spaces = [], widths = [] } = JSON.parse(fs.readFileSync(0)), out = { searches: [], comparisons: [], spaces: [], widths: widths.map(width) };
for (const { dims, given, budget, table } of searches) out.searches.push((await search(dims, given, budget, point => table[String(point)])).map(({ point }) => point));
for (const { best, current, standard, from, tried, same } of comparisons) {
  const now = pointsOff(current);
  out.comparisons.push(settle(same ? now : pointsOff(best), now, pointsOff(standard), game => game.season >= from, tried));
}
for (const { league, settings, defaults, first, oldest } of spaces) {
  const dims = space(league, settings, defaults, first, oldest);
  out.spaces.push([Object.fromEntries(dims.map(({ key, values }) => [key, values])), settingsAt(dims, pointOf(dims, settings))]);
}
process.stdout.write(JSON.stringify(out));
