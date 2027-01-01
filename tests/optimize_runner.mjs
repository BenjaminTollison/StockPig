// Runs the phone's search for the best settings on made-up errors and games, for tests/test_optimize.py.
import fs from "node:fs";
import { pointOf, pointsOff, search, settingsAt, settle, space } from "../android/app/src/main/assets/model/optimize.js";
import { width } from "../android/app/src/main/assets/model/backtest.js";

const { searches = [], comparisons = [], spaces = [], widths = [] } = JSON.parse(fs.readFileSync(0)), out = { searches: [], comparisons: [], spaces: [], widths: widths.map(width) };
for (const { dims, given, budget, table } of searches) out.searches.push((await search(dims, given, budget, point => table[String(point)])).map(({ point }) => point));
for (const { best, current, standard, from, tried, same } of comparisons) {
  const now = pointsOff(current);
  const ours = same ? now : pointsOff(best), inside = game => game.season >= from, usual = pointsOff(standard), plain = settle(ours, now, usual, inside, tried);
  // Winners made up two ways: they change no other figure, nor the verdict.
  const made = flip => [0, 1, 2].map(k => new Map([...now].map(([id, { season, week }], i) => [id, { season, week, right: Number((i * (k + 3)) % 7 < 4) ^ flip }])));
  const [one, other] = [0, 1].map(flip => settle(ours, now, usual, inside, tried, made(flip)));
  const without = ({ frame, rest, verdict }) => JSON.stringify([frame, rest, verdict], (key, value) => (key === "winners" ? undefined : value));
  out.comparisons.push({ ...plain, unmoved: without(one) === without(plain) && without(other) === without(plain), winners: one.frame.winners, turned: other.frame.winners });
}
for (const { league, settings, defaults, first, oldest } of spaces) {
  const dims = space(league, settings, defaults, first, oldest);
  out.spaces.push([Object.fromEntries(dims.map(({ key, values }) => [key, values])), settingsAt(dims, pointOf(dims, settings))]);
}
process.stdout.write(JSON.stringify(out));
