/* Bayesian optimization of training settings. A Gaussian process is fitted to the trials so far, and the
   next trial is the candidate with the largest expected improvement. Everything is fixed by the trials
   themselves, so a stopped search repeats itself. optimize.py is the reference. */

import { change, enough, judge, normalBelow, width, MIN_GAMES } from "./backtest.js";

const LENGTHS = [0.15, 0.3, 0.6, 1.2];
// Of the spread of the trials' errors. Small: a trial repeated gives the same answer, but neighbours jump a little.
const NOISES = [0.01, 0.1, 0.4], TIE = 1e-9;

/** Each setting's values on a scale from 0 to 1. `log`: doubling counts the same everywhere. */
const places = dims => dims.map(({ values, log }) => {
  const at = values.map(value => (log ? Math.log(value) : value)), span = at.at(-1) - at[0];
  return at.map(value => (span ? (value - at[0]) / span : 0));
});

/** Every combination of one item from each list, the last changing fastest. */
const product = lists => lists.reduce((found, list) => found.flatMap(head => list.map(item => [...head, item])), [[]]);

function halton(index, base) {
  let found = 0, part = 1;
  for (; index; index = Math.floor(index / base)) { part /= base; found += part * (index % base); }
  return found;
}

/** The given points, then others spread over the whole range. A point is an index into each setting's values. */
export function start(dims, given, count) {
  const points = [], seen = new Set(), add = point => { if (!seen.has(String(point))) { seen.add(String(point)); points.push([...point]); } };
  given.forEach(add);
  const total = dims.reduce((all, { values }) => all * values.length, 1), at = places(dims);
  for (let index = 1; points.length < Math.min(count, total) && index <= 1000; index++) {
    add(at.map((place, d) => {
      const wanted = halton(index, [2, 3, 5, 7][d]);
      return place.reduce((best, value, i) => (Math.abs(value - wanted) < Math.abs(place[best] - wanted) ? i : best), 0);
    }));
  }
  return points;
}

/** Matern 5/2. */
function kernel(a, b, lengths) {
  let sum = 0;
  for (let d = 0; d < a.length; d++) sum += ((a[d] - b[d]) / lengths[d]) ** 2;
  const far = Math.sqrt(5 * sum);
  return (1 + far + far * far / 3) * Math.exp(-far);
}

function triangle(matrix) {
  const low = matrix.map(row => row.map(() => 0));
  for (let i = 0; i < low.length; i++) for (let j = 0; j <= i; j++) {
    let left = matrix[i][j];
    for (let k = 0; k < j; k++) left -= low[i][k] * low[j][k];
    low[i][j] = i === j ? Math.sqrt(left) : left / low[j][j];
  }
  return low;
}

function forward(low, values) {
  const out = [];
  values.forEach((value, i) => {
    let left = value;
    for (let k = 0; k < i; k++) left -= low[i][k] * out[k];
    out.push(left / low[i][i]);
  });
  return out;
}

const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);

/** The lengths and noise under which the trials are likeliest. */
function fit(x, y) {
  const centre = y.reduce((sum, value) => sum + value, 0) / y.length;
  const spread = Math.sqrt(y.reduce((sum, value) => sum + (value - centre) ** 2, 0) / y.length) || 1, scaled = y.map(value => (value - centre) / spread);
  let best = null;
  for (const lengths of product(x[0].map(() => LENGTHS))) for (const noise of NOISES) {
    const low = triangle(x.map((a, i) => x.map((b, j) => kernel(a, b, lengths) + (i === j ? noise : 0)))), white = forward(low, scaled);
    const likely = -dot(white, white) / 2 - low.reduce((sum, row, i) => sum + Math.log(row[i]), 0);
    if (!best || likely > best.likely + TIE) best = { likely, lengths, low, white };
  }
  return { ...best, centre, spread, x };
}

/** Expected error of a setting, and how unsure that is. */
function predict(model, point) {
  const across = forward(model.low, model.x.map(a => kernel(a, point, model.lengths)));
  return [model.centre + model.spread * dot(across, model.white), model.spread * Math.sqrt(Math.max(1 - dot(across, across), 0))];
}

/** The untried candidate with the largest expected improvement; null when all have been tried. */
export function suggest(dims, points, errors) {
  const at = places(dims), tried = new Set(points.map(String)), place = point => point.map((i, d) => at[d][i]), model = fit(points.map(place), errors);
  // Improvement over the best the process believes in, as a single lucky trial isn't the best.
  const lowest = Math.min(...model.x.map(x => predict(model, x)[0]));
  let best = null, most = -Infinity;
  for (const point of product(dims.map(({ values }) => values.map((_, i) => i)))) {
    if (tried.has(String(point))) continue;
    const [middle, unsure] = predict(model, place(point)), sure = unsure <= 1e-12, z = sure ? 0 : (lowest - middle) / unsure;
    const gain = sure ? 0 : (lowest - middle) * normalBelow(z) + unsure * Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);
    if (gain > most + TIE) { best = point; most = gain; }
  }
  return best;
}

/** Trials until the budget is used. `error(point)` tests one; `heard(trials)` is told after each. */
export async function search(dims, given, budget, error, heard = () => {}) {
  const points = start(dims, given, Math.min(budget, dims.length * 2 + 2)), done = [];
  for (let i = 0; i < budget; i++) {
    const point = points[i] ?? suggest(dims, points, done.map(trial => trial.error));
    if (!point) break;
    points[i] = point;
    done.push({ point, error: await error(point) });
    await heard(done);
  }
  return done;
}

// ---------------------------------------------------------------- what the search may try, and what it found

const HALVES = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40];
const between = (low, high) => Array.from({ length: high - low + 1 }, (_, i) => low + i);

/**
 * Each setting's values, with the current and default ones always among them. `first` is the first season
 * of the time frame and `oldest` the first college season to learn from that may be tried. A later first
 * season than these would leave games in the time frame without a prediction.
 */
export function space(league, settings, defaults, first, oldest) {
  const both = key => [settings[key], defaults[key]], values = (list, key) => [...new Set([...list, ...both(key)])].sort((a, b) => a - b);
  const dims = league === "nfl"
    ? { history_games: [between(4, 40), false], half_life_games: [HALVES, true], train_seasons: [between(1, 6), false] }
    : { lookback_games: [between(3, 15), false], first_season: [between(oldest, Math.max(first - 1, oldest)), false] };
  return Object.entries(dims).map(([key, [list, log]]) => ({ key, log, values: values(list, key) }));
}
export const pointOf = (dims, settings) => dims.map(({ key, values }) => values.indexOf(settings[key]));
export const settingsAt = (dims, point) => Object.fromEntries(dims.map(({ key, values }, d) => [key, values[point[d]]]));

/** Points off per team, by game. */
export const pointsOff = games => new Map(games.filter(game => game.shown).map(game => [game.id, {
  season: game.season, week: game.week, off: (Math.abs(game.score[0] - game.expected[0]) + Math.abs(game.score[1] - game.expected[1])) / 2,
}]));
const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
/** The average over the games in `ids`. */
export const errorOn = (off, ids) => mean(ids.map(id => off.get(id).off));

/** Whether the likelier team won, by game: for showing only, the search never sees it. Needs earlier errors, so the first weeks tested have none. */
export const winners = games => new Map([...judge(games)].map(([id, { season, week, right }]) => [id, { season, week, right }]));
/** The share of winners picked on the games in `ids`, or null if some of them have no answer. */
export const winnersOn = (won, ids) => (ids.length && ids.every(id => won.has(id)) ? mean(ids.map(id => won.get(id).right)) : null);

/**
 * The best settings beside the current and default ones: on the time frame, where being picked flatters
 * them, and on all other weeks, which weren't used to pick them. `tried`: how many settings were tested.
 * `won`, the same three's winners, adds the share picked and has no say in the verdict.
 */
export function settle(best, current, standard, inside, tried, won = null) {
  const shared = [...best.keys()].filter(id => current.has(id) && standard.has(id));
  const picked = (all, wide) => {
    const ids = all.filter(id => won.every(each => each.has(id)));
    if (!ids.length) return null;
    const [ours, now, usual] = won.map(each => ids.map(id => each.get(id))), { change: by, error } = change(ours, now, "right"), share = games => mean(games.map(game => game.right));
    return { games: ids.length, best: share(ours), current: share(now), standard: share(usual), change: by, margin: error === null ? null : wide * error };
  };
  const weigh = (ids, wide) => {
    const pick = off => ids.map(id => off.get(id)), { change: by, error } = change(pick(best), pick(current));
    return { games: ids.length, best: errorOn(best, ids), current: errorOn(current, ids), standard: errorOn(standard, ids), change: by, margin: error === null ? null : wide * error, ...(won && { winners: picked(ids, wide) }) };
  };
  const within = shared.filter(id => inside(best.get(id))), others = shared.filter(id => !inside(best.get(id)));
  const frame = weigh(within, width(tried)), rest = enough(others.map(id => best.get(id))) ? weigh(others, width(1)) : null;
  const verdict = best === current ? "current" : within.length < MIN_GAMES || frame.margin === null ? "few" : Math.abs(frame.change) <= frame.margin ? "same" : !rest ? "unchecked" : rest.change < 0 ? "better" : "lucky";
  return { frame, rest, verdict };
}
