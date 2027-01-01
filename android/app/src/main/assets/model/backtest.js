/* Trying out training settings: every trial predicts the same past games, each from earlier games only,
   and is compared with the current settings. backtest.py is the reference. */

import * as engine from "./engine.js";

export const KEEP = 10;
// Fewer games or weeks than these say nothing about a difference.
export const MIN_GAMES = 50, MIN_WEEKS = 10;
const MIN_ERRORS = 20;

/** Abramowitz and Stegun 26.2.17, the same on the computer. */
export function normalBelow(z) {
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const tail = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI) * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return z >= 0 ? 1 - tail : tail;
}

/** How wide a margin has to be for one in twenty to be fooled by chance in any of `count` comparisons. */
export function width(count) {
  let low = 0, high = 10;
  while (high - low > 1e-9) { const middle = (low + high) / 2; if (normalBelow(middle) < 1 - 0.025 / Math.max(count, 1)) low = middle; else high = middle; }
  return low;
}

/**
 * One line per game, from a trial's tested games in date order: points off per team, whether the likelier
 * team won, and the squared error of the home chance. Win chances use only the errors of earlier weeks.
 */
export function judge(games) {
  const seen = [], column = (name, side) => Float64Array.from(games, game => game[name][side]);
  games.forEach((game, i) => seen.push(i && game.season === games[i - 1].season && game.week === games[i - 1].week ? seen[i - 1] : i));
  const errors = [0, 1].map(side => Float64Array.from(games, game => game.score[side] - game.expected[side]));
  const kept = games.map((_, i) => i).filter(i => games[i].shown && seen[i] >= MIN_ERRORS), past = Uint32Array.from(kept, i => seen[i]);
  const [home, away] = [0, 1].map(side => { const all = column("expected", side); return Float64Array.from(kept, i => all[i]); });
  const found = engine.chances(home, away, ...errors, past), turned = engine.chances(home, away, errors[1], errors[0], past);
  const off = (game, by) => (Math.abs(game.score[0] - by[0]) + Math.abs(game.score[1] - by[1])) / 2;
  return new Map(kept.map((i, k) => {
    // Neither side is at home in a neutral bowl: each error pair counts both ways round.
    const game = games[i], chance = game.even ? (found[6 * k] + turned[6 * k]) / 2 : found[6 * k], margin = game.score[0] - game.score[1];
    return [game.id, {
      season: game.season, week: game.week, score: game.score.join(), off: off(game, game.expected), right: (chance >= .5 - 1e-9 ? margin > 0 : margin < 0) ? 1 : 0,
      brier: (chance - (Math.sign(margin) + 1) / 2) ** 2, average: off(game, game.average), line: game.line ? off(game, game.line) : null,
    }];
  }));
}

const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;

const weeksOf = games => new Set(games.map(game => game.season + "|" + game.week)).size;
/** Whether games are enough to judge a difference on. */
export const enough = games => games.length >= MIN_GAMES && weeksOf(games) >= MIN_WEEKS;

/** A mean difference in `key` and its standard error, null for too few weeks. Games of one week share a forest, so weeks are what varies. */
export function change(ours, base, key = "off") {
  const all = ours.map((game, i) => game[key] - base[i][key]), centre = mean(all), weeks = new Map();
  ours.forEach((game, i) => { const week = game.season + "|" + game.week; weeks.set(week, (weeks.get(week) || 0) + all[i] - centre); });
  const spread = [...weeks.values()].reduce((sum, value) => sum + value * value, 0) * weeks.size / (weeks.size - 1);
  return { change: centre, error: weeks.size < MIN_WEEKS ? null : Math.sqrt(spread) / all.length };
}

/**
 * All trials on the games they share. Settings are compared on the earlier seasons. The latest season with
 * enough games is held back as a check, because the best of many trials is partly lucky where it was picked.
 * `tried` counts every setting tested on these games, also those no longer kept.
 */
export function compare(trials, isBase, tried) {
  const judged = trials.map(trial => judge(trial.games)), base = trials.findIndex(isBase);
  if (base < 0) return null;
  const now = judged[base], shared = [...now.keys()].filter(id => judged.every(games => games.get(id)?.score === now.get(id).score));
  if (!shared.length) return null;
  const season = id => now.get(id).season, seasons = [...new Set(shared.map(season))].sort((a, b) => a - b), pick = ids => ids.map(id => now.get(id));
  const check = seasons.filter(year => enough(pick(shared.filter(id => season(id) === year)))).at(-1) ?? null;
  const groups = { earlier: check === null ? [] : shared.filter(id => season(id) < check), check: check === null ? [] : shared.filter(id => season(id) >= check), all: shared };
  for (const year of seasons) groups[year] = shared.filter(id => season(id) === year);
  const wide = width(Math.max(tried, trials.length - 1)), judgeable = enough(pick(groups.earlier));
  const over = work => Object.fromEntries(Object.entries(groups).filter(([, ids]) => ids.length).map(([name, ids]) => [name, work(ids)]));
  const lined = ids => pick(ids).filter(game => game.line !== null);
  return {
    check, seasons, games: shared.length, tried: Math.max(tried, trials.length - 1),
    average: over(ids => mean(pick(ids).map(game => game.average))), line: over(ids => (lined(ids).length === ids.length ? mean(lined(ids).map(game => game.line)) : null)),
    trials: trials.map(({ id, settings }, t) => {
      const figures = over(ids => {
        const ours = ids.map(game => judged[t].get(game)), { change: by, error } = change(ours, pick(ids));
        return { games: ids.length, off: mean(ours.map(game => game.off)), right: mean(ours.map(game => game.right)), brier: mean(ours.map(game => game.brier)), change: by, margin: error === null ? null : wide * error };
      });
      const { earlier, check: later } = figures;
      const verdict = t === base ? "current" : !judgeable ? "unknown" : Math.abs(earlier.change) <= earlier.margin ? "same" : earlier.change > 0 ? "worse" : later.change < 0 ? "better" : "unconfirmed";
      return { id, settings, figures, verdict };
    }),
  };
}
