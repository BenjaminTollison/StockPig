/* Who is assumed to start at quarterback, and what he is worth in points. quarterbacks.py is the
   reference, step by step, and its settings are repeated here. */

import { number } from "./files.js";

const HALF_LIFE = 16, PULL = 150, REPLACEMENT = -0.08, PLAYS = 35, SHARE = 0.52, WEEKS = 22;
const LEAD = 3 * 3600000, SEASONS = 8;
const MOVED = { OAK: "LV", SD: "LAC", STL: "LA", LAR: "LA" }, now = team => MOVED[team] || team;

const PASSING_COLUMNS = ["player_id", "player_display_name", "position", "season", "week", "attempts", "sacks_suffered", "passing_epa"];
/** Depth charts are dated since 2025. Before, there was one a week. */
const chartColumns = season => (season >= 2025 ? ["dt", "team", "player_name", "gsis_id", "pos_abb", "pos_rank"]
  : ["week", "club_code", "full_name", "gsis_id", "position", "formation", "depth_team"]);
const INJURY_COLUMNS = ["season", "week", "team", "gsis_id", "position", "report_status"];

/** The files a season's predictions read. Starters are only assumed for the tested seasons and this one. */
export const filesNeeded = season => [
  ...Array.from({ length: SEASONS + 1 }, (_, i) => `nfl-passing-${season - SEASONS + i}`),
  ...[2, 1, 0].flatMap(back => [`nfl-charts-${season - back}`, `nfl-injuries-${season - back}`]),
];

/** One season's passers: [[id, name, week in playing order, pass plays, expected points added]]. */
function readPassing(c) {
  const out = [];
  for (let i = 0; i < c.player_id.length; i++) {
    const plays = (c.attempts[i] ?? 0) + (c.sacks_suffered[i] ?? 0), epa = number(c.passing_epa[i]);
    if (c.position[i] === "QB" && plays > 0 && !Number.isNaN(epa)) out.push([c.player_id[i], c.player_display_name[i], c.season[i] * WEEKS + c.week[i], plays, epa]);
  }
  return out;
}

/** One season's depth charts, oldest first, only where a team's changed: [[season, when, team, [[id, name]...]]]. `when` is a time, or a week in older seasons. */
function readCharts(c, season) {
  const listed = new Map(), dated = !!c.dt, place = dated ? c.pos_abb : c.position;
  for (let i = 0; i < c.gsis_id.length; i++) {
    const team = (dated ? c.team : c.club_code)[i];
    if (place[i] !== "QB" || (!dated && c.formation[i] !== "Offense") || !c.gsis_id[i] || !team) continue;
    const when = dated ? Date.parse(c.dt[i]) : c.week[i], key = now(team) + "|" + when;
    if (!listed.has(key)) listed.set(key, { team: now(team), when, passers: [] });
    listed.get(key).passers.push([Number(dated ? c.pos_rank[i] : c.depth_team[i]), c.gsis_id[i], (dated ? c.player_name : c.full_name)[i]]);
  }
  const last = {}, out = [];
  for (const { team, when, passers } of [...listed.values()].sort((a, b) => a.when - b.when)) {
    const seen = new Set(), order = passers.sort((a, b) => a[0] - b[0]).filter(([, id]) => !seen.has(id) && seen.add(id)).map(([, id, name]) => [id, name]);
    const said = order.map(([id]) => id).join();
    if (last[team] === said) continue;
    last[team] = said;
    out.push([season, when, team, order]);
  }
  return out;
}

/** One season's passers ruled out of a game: [[season, week, team, id]]. */
function readInjuries(c) {
  const out = [];
  for (let i = 0; i < c.gsis_id.length; i++) {
    if (c.position[i] === "QB" && ["Out", "Doubtful"].includes(c.report_status[i])) out.push([c.season[i], c.week[i], now(c.team[i]), c.gsis_id[i]]);
  }
  return out;
}

/** The rows of one of the files above, or null for another kind. `columns` reads some columns of it. */
export async function readQuarterbacks(key, columns) {
  const [, kind, year] = /^nfl-(passing|charts|injuries)-(\d+)$/.exec(key) || [];
  if (!kind) return null;
  if (kind === "charts") return readCharts(await columns(chartColumns(+year)), +year);
  return kind === "passing" ? readPassing(await columns(PASSING_COLUMNS)) : readInjuries(await columns(INJURY_COLUMNS));
}

/** What is on file, put in order. */
export function known(passing, charts, injuries) {
  const found = { passing: new Map(), names: {}, charts: new Map(), out: new Set(injuries.map(row => row.join("|"))) };
  for (const [, , , passers] of charts) for (const [id, name] of passers) found.names[id] ??= name;
  for (const [id, name, ...game] of [...passing].sort((a, b) => a[2] - b[2])) {
    if (!found.passing.has(id)) found.passing.set(id, []);
    found.passing.get(id).push(game);
    found.names[id] = name;
  }
  for (const [season, when, team, passers] of charts) {
    const key = season + team;
    if (!found.charts.has(key)) found.charts.set(key, []);
    found.charts.get(key).push([when, passers.map(([id]) => id)]);
  }
  return found;
}

/** Expected points added per pass play, from his games before a week, pulled towards a replacement's. */
export function rating(known, passer, order) {
  let plays = 0, points = 0, weight = 1;
  const games = known.passing.get(passer) || [];
  for (let i = games.length - 1; i >= 0; i--) {
    if (games[i][0] >= order) continue;
    plays += weight * games[i][1];
    points += weight * games[i][2];
    weight *= 0.5 ** (1 / HALF_LIFE);
  }
  return (points + PULL * REPLACEMENT) / (plays + PULL);
}

/** The newest depth chart from before a time, or of a week at the latest. */
function charted(known, season, week, team, before) {
  let found = [];
  for (const [when, order] of known.charts.get(season + team) || []) if (when <= WEEKS ? when <= week : before !== null && when < before) found = order;
  return found;
}

/**
 * For both teams of every game from a week on: who is assumed to start, and the points that adds.
 * `games` are in playing order with home, away, order, kickoff in milliseconds or null, and whether the
 * result is known. In games marked `usual`, each team's most frequent starter of the season plays.
 * `chosen` names a game's starters instead: {game: [home, away]}, each an id, "" for an unnamed backup, or null.
 */
export function addPoints(known, games, target, settings, from, chosen = {}) {
  const week = (target - 1) % WEEKS + 1, entering = games.filter(game => game.order === target && game.at !== null).map(game => game.at);
  const latest = entering.length ? Math.max(...entering) : null, played = {}, rated = new Map(), out = [];
  const rate = (passer, order) => {
    const key = passer + "|" + order;
    if (!rated.has(key)) rated.set(key, rating(known, passer, order));
    return rated.get(key);
  };
  for (const game of games) {
    for (const s of [0, 1]) {
      const team = s ? game.away : game.home, past = played[team] ||= [], said = { passer: null, points: 0, others: [] };
      if (game.order >= from) {
        const at = Math.min(game.order, target), ahead = game.order > target, when = ahead ? latest : game.at;
        const own = past.filter(([order]) => order > game.season * WEEKS).map(([, who]) => who), last = past.at(-1)?.[1] ?? null;
        const chart = charted(known, game.season, ahead ? week : game.week, team, when === null ? null : when - LEAD);
        if (game.usual) {
          // The latest of those with the most starts.
          const count = who => own.filter(other => other === who).length, most = Math.max(0, ...own.map(count));
          said.passer = own.findLast(who => count(who) === most) ?? chart[0] ?? last;
        } else {
          // A report is about one week's game. Later weeks have none yet.
          const fit = who => ahead || !known.out.has([game.season, game.week, team, who].join("|"));
          said.passer = chart.find(fit) ?? (!chart.length && last && fit(last) ? last : null);
          said.others = chart;
          const wish = chosen[game.game_id]?.[s];
          if (wish !== null && wish !== undefined) Object.assign(said, { assumed: said.passer, passer: wish || null });
          // Whoever plays can be picked, also when a newer chart no longer lists him.
          said.others = [...new Set([...chart, said.assumed, said.passer])].filter(Boolean);
        }
        const recent = past.slice(-settings.history_games).reverse();
        if (recent.length) {
          let all = 0, mix = 0;
          recent.forEach(([, who], back) => { const weight = 0.5 ** (back / settings.half_life_games); all += weight; mix += weight * rate(who, at); });
          said.points = SHARE * PLAYS * (rate(said.passer, at) - mix / all);
        }
      }
      out.push(said);
    }
    if (game.known) [game.home, game.away].forEach((team, s) => { if (game.starters[s]) played[team].push([game.order, game.starters[s]]); });
  }
  return out;
}
