/* The NFL score model on the phone. nfl_model.py is the reference, step by step, and its settings
   are repeated here; tests/test_phone_model.py checks that both give the same numbers. */

import * as engine from "./engine.js";
import { number } from "./files.js";
import * as quarterbacks from "./quarterbacks.js";

export const RULES = { trees: 1000, minLeaf: 70, looksAt: 3, seed: 42 };
export const DEFAULTS = { history_games: 24, half_life_games: 6, train_seasons: 3 };
export const PICKEM = { first_week: 1, last_week: 18, double_weeks: [], once_only: true };
const TEST_SEASONS = 2, MIN_HISTORY = 4, PENALTY = 4, HALF_LIFE_WEEKS = 10, LAST_WEEK = 22, MIN_TESTED = 20;
const SUMS = 9, WIDTH = 2 * SUMS + 2;
export const PLAY_COLUMNS = ["game_id", "posteam", "epa", "pass", "rush", "sack", "interception", "fumble_lost", "two_point_attempt"];
export const GAME_COLUMNS = [
  "game_id", "season", "week", "game_type", "gameday", "gametime", "home_team", "away_team", "location",
  "home_score", "away_score", "spread_line", "total_line",
];
/** ESPN's number for each game, for the live scores, and who started at quarterback. */
export const GAME_EXTRAS = ["espn", "home_qb_id", "away_qb_id"];
export const TEAMS = {
  ARI: "Arizona Cardinals", ATL: "Atlanta Falcons", BAL: "Baltimore Ravens", BUF: "Buffalo Bills", CAR: "Carolina Panthers",
  CHI: "Chicago Bears", CIN: "Cincinnati Bengals", CLE: "Cleveland Browns", DAL: "Dallas Cowboys", DEN: "Denver Broncos",
  DET: "Detroit Lions", GB: "Green Bay Packers", HOU: "Houston Texans", IND: "Indianapolis Colts", JAX: "Jacksonville Jaguars",
  KC: "Kansas City Chiefs", LA: "Los Angeles Rams", LAC: "Los Angeles Chargers", LV: "Las Vegas Raiders", MIA: "Miami Dolphins",
  MIN: "Minnesota Vikings", NE: "New England Patriots", NO: "New Orleans Saints", NYG: "New York Giants", NYJ: "New York Jets",
  PHI: "Philadelphia Eagles", PIT: "Pittsburgh Steelers", SEA: "Seattle Seahawks", SF: "San Francisco 49ers",
  TB: "Tampa Bay Buccaneers", TEN: "Tennessee Titans", WAS: "Washington Commanders",
};
const MOVED = { OAK: "LV", SD: "LAC", STL: "LA" };
const now = team => MOVED[team] || team;
export const INPUTS = {
  home: "Playing at home",
  off_epa: "Offence: expected points added per play", off_pass_epa: "Offence: per pass play", off_rush_epa: "Offence: per rush",
  off_success: "Offence: share of plays that gained expected points", off_pass_rate: "Offence: share of plays that were passes",
  off_turnovers: "Offence: turnovers per play", off_points: "Offence: points per game", off_plays: "Offence: plays per game",
  def_epa: "Opponent defence: expected points allowed per play", def_pass_epa: "Opponent defence: per pass play",
  def_rush_epa: "Opponent defence: per rush", def_success: "Opponent defence: share of plays that gained expected points",
  def_sacks: "Opponent defence: sacks per pass play", def_turnovers: "Opponent defence: turnovers won per play",
  def_points: "Opponent defence: points allowed per game", rating: "Opponent-adjusted scoring rating (points)",
};
const NAMES = Object.keys(INPUTS), WIDE = NAMES.length;
const OFFENCE = NAMES.filter(name => name.startsWith("off_")), DEFENCE = NAMES.filter(name => name.startsWith("def_"));
export const COUNTS = {
  offence: { off_epa: 1, off_pass_epa: 1, off_rush_epa: 1, off_success: 1, off_turnovers: -1, off_points: 1, attack: 1 },
  defence: { def_epa: -1, def_pass_epa: -1, def_rush_epa: -1, def_success: -1, def_sacks: 1, def_turnovers: 1, def_points: -1, defence: 1 },
};
export const LABELS = {
  ...Object.fromEntries(NAMES.map(name => [name, INPUTS[name].replace("Opponent defence", "Defence")])),
  attack: "Rating: attack (points above average)", defence: "Rating: defence (points saved)",
};

export const seasonsNeeded = (season, settings) => {
  const first = season - TEST_SEASONS - settings.train_seasons - 1;
  return Array.from({ length: season - first + 1 }, (_, i) => first + i);
};
const orderOf = (season, week) => season * LAST_WEEK + week;
const MIN_CHANCES = 20;
const ROUNDS = ["Wild Card", "Divisional", "Conference", "Super Bowl"];
const regularWeeks = season => season >= 2021 ? 18 : 17;
export const weekName = (season, week) =>
  week > regularWeeks(season) ? ROUNDS[week - regularWeeks(season) - 1] : `Week ${week}`;

/** One season's plays, added up: [[game, team, nine totals]]. */
export function addUp(c) {
  const found = new Map();
  for (let i = 0; i < c.game_id.length; i++) {
    const pass = c.pass[i] === 1, rush = c.rush[i] === 1, epa = c.epa[i];
    if (!(pass || rush) || epa === null || Number.isNaN(epa) || (c.two_point_attempt[i] ?? 0) !== 0 || c.posteam[i] === null) continue;
    const key = c.game_id[i] + "|" + c.posteam[i];
    let row = found.get(key);
    if (!row) found.set(key, row = [c.game_id[i], c.posteam[i], 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    row[2] += 1;
    row[3] += epa;
    if (pass) { row[4] += 1; row[5] += epa; }
    if (rush) { row[6] += 1; row[7] += epa; }
    if (epa > 0) row[8] += 1;
    if (c.interception[i] === 1 || c.fumble_lost[i] === 1) row[9] += 1;
    if (pass && c.sack[i] === 1) row[10] += 1;
  }
  return [...found.values()];
}

/** The schedule from one season on, one object per game. */
export function readGames(c, first = 2004) {
  const out = [];
  for (let i = 0; i < c.season.length; i++) {
    if (c.season[i] >= first) out.push(Object.fromEntries([...GAME_COLUMNS, ...GAME_EXTRAS].filter(name => c[name]).map(name => [name, c[name][i]])));
  }
  return out;
}

export function defaultWeek(games, season) {
  const listed = games.filter(game => game.season === season), waiting = listed.filter(game => game.home_score === null);
  if (!listed.length) throw new Error(`No NFL schedule is available for ${season}.`);
  return waiting.length ? Math.min(...waiting.map(game => game.week)) : Math.max(...listed.map(game => game.week));
}

const withStarters = (game, known) => ({ ...game, at: Date.parse(kickoff(game.gameday, game.gametime)) || null, known, starters: [game.home_qb_id ?? null, game.away_qb_id ?? null] });

/** All that the quarterbacks' points in finished games rest on, whatever the settings: who started, who was assumed to, and the passing until then. */
export function quarterbackHistory(games, known, last) {
  const rows = games.map(game => withStarters({ ...game, home: now(game.home_team), away: now(game.away_team), order: orderOf(game.season, game.week) }, game.home_score !== null))
    .sort((a, b) => a.order - b.order || (a.game_id < b.game_id ? -1 : 1));
  const end = Math.max(0, ...rows.map(game => game.order));
  return [
    rows.map(game => game.starters), quarterbacks.addPoints(known, rows, end + 1, DEFAULTS, orderOf(last - TEST_SEASONS, 1)).map(side => side.passer),
    [...known.passing].map(([passer, played]) => [passer, played.filter(([order]) => order <= end)]).filter(([, played]) => played.length).sort(([a], [b]) => (a < b ? -1 : 1)),
  ];
}

/**
 * A week's games and inputs, before any model is involved. `sums` holds addUp()'s rows of every season needed.
 * `about` is what the forest can't know from recent form: {known, chosen}, see quarterbacks.js.
 */
export function prepare(games, sums, season, week, settings, about = {}) {
  const first = seasonsNeeded(season, settings)[0], target = orderOf(season, week);
  games = games.filter(game => game.season >= first && game.season <= season).map(game => ({
    ...game, home: now(game.home_team), away: now(game.away_team), order: orderOf(game.season, game.week),
  })).sort((a, b) => a.order - b.order || (a.game_id < b.game_id ? -1 : a.game_id > b.game_id ? 1 : 0));
  const total = new Map(sums.map(row => [row[0] + "|" + row[1], row]));

  // Two rows per game, home then away.
  const n = 2 * games.length, teams = [...new Set(games.flatMap(game => [game.home, game.away]))].sort();
  const place = new Map(teams.map((team, i) => [team, i]));
  const order = new Float64Array(n), team = new Uint32Array(n), opponent = new Uint32Array(n), home = new Float64Array(n);
  const points = new Float64Array(n), known = new Uint8Array(n), played = new Float64Array(n * WIDTH).fill(NaN);
  games.forEach((game, g) => {
    const scores = game.order < target ? [number(game.home_score), number(game.away_score)] : [NaN, NaN], sides = [game.home, game.away];
    const found = sides.map(side => total.get(game.game_id + "|" + side));
    for (const s of [0, 1]) {
      const r = 2 * g + s;
      order[r] = game.order;
      team[r] = place.get(sides[s]);
      opponent[r] = place.get(sides[1 - s]);
      home[r] = s === 0 && game.location === "Home" ? 1 : 0;
      points[r] = scores[s];
      if (Number.isNaN(scores[s])) continue;
      [found[s], found[1 - s]].forEach((row, part) => {
        if (row) for (let k = 0; k < SUMS; k++) played[r * WIDTH + part * SUMS + k] = row[2 + k];
      });
      played[r * WIDTH + WIDTH - 2] = scores[s];
      played[r * WIDTH + WIDTH - 1] = scores[1 - s];
      known[r] = found[0] && found[1] ? 1 : 0;
    }
  });

  const weights = Float64Array.from({ length: settings.history_games }, (_, back) => 0.5 ** (back / settings.half_life_games));
  const average = engine.form(team, known, played, weights, teams.length, MIN_HISTORY);
  const rated = engine.ratings(order, home, team, opponent, points, teams.length, target, PENALTY, HALF_LIFE_WEEKS);
  const own = r => {
    const at = r * WIDTH, mine = average.subarray(at, at + SUMS), theirs = average.subarray(at + SUMS, at + 2 * SUMS);
    return [
      ...rates(mine, true), average[at + WIDTH - 2], mine[0],
      ...rates(theirs, false), average[at + WIDTH - 1],
    ];
  };
  const x = new Float64Array(n * WIDE), all = Array.from({ length: n }, (_, r) => own(r));
  for (let r = 0; r < n; r++) {
    // The opponent's row is the neighbour.
    x.set([home[r], ...all[r].slice(0, OFFENCE.length), ...all[r ^ 1].slice(OFFENCE.length), rated.ratings[r]], r * WIDE);
  }
  const teamStats = {};
  for (let r = 0; r < n; r++) {
    const name = teams[team[r]];
    if (order[r] < target || teamStats[name] || all[r].some(Number.isNaN)) continue;
    teamStats[name] = {
      ...Object.fromEntries([...OFFENCE, ...DEFENCE].map((column, k) => [column, all[r][k]])),
      attack: rated.solution[2 + team[r]], defence: -rated.solution[2 + teams.length + team[r]],
    };
  }
  const ready = r => { for (let k = 0; k < WIDE; k++) if (Number.isNaN(x[r * WIDE + k])) return false; return true; };
  const known_to = about.known || quarterbacks.known([], [], []), more = quarterbacks.addPoints(known_to, games.map((game, g) => withStarters(game, !Number.isNaN(points[2 * g]))), target, settings, orderOf(season - TEST_SEASONS, 1), about.chosen);
  return { season, week, target, settings, games, order, points, x, teamStats, more, names: known_to.names, ready: Array.from({ length: n }, (_, r) => ready(r)) };
}

function rates(sums, offence) {
  const [plays, epa, passes, passEpa, rushes, rushEpa, gained, turnovers, sacks] = sums;
  const passesOrOne = Math.max(passes, 1e-9), rushesOrOne = Math.max(rushes, 1e-9);
  return [epa / plays, passEpa / passesOrOne, rushEpa / rushesOrOne, gained / plays, offence ? passes / plays : sacks / passesOrOne, turnovers / plays];
}

/** Every pairing at both homes, added to the week as unplayed games so prepare() reads them like any other. */
export function pairings(games, sums, season, week, settings, about = {}) {
  const teams = [...new Set(games.filter(game => game.season === season).flatMap(game => [now(game.home_team), now(game.away_team)]))].sort();
  const pairs = teams.flatMap(home => teams.filter(away => away !== home).map(away => (
    { game_id: `pair_${home}_${away}`, season, week, home_team: home, away_team: away, location: "Home", home_score: null, away_score: null, usual: true })));
  const p = prepare([...games, ...pairs], sums, season, week, settings, about), rows = [];
  p.games.forEach((game, g) => { if (game.game_id.startsWith("pair_")) rows.push(2 * g, 2 * g + 1); });
  if (!rows.every(r => p.ready[r])) throw new Error("Some teams have too few earlier games to be ranked.");
  return {
    teams, stats: p.teamStats, x: take(p, rows), width: WIDE, add: rows.map(r => p.more[r].points),
    sides: rows.map(r => { const game = p.games[r >> 1]; return r % 2 ? [game.away, game.home] : [game.home, game.away]; }),
  };
}

const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
const seasonOf = (p, r) => p.games[r >> 1].season;
const rowsBefore = (p, order, first) => {
  const out = [];
  for (let r = 0; r < p.points.length; r++) {
    if (p.ready[r] && !Number.isNaN(p.points[r]) && p.order[r] < order && seasonOf(p, r) >= first) out.push(r);
  }
  return out;
};
const take = (p, rows) => {
  const x = new Float64Array(rows.length * WIDE);
  rows.forEach((r, i) => x.set(p.x.subarray(r * WIDE, (r + 1) * WIDE), i * WIDE));
  return x;
};
const pointsOf = (p, rows) => Float64Array.from(rows, r => p.points[r]);

/** What to grow: the forest that predicts, and one for every past week from the games before it. */
export function lessons(p) {
  const rows = rowsBefore(p, p.target, p.season - p.settings.train_seasons);
  if (rows.length < 200) throw new Error(`There isn't enough NFL history before ${p.season} ${weekName(p.season, p.week)}.`);
  const weeks = new Map();
  for (const r of rowsBefore(p, p.target, p.season - TEST_SEASONS)) {
    if (!weeks.has(p.order[r])) weeks.set(p.order[r], []);
    weeks.get(p.order[r]).push(r);
  }
  return {
    rules: RULES, rows, final: { x: take(p, rows), y: pointsOf(p, rows) },
    weeks: [...weeks].map(([order, asked]) => {
      const past = rowsBefore(p, order, seasonOf(p, asked[0]) - p.settings.train_seasons);
      return { rows: asked, x: take(p, past), y: pointsOf(p, past), asked: take(p, asked) };
    }),
  };
}

/** The tested weeks' games in date order. `answers` has one array per week of `lesson.weeks`. */
export function testedGames(p, lesson, answers) {
  const expected = new Map(), average = new Map();
  lesson.weeks.forEach((week, i) => {
    const plain = mean(week.y);
    week.rows.forEach((r, k) => { expected.set(r, answers[i][k] + p.more[r].points); average.set(r, plain); });
  });
  const tested = [];
  p.games.forEach((game, g) => {
    if (!expected.has(2 * g) || !expected.has(2 * g + 1)) return;
    const [home, away] = [expected.get(2 * g), expected.get(2 * g + 1)], [homeScore, awayScore] = [p.points[2 * g], p.points[2 * g + 1]];
    const spread = number(game.spread_line), total = number(game.total_line);
    tested.push({
      id: game.game_id, season: game.season, week: game.week, shown: true, even: game.location === "Neutral" && game.game_type !== "REG", expected: [home, away], score: [homeScore, awayScore],
      average: [average.get(2 * g), average.get(2 * g + 1)],
      line: Number.isNaN(spread + total) ? null : [(total + spread) / 2, (total - spread) / 2],
      error: [homeScore - home, awayScore - away],
    });
  });
  return tested;
}

/** Everything learned: what Train saves. */
export function learned(p, lesson, forest, answers) {
  const tested = testedGames(p, lesson, answers);
  // What was predicted for past weeks, and how many errors were known by then.
  const orders = tested.map(game => orderOf(game.season, game.week)), said = {};
  tested.forEach((game, i) => { said[game.id] = [...game.expected, orders.indexOf(orders[i])]; });
  if (tested.length < MIN_TESTED) throw new Error(`There aren't enough tested games before ${p.season} ${weekName(p.season, p.week)}.`);
  const at = r => { const game = p.games[r >> 1]; return `${game.season} ${weekName(game.season, game.week)}`; };
  return {
    trees: forest.trees, tested: said, errors: tested.map(game => game.error), accuracy: accuracy(tested), by_season: bySeason(tested),
    ...reliability(tested), importance: effects(forest, lesson.final.x),
    facts: { scores: lesson.rows.length, from: at(lesson.rows[0]), to: at(lesson.rows.at(-1)), average_points: mean(lesson.final.y) },
  };
}

function accuracy(tested) {
  const lined = tested.filter(game => game.line);
  const actual = lined.flatMap(game => game.score), centre = mean(actual), spread = mean(actual.map(value => (value - centre) ** 2));
  return [["This model", "expected"], ["Betting line", "line"], ["League average", "average"]].map(([name, column]) => {
    const errors = lined.flatMap(game => game.score.map((score, s) => score - game[column][s])), squared = mean(errors.map(error => error ** 2));
    const picked = lined.filter(game => game.score[0] !== game.score[1] && game[column][0] !== game[column][1]);
    return {
      Prediction: name, MAE: mean(errors.map(Math.abs)), RMSE: Math.sqrt(squared), "R²": 1 - squared / spread,
      "Margin MAE": mean(lined.map(game => Math.abs(game.score[0] - game.score[1] - (game[column][0] - game[column][1])))),
      "Higher score won": picked.length
        ? mean(picked.map(game => (game[column][0] > game[column][1]) === (game.score[0] > game.score[1]) ? 1 : 0)) : null,
      Games: lined.length,
    };
  });
}

const bySeason = tested => [...new Set(tested.map(game => game.season))].map(season => {
  const [model, line, average] = accuracy(tested.filter(game => game.season === season));
  return {
    Season: String(season), "This model": model.MAE, "Betting line": line.MAE, "League average": average.MAE,
    "This model's higher score won": model["Higher score won"], "Betting line's higher score won": line["Higher score won"], Games: model.Games,
  };
});

/** Win chances and ranges from the first `past` errors, one row of six numbers per game. */
function chancesFrom(expected, errors, past) {
  const column = side => Float64Array.from(expected, pair => pair[side]), error = side => Float64Array.from(errors, pair => pair[side]);
  const flat = engine.chances(column(0), column(1), error(0), error(1), Uint32Array.from(past));
  return expected.map((_, i) => flat.subarray(6 * i, 6 * i + 6));
}

/** How often teams given a certain chance won, judging each game only with errors from weeks before it. */
function reliability(tested, minimum = 200) {
  let week = 0;
  const past = tested.map((game, i) => {
    if (i && (game.season !== tested[i - 1].season || game.week !== tested[i - 1].week)) week = i;
    return week;
  });
  const judged = tested.map((_, i) => i).filter(i => past[i] >= minimum);
  if (!judged.length) return { calibration: [], range_held: null };
  const found = chancesFrom(judged.map(i => tested[i].expected), tested.map(game => game.error), judged.map(i => past[i]));
  const result = judged.map(i => (Math.sign(tested[i].score[0] - tested[i].score[1]) + 1) / 2);
  const edges = [0, 0.35, 0.5, 0.65, 1], calibration = [];
  for (let e = 0; e < 4; e++) {
    const inside = found.map((_, i) => i).filter(i => found[i][0] >= edges[e] && (found[i][0] < edges[e + 1] || e === 3));
    if (inside.length) calibration.push({
      "Home win chance": `${Math.round(100 * edges[e])}% to ${Math.round(100 * edges[e + 1])}%`,
      "Average chance": mean(inside.map(i => found[i][0])), "Actually won": mean(inside.map(i => result[i])), Games: inside.length,
    });
  }
  const held = judged.flatMap((i, k) => [0, 1].map(s => found[k][2 + 2 * s] <= tested[i].score[s] && tested[i].score[s] <= found[k][3 + 2 * s] ? 1 : 0));
  return { calibration, range_held: mean(held) };
}

/** How far a typical change in each input moves the prediction, and its share of the forest's improvement. */
function effects(forest, x) {
  const rows = x.length / WIDE, step = Math.floor(rows / 400) | 1, sample = [];
  for (let r = 0; r < rows; r += step) sample.push(...x.subarray(r * WIDE, (r + 1) * WIDE));
  return NAMES.map((name, k) => {
    const values = Array.from({ length: rows }, (_, r) => x[r * WIDE + k]), centre = mean(values);
    const spread = Math.sqrt(mean(values.map(value => (value - centre) ** 2)));
    const moved = [-0.5, 0.5].map(way => {
      const changed = Float64Array.from(sample);
      for (let at = k; at < changed.length; at += WIDE) changed[at] = centre + way * spread;
      return engine.predict(forest.trees, changed, WIDE);
    });
    return { input: INPUTS[name], share: forest.importance[k], points: mean(Array.from(moved[1], (value, i) => value - moved[0][i])) };
  });
}

const eastern = new Intl.DateTimeFormat("en-US", { timeZone: "America/New_York", hourCycle: "h23", year: "numeric", month: "numeric", day: "numeric", hour: "numeric", minute: "numeric" });
/** Kickoffs are published in Eastern time. */
export function kickoff(day, clock) {
  if (!day) return null;
  const wanted = Date.parse(`${day}T${/^\d\d:\d\d/.test(clock || "") ? clock.slice(0, 5) : "13:00"}Z`);
  const part = Object.fromEntries(eastern.formatToParts(wanted).map(({ type, value }) => [type, +value]));
  const shown = Date.UTC(part.year, part.month - 1, part.day, part.hour, part.minute);
  return new Date(2 * wanted - shown).toISOString().slice(0, 16) + "Z";
}

/** ESPN's short names where they differ from nflverse's. */
const ESPN = { WAS: "WSH", LA: "LAR" };
/** A season's games as live.js follows them. Only those nflverse gives ESPN's number for, with a known kickoff. */
export const followed = games => games.filter(game => game.espn && game.gameday && /^\d\d:\d\d/.test(game.gametime || "")).map(game => ({
  id: game.game_id, kickoff: Date.parse(kickoff(game.gameday, game.gametime)), final: game.home_score !== null && game.away_score !== null,
  teams: [now(game.home_team), now(game.away_team)], espn: String(game.espn), by: "abbreviation", sides: [now(game.home_team), now(game.away_team)].map(team => ESPN[team] || team),
}));
/** The games with a final score, among those the app shows. */
export const counted = games => games.filter(game => game.home_score !== null && game.away_score !== null).length;

/** Every listed game from the prepared week to the end of its season, with expected scores. `adjusted`: with the points for the assumed quarterbacks. */
export function comingGames(p, trees, adjusted = true) {
  const rows = [];
  for (let r = 0; r < p.points.length; r += 2) if (p.order[r] >= p.target && p.ready[r] && p.ready[r + 1]) rows.push(r, r + 1);
  const predicted = engine.predict(trees, take(p, rows), WIDE);
  const games = [];
  for (let i = 0; i < rows.length; i += 2) {
    const game = p.games[rows[i] >> 1];
    const said = [p.more[rows[i]], p.more[rows[i + 1]]], named = id => [id, p.names[id] || "the backup"];
    games.push({
      ...shown(game, [0, 1].map(s => predicted[i + s] + (adjusted ? said[s].points : 0))),
      ...(adjusted ? { passers: said.map(({ passer, points, others, assumed }) => ({ passer, name: p.names[passer] || null, points, others: others.map(named), assumed })) } : {}),
    });
  }
  return inOrder(games);
}

const shown = (game, expected) => ({
  week: game.week, game_id: game.game_id, home: game.home, away: game.away, neutral: game.location === "Neutral",
  regular: game.game_type === "REG", kickoff: kickoff(game.gameday, game.gametime), expected,
  line: [game.spread_line, game.total_line], final: game.home_score === null || game.away_score === null ? null : [game.home_score, game.away_score],
  sort: [game.week, game.gameday || "", game.gametime || "", game.game_id],
});
function inOrder(games) {
  games.sort((a, b) => { for (let k = 0; k < 4; k++) if (a.sort[k] !== b.sort[k]) return a.sort[k] < b.sort[k] ? -1 : 1; return 0; });
  games.forEach(game => delete game.sort);
  return games;
}

/** Games before the week, in this season and those tested, with what `tested` says was predicted for them, or null. */
export function pastGames(p, tested) {
  const seasons = new Set([p.season, ...p.games.filter(game => tested[game.game_id]).map(game => game.season)]);
  return [...seasons].sort().flatMap(season => inOrder(p.games.filter(game => game.season === season && game.order < p.target).map(game => {
    const said = tested[game.game_id];
    // Win chances need enough earlier errors.
    return { ...shown(game, null), season, ...(said && said[2] >= MIN_CHANCES ? { expected: said.slice(0, 2), seen: said[2] } : {}) };
  })));
}

/** Between two rounds: the next one's name while its games aren't listed yet. `over` after the Super Bowl. */
export function nextRound(games, season, week) {
  const listed = games.filter(game => game.season === season), last = regularWeeks(season) + ROUNDS.length;
  if (week < regularWeeks(season) || listed.some(game => game.week > week || game.home_score === null)) return { waiting: null, over: false };
  // A round isn't over while some of its games are still to be listed.
  if (playoffs(games, season).some(([round, , missing]) => round <= week && missing)) return { waiting: null, over: false };
  return week >= last ? { waiting: null, over: true } : { waiting: weekName(season, week + 1), over: false };
}

/** Each playoff round of a season: [week, name, games whose teams the league hasn't announced]. */
export const playoffs = (games, season) => ROUNDS.map((name, i) => {
  const week = regularWeeks(season) + 1 + i, listed = games.filter(game => game.season === season && game.week === week).length;
  return [week, name === "Conference" ? "Conference Championships" : name, Math.max([season >= 2020 ? 6 : 4, 4, 2, 1][i] - listed, 0)];
});

/** Final scores known entering the week, by game: what a saved model remembers having seen. */
export function results(p) {
  const out = {};
  p.games.forEach((game, g) => {
    if (!Number.isNaN(p.points[2 * g]) && !Number.isNaN(p.points[2 * g + 1])) out[game.game_id] = `${game.season} ${p.points[2 * g]}-${p.points[2 * g + 1]}`;
  });
  return out;
}

export function through(p) {
  const last = p.games.findLast((_, g) => !Number.isNaN(p.points[2 * g]));
  return `${last.season} ${weekName(last.season, last.week)}`;
}

/** Finished regular-season games before a week, for the standings. */
export const finished = (games, season, week) => games
  .filter(game => game.season === season && game.week < week && game.week <= regularWeeks(season) && game.home_score !== null && game.away_score !== null)
  .map(game => ({ home: now(game.home_team), away: now(game.away_team), score: [game.home_score, game.away_score] }));
