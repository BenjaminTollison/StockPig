/* The college (SEC) score model on the phone. predictor_core_gpu.py, team_stats.py, cfb_data.py and
   college_report.py are the reference; tests/test_phone_model.py checks that both give the same numbers. */

import * as engine from "./engine.js";
import { flag, number } from "./files.js";

export const RULES = { trees: 300, minLeaf: 40, looksAt: 14, seed: 42 };
const PENALTY = 1, HALF_LIFE_WEEKS = 10, WEEKS = 22;
export const DEFAULTS = { lookback_games: 8, first_season: 2024 };
export const PICKEM = { first_week: 1, last_week: 13, double_weeks: [1, 6, 7], once_only: true };
const EARLIER_GAMES = 40, MIN_ERRORS = 20;
export const PLAY_COLUMNS = [
  "game_id", "season", "week", "homeTeamId", "awayTeamId", "homeScore", "awayScore", "status_type_completed",
  "start.pos_team.id", "start.def_pos_team.id", "EPA", "pass", "rush", "sack", "turnover_vec", "penalty_no_play",
];
export const GAME_COLUMNS = [
  "game_id", "season", "week", "season_type", "start_date", "completed", "home_id", "home_team", "home_conference", "home_division", "home_points",
  "away_id", "away_team", "away_conference", "away_division", "away_points", "conference_game", "neutral_site", "notes",
];
export const GAME_EXTRAS = [];
export const TEAMS = {
  333: ["Alabama", "ALA"], 8: ["Arkansas", "ARK"], 2: ["Auburn", "AUB"], 57: ["Florida", "FLA"], 61: ["Georgia", "UGA"],
  96: ["Kentucky", "UK"], 99: ["LSU", "LSU"], 344: ["Mississippi State", "MSST"], 142: ["Missouri", "MIZ"], 201: ["Oklahoma", "OU"],
  145: ["Ole Miss", "MISS"], 2579: ["South Carolina", "SC"], 2633: ["Tennessee", "TENN"], 251: ["Texas", "TEX"],
  245: ["Texas A&M", "TA&M"], 238: ["Vanderbilt", "VAN"],
};
const SEC = new Set(Object.keys(TEAMS).map(Number)), INDEPENDENT = "FBS Independents";
/** With fewer teams a conference has no ranking of its own. Independents have no standings to compare with. */
const MIN_GROUP = 6;
export const ALL = "all";
export const LABELS = {
  is_home: "Playing at home",
  off_epa_per_play: "Offence: expected points added per play", off_pass_epa_per_play: "Offence: per pass play",
  off_rush_epa_per_play: "Offence: per rush", off_success_rate: "Offence: share of plays that gained expected points",
  off_pass_rate: "Offence: share of plays that were passes", off_turnover_rate: "Offence: turnovers per play",
  off_points_per_game: "Offence: points per game", off_plays_per_game: "Offence: plays per game",
  def_epa_allowed_per_play: "Defence: expected points allowed per play", def_pass_epa_allowed_per_play: "Defence: per pass play",
  def_rush_epa_allowed_per_play: "Defence: per rush", def_success_rate_allowed: "Defence: share of plays that gained expected points",
  def_sack_rate: "Defence: sacks per pass play", def_turnover_forced_rate: "Defence: turnovers won per play",
  def_points_allowed_per_game: "Defence: points allowed per game",
  rating: "Opponent-adjusted scoring rating (points)", opponent_rating: "The opponent's scoring rating (points)",
};
const NAMES = Object.keys(LABELS), WIDE = NAMES.length, OFFENCE = 8;
export const COUNTS = {
  offence: { off_epa_per_play: 1, off_pass_epa_per_play: 1, off_rush_epa_per_play: 1, off_success_rate: 1, off_turnover_rate: -1, off_points_per_game: 1 },
  defence: {
    def_epa_allowed_per_play: -1, def_pass_epa_allowed_per_play: -1, def_rush_epa_allowed_per_play: -1, def_success_rate_allowed: -1,
    def_sack_rate: 1, def_turnover_forced_rate: 1, def_points_allowed_per_game: -1,
  },
};
// plays, known EPA, EPA, passes, known, EPA, rushes, known, EPA, gained, turnovers, sacks
const SUMS = 12;

export const firstSeason = (settings, season) => Math.min(settings.first_season, season - 1);
/** Also the season before the first, so its early weeks have games to look back on. */
export const seasonsNeeded = (season, settings) => {
  const first = firstSeason(settings, season) - 1;
  return Array.from({ length: season - first + 1 }, (_, i) => first + i);
};
export const weekName = (season, week) => `Week ${week}`;

/** One season's plays, added up: [[game, season, week, home, away, home points, away points, finished, [team, off., def.]...]]. */
export function addUp(c) {
  const games = new Map();
  for (let i = 0; i < c.game_id.length; i++) {
    const id = c.game_id[i];
    if (id === null) continue;
    let game = games.get(id);
    if (!game) games.set(id, game = { head: [id, c.season[i], c.week[i], c.homeTeamId[i], c.awayTeamId[i], -1, -1, false], teams: new Map() });
    game.head[5] = Math.max(game.head[5], c.homeScore[i] ?? -1);
    game.head[6] = Math.max(game.head[6], c.awayScore[i] ?? -1);
    game.head[7] = game.head[7] || flag(c.status_type_completed[i]);
    const pass = flag(c.pass[i]), rush = flag(c.rush[i]);
    if (!(pass || rush) || flag(c.penalty_no_play[i])) continue;
    const epa = number(c.EPA[i]), known = !Number.isNaN(epa);
    for (const [column, from] of [["start.pos_team.id", 1], ["start.def_pos_team.id", 1 + SUMS]]) {
      const team = c[column][i];
      if (team === null) throw new Error("The published plays no longer say which team had the ball.");
      let row = game.teams.get(team);
      if (!row) { game.teams.set(team, row = new Array(1 + 2 * SUMS).fill(0)); row[0] = team; }
      row[from] += 1;
      if (known) { row[from + 1] += 1; row[from + 2] += epa; }
      if (pass) { row[from + 3] += 1; if (known) { row[from + 4] += 1; row[from + 5] += epa; } }
      if (rush) { row[from + 6] += 1; if (known) { row[from + 7] += 1; row[from + 8] += epa; } }
      if (known && epa > 0) row[from + 9] += 1;
      if (flag(c.turnover_vec[i])) row[from + 10] += 1;
      if (pass && flag(c.sack[i])) row[from + 11] += 1;
    }
  }
  return [...games.values()].map(game => [...game.head, ...game.teams.values()]);
}

/** A season's schedule with bowls and playoffs numbered after the regular season: cfb_data.place_postseason. */
export function readGames(c) {
  const DAY = 86400000, games = [];
  for (let i = 0; i < c.game_id.length; i++) {
    const start = c.start_date[i] ? Date.parse(c.start_date[i]) : NaN, conferences = [c.away_conference[i] || "", c.home_conference[i] || ""];
    const post = String(c.season_type[i]).toLowerCase() === "postseason";
    games.push({
      id: c.game_id[i], season: c.season[i], week: c.week[i], kind: String(c.season_type[i]).toLowerCase(), start: Number.isNaN(start) ? null : start,
      completed: flag(c.completed[i]) || (c.home_points[i] !== null && c.away_points[i] !== null),
      home: c.home_id[i], away: c.away_id[i], home_team: String(c.home_team[i]), away_team: String(c.away_team[i]),
      score: [c.home_points[i], c.away_points[i]],
      sec: [c.home_conference[i], c.away_conference[i]].map(name => (name || "").trim().toUpperCase() === "SEC"),
      neutral: flag(c.neutral_site[i]),
      // A bowl's or playoff round's name. Regular-season games have none.
      bowl: post ? c.notes[i] || "" : undefined, conferences: post ? conferences : undefined,
      // In the top division: home, away.
      fbs: [c.home_division[i] === "fbs", c.away_division[i] === "fbs"],
      // Each top-division side's conference: home, away.
      conf: ["home", "away"].map(side => (c[side + "_division"][i] === "fbs" && c[side + "_conference"][i]?.trim()) || null),
      // Counts in the conference standing: its championship game doesn't.
      conference: flag(c.conference_game[i]) && !(c.notes[i] || "").includes("Championship"),
    });
  }
  const regular = games.filter(game => game.kind === "regular"), began = new Map();
  for (const game of regular) if (game.start !== null) began.set(game.week, Math.min(began.get(game.week) ?? Infinity, game.start));
  const late = games.filter(game => game.kind === "postseason" && game.start !== null && began.has(game.week) && game.start - began.get(game.week) > 14 * DAY);
  if (late.length) {
    const first = Math.min(...late.map(game => game.start)), last = Math.max(...regular.map(game => game.week));
    for (const game of late) game.week = last + 1 + Math.floor(Math.floor((game.start - first) / DAY) / 7);
  }
  const seen = new Set();
  return games.filter(game => {
    if ([game.id, game.season, game.week, game.home, game.away].some(value => value === null) || seen.has(game.id)) return false;
    delete game.kind;
    return seen.add(game.id);
  });
}

export const secGame = game => game.sec[0] || game.sec[1] || SEC.has(game.home) || SEC.has(game.away);

const playoffGame = game => /College Football Playoff/.test(game.bowl || "");
/** Playoff games are listed before their teams are known. */
const decided = game => [[game.home, game.home_team], [game.away, game.away_team]].every(([id, name]) => id > 0 && !/^TB[AD]$/i.test(name));
/** What the app predicts: every game with an SEC team, and every top-division bowl and playoff game. The forest learns from everyone's games. */
export const predictedGame = game => (secGame(game) || (game.bowl !== undefined && game.fbs[0] && game.fbs[1])) && decided(game);

/** "College Football Playoff Quarterfinal at the Rose Bowl Presented by X" is "Playoff quarterfinal, Rose Bowl". */
export function bowlName(note) {
  const plain = note.replace(/ (Presented|Pres\.) by .*$| - Rescheduled.*$/i, "").trim();
  const playoff = /^College Football Playoff (First Round|Quarterfinal|Semifinal|National Championship)\b.*?(?: at the (.+))?$/.exec(plain);
  if (!playoff) return plain;
  const round = playoff[1] === "National Championship" ? "Playoff final" : "Playoff " + playoff[1].toLowerCase();
  return playoff[2] ? `${round}, ${playoff[2]}` : round;
}

export function defaultWeek(games, season, now = Date.now()) {
  const DAY = 86400000, weeks = new Map();
  for (const game of games) {
    if (game.season !== season || game.start === null) continue;
    const [low, high] = weeks.get(game.week) || [Infinity, -Infinity];
    weeks.set(game.week, [Math.min(low, game.start), Math.max(high, game.start)]);
  }
  if (!weeks.size) throw new Error(`No schedule is available for ${season}.`);
  const listed = [...weeks].sort((a, b) => a[0] - b[0]);
  const inside = listed.find(([, [low, high]]) => low - 2 * DAY <= now && now <= high + 2 * DAY);
  if (inside) return inside[0];
  const away = ([, [low, high]]) => Math.abs((low + high) / 2 - now);
  return listed.reduce((best, week) => away(week) < away(best) ? week : best)[0];
}

const orderOf = (season, week) => season * 100 + week;

/** Every team's finished games, oldest first. `sums` holds addUp()'s rows of every season needed. */
function teamGames(games, sums) {
  const about = new Map(games.map(game => [game.id, game])), teams = new Map();
  for (const [id, season, week, home, away, homeMost, awayMost, , ...sides] of sums) {
    const listed = about.get(id), order = orderOf(season, listed ? listed.week : week);
    const score = [homeMost < 0 ? listed?.score[0] ?? NaN : homeMost, awayMost < 0 ? listed?.score[1] ?? NaN : awayMost];
    [[home, 0], [away, 1]].forEach(([team, s]) => {
      if (!teams.has(team)) teams.set(team, []);
      const own = sides.find(row => row[0] === team);
      teams.get(team).push({ order, id, scored: score[s], allowed: score[1 - s], sums: own ? own.slice(1) : new Array(2 * SUMS).fill(0) });
    });
  }
  for (const list of teams.values()) list.sort((a, b) => a.order - b.order || a.id - b.id);
  return teams;
}

const divide = (top, bottom) => bottom ? top / bottom : 0;
const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
const average = values => { const known = values.filter(value => !Number.isNaN(value)); return known.length ? mean(known) : NaN; };

/** A team's own 15 numbers entering a week: eight of its offence, seven of its defence. */
function numbersOf(p, team, order) {
  const key = team + "|" + order;
  if (p.kept.has(key)) return p.kept.get(key);
  const before = (p.teams.get(team) || []).filter(game => game.order < order).slice(-p.settings.lookback_games);
  const total = new Array(2 * SUMS).fill(0);
  for (const game of before) for (let k = 0; k < 2 * SUMS; k++) total[k] += game.sums[k];
  const [o, d] = [total.slice(0, SUMS), total.slice(SUMS)];
  const out = [
    ...(o[0] ? [
      divide(o[2], o[1]), divide(o[5], o[4]), divide(o[8], o[7]), divide(o[9], o[0]), divide(o[3], o[0]), divide(o[10], o[0]),
      average(before.map(game => game.scored)), divide(o[0], before.length),
    ] : new Array(8).fill(0)),
    ...(d[0] ? [
      divide(d[2], d[1]), divide(d[5], d[4]), divide(d[8], d[7]), divide(d[9], d[0]), divide(d[11], d[3]), divide(d[10], d[0]),
      average(before.map(game => game.allowed)),
    ] : new Array(7).fill(0)),
  ];
  p.kept.set(key, out);
  return out;
}

const inputs = (p, team, other, home, order, expected) =>
  [home ? 1 : 0, ...numbersOf(p, team, order).slice(0, OFFENCE), ...numbersOf(p, other, order).slice(OFFENCE), ...expected];

/**
 * Points every team would be expected to score, from the scores before each week alone, over every
 * game with a top-division team. Lower-division teams, which play few of these, are rated as one, by the
 * division they were in at the time: nothing here may depend on later weeks.
 * predictor_core_gpu.Ratings.
 */
function rate(games, season, week) {
  const name = (team, top) => (top ? String(team) : "other"), sides = game => [name(game.home, game.fbs[0]), name(game.away, game.fbs[1])], at = game => game.season * WEEKS + game.week, target = season * WEEKS + week;
  const past = games.filter(game => orderOf(game.season, game.week) < orderOf(season, week) && (game.fbs[0] || game.fbs[1]) && game.score[0] !== null && game.score[1] !== null)
    .sort((a, b) => at(a) - at(b) || a.id - b.id);
  const teams = [...new Set(past.flatMap(sides))].sort(), place = new Map(teams.map((team, i) => [team, i]));
  // The last row has no score: it takes the fit on to the target week, past the newest results.
  const n = 2 * past.length + 1, order = new Float64Array(n), home = new Float64Array(n), team = new Uint32Array(n), opponent = new Uint32Array(n), points = new Float64Array(n);
  order[n - 1] = target; points[n - 1] = NaN;
  past.forEach((game, g) => sides(game).forEach((own, s, both) => {
    const r = 2 * g + s;
    order[r] = at(game); home[r] = s === 0 && !game.neutral ? 1 : 0; points[r] = game.score[s];
    team[r] = place.get(own); opponent[r] = place.get(both[1 - s]);
  }));
  const { ratings, solution } = engine.ratings(order, home, team, opponent, points, Math.max(teams.length, 1), target, PENALTY, HALF_LIFE_WEEKS);
  const of = (own, other, atHome) => {
    const us = place.get(own), them = place.get(other);
    return solution[0] + (atHome ? solution[1] : 0) + (us === undefined ? 0 : solution[2 + us]) + (them === undefined ? 0 : solution[2 + teams.length + them]);
  };
  return {
    // Not in the first season, when the week the ratings begin depends on how many teams turn up later.
    before: new Map(past.map((game, g) => [game.id, [ratings[2 * g], ratings[2 * g + 1]]]).filter((_, g) => past[g].season > past[0].season)),
    matchup(home, away, neutral, fbs = [true, true]) {
      const [ours, theirs] = [name(home, fbs[0]), name(away, fbs[1])];
      return [of(ours, theirs, !neutral), of(theirs, ours, false)];
    },
  };
}

/** At a neutral site both teams count as playing away. */
const atHome = (game, home) => (game.neutral ? 0 : home);

/** A week's games and every scored row before it, before any model is involved. */
export function prepare(games, sums, season, week, settings) {
  const p = { season, week, settings, games, teams: teamGames(games, sums), kept: new Map(), rows: [], ratings: rate(games, season, week) };
  const target = orderOf(season, week), first = firstSeason(settings, season), played = new Set(sums.map(row => row[0]));
  const past = games.filter(game => orderOf(game.season, game.week) < target && game.season >= first
    && game.score[0] !== null && game.score[1] !== null && (game.fbs[0] || game.fbs[1]) && played.has(game.id));
  for (const game of past) {
    // The errors of games between two top-division teams, or with an SEC team, count. Accuracy is reported on those the app shows.
    const order = orderOf(game.season, game.week), [ours, theirs] = p.ratings.before.get(game.id) || [NaN, NaN], isShown = predictedGame(game), counts = isShown || (game.fbs[0] && game.fbs[1]);
    if (Number.isNaN(ours) || Number.isNaN(theirs)) continue;
    for (const [team, other, home] of [[game.away, game.home, 0], [game.home, game.away, 1]]) {
      const x = inputs(p, team, other, atHome(game, home), order, home ? [ours, theirs] : [theirs, ours]);
      // No signal at all: the team has no earlier games in the loaded seasons.
      if (x.slice(1, 1 + 15).some(value => value !== 0)) p.rows.push({ game, order, home, x, counts, shown: isShown, points: game.score[home ? 0 : 1] });
    }
  }
  const at = game => game.start ?? Infinity;
  p.rows.sort((a, b) => a.order - b.order || (at(a.game) === at(b.game) ? 0 : at(a.game) - at(b.game)) || a.game.id - b.game.id || a.home - b.home);
  return p;
}

const lesson = rows => ({ x: Float64Array.from(rows.flatMap(row => row.x)), y: Float64Array.from(rows, row => row.points) });

function bothInputs(p, game, order) {
  const [home, away] = p.ratings.matchup(game.home, game.away, game.neutral, game.fbs);
  return [...inputs(p, game.home, game.away, atHome(game, 1), order, [home, away]), ...inputs(p, game.away, game.home, 0, order, [away, home])];
}

/** What to grow: the forest that predicts, and one for every past week from the games before it. */
export function lessons(p) {
  const count = new Set(p.rows.map(row => row.game.id)).size;
  if (count < EARLIER_GAMES + 20) throw new Error(`Only ${count} historical games are available; choose an earlier first season.`);
  const weeks = [];
  for (const order of new Set(p.rows.map(row => row.order))) {
    const past = p.rows.filter(row => row.order < order), asked = p.rows.filter(row => row.order === order && row.counts);
    if (asked.length && new Set(past.map(row => row.game.id)).size >= EARLIER_GAMES) weeks.push({ rows: asked, ...lesson(past), asked: lesson(asked).x });
  }
  return { rules: RULES, rows: p.rows, final: lesson(p.rows), weeks };
}

/** The tested weeks' games in date order, those with both teams' predictions. */
export function testedGames(p, lesson, answers) {
  const games = new Map();
  lesson.weeks.forEach((week, i) => {
    const plain = mean(week.y);
    week.rows.forEach(({ game, home, shown }, k) => {
      if (!games.has(game.id)) games.set(game.id, {
        id: game.id, season: game.season, week: game.week, shown, even: game.neutral && game.week > PICKEM.last_week,
        expected: [null, null], score: game.score, average: [plain, plain], line: null,
      });
      games.get(game.id).expected[home ? 0 : 1] = answers[i][k];
    });
  });
  return [...games.values()].filter(game => !game.expected.includes(null));
}

/** Everything learned: what Train saves. `answers` has one array per week of `lesson.weeks`. */
export function learned(p, lesson, forest, answers) {
  const tested = lesson.weeks.flatMap((week, i) => {
    const plain = mean(week.y);
    return week.rows.map((row, k) => ({ game: row.game.id, shown: row.shown, home: row.home, actual: row.points, expected: answers[i][k], average: plain }));
  });
  const pairs = new Map(), said = new Map();
  for (const row of tested) {
    if (!pairs.has(row.game)) pairs.set(row.game, []);
    pairs.get(row.game)[row.home ? 0 : 1] = row.actual - row.expected;
  }
  const errors = [...pairs.values()].filter(pair => pair[0] !== undefined && pair[1] !== undefined);
  // What was predicted for past weeks, and how many error pairs were known by then.
  let known = 0;
  lesson.weeks.forEach((week, i) => {
    week.rows.forEach((row, k) => {
      if (!row.shown) return;
      if (!said.has(row.game.id)) said.set(row.game.id, [null, null, known]);
      said.get(row.game.id)[row.home ? 0 : 1] = Math.max(answers[i][k], 0);
    });
    known += new Set(week.rows.map(row => row.game.id).filter(id => pairs.get(id)[0] !== undefined && pairs.get(id)[1] !== undefined)).size;
  });
  const seen = tested.filter(row => row.shown), centre = mean(seen.map(row => row.actual)), spread = mean(seen.map(row => (row.actual - centre) ** 2));
  const at = row => `${row.game.season} Week ${row.game.week}`;
  return {
    trees: forest.trees, tested: Object.fromEntries([...said].filter(([, [home, away]]) => home !== null && away !== null)), errors, all_errors: errors.length >= MIN_ERRORS ? [] : tested.map(row => row.actual - row.expected),
    accuracy: [["This model", "expected"], ["League average", "average"]].map(([name, column]) => {
      const off = seen.map(row => row.actual - row[column]), squared = mean(off.map(error => error ** 2));
      return { Prediction: name, MAE: mean(off.map(Math.abs)), RMSE: Math.sqrt(squared), "R²": 1 - squared / spread, Games: new Set(seen.map(row => row.game)).size };
    }),
    importance: NAMES.map((name, k) => ({ input: LABELS[name], share: forest.importance[k] })).sort((a, b) => b.share - a.share),
    facts: { scores: lesson.rows.length, from: at(lesson.rows[0]), to: at(lesson.rows.at(-1)), average_points: mean(lesson.final.y) },
  };
}

/** Every predicted game from the week on, with expected scores from the teams' numbers entering the week. */
export function comingGames(p, trees) {
  const order = orderOf(p.season, p.week);
  const listed = p.games.filter(game => game.season === p.season && game.week >= p.week && predictedGame(game));
  const found = engine.predict(trees, Float64Array.from(listed.flatMap(game => bothInputs(p, game, order))), WIDE).map(points => Math.max(points, 0));
  return listed.map((game, i) => shown(game, [found[2 * i], found[2 * i + 1]])).sort(byKickoff);
}

/** Games before the week, in this season and those tested, with what `tested` says was predicted for them, or null. */
export function pastGames(p, tested) {
  const seasons = new Set([p.season, ...p.games.filter(game => tested[game.id]).map(game => game.season)]);
  return p.games.filter(game => seasons.has(game.season) && orderOf(game.season, game.week) < orderOf(p.season, p.week) && predictedGame(game))
    .map(game => ({ ...shown(game, null), season: game.season, ...said(tested[game.id]) })).sort((a, b) => a.season - b.season || byKickoff(a, b));
}
/** Win chances need enough earlier errors. */
const said = found => (found && found[2] >= MIN_ERRORS ? { expected: found.slice(0, 2), seen: found[2] } : {});

const shown = (game, expected) => ({
  week: game.week, game_id: String(game.id), home: String(game.home), away: String(game.away), neutral: game.neutral,
  bowl: game.bowl === undefined ? null : bowlName(game.bowl), conferences: game.conferences || null, sec: secGame(game), playoff: playoffGame(game), regular: game.week <= PICKEM.last_week,
  kickoff: game.start === null ? null : new Date(game.start).toISOString().slice(0, 16) + "Z", expected, line: null,
  final: game.completed && game.score[0] !== null && game.score[1] !== null ? game.score : null,
});
const byKickoff = (a, b) => a.week - b.week || ((a.kickoff || "") < (b.kickoff || "") ? -1 : (a.kickoff || "") > (b.kickoff || "") ? 1 : 0) || (a.game_id < b.game_id ? -1 : 1);

/** Once the regular season is over: the playoff rounds still without teams. */
export function postseason(p) {
  const season = p.games.filter(game => game.season === p.season);
  if (p.week <= Math.max(...season.filter(game => game.bowl === undefined).map(game => game.week))) return null;
  const playoff = season.filter(playoffGame), open = playoff.filter(game => !decided(game)), undecided = [];
  for (const [round, games] of [["Quarterfinal", 4], ["Semifinal", 2], ["National Championship", 1]]) {
    const listed = playoff.filter(game => decided(game) && game.bowl.includes(round)).length;
    const kickoffs = open.filter(game => game.bowl.includes(round) && game.start !== null).map(game => game.start);
    if (listed < games) undecided.push({ round: bowlName("College Football Playoff " + round), games: games - listed, kickoff: kickoffs.length ? Math.min(...kickoffs) : null });
  }
  return { undecided };
}

/** Names of the opponents from outside the conference, in every season that can be looked back on. The latest name wins. */
export const others = p => Object.fromEntries(p.games.filter(predictedGame).sort((a, b) => a.season - b.season)
  .flatMap(game => [[game.home, game.home_team], [game.away, game.away_team]]).filter(([team]) => !SEC.has(team)));

/** A season's top-division teams: {id: {name, conference}}. Copies of the schedule from before conferences were kept know only the SEC's. */
export function topTeams(games, season) {
  const teams = {};
  for (const game of games) if (game.season === season) [game.home, game.away].forEach((id, side) => {
    if (!game.fbs[side] || !(id > 0)) return;
    const conference = game.conf?.[side] || teams[id]?.conference || (SEC.has(id) ? "SEC" : null);
    teams[id] = { name: TEAMS[id]?.[0] || [game.home_team, game.away_team][side], conference };
  });
  return teams;
}

/** What can be ranked: [[name, its teams]...], every top-division team first, then the conferences by name. */
export function groups(teams) {
  const found = new Map();
  for (const [id, { conference }] of Object.entries(teams)) if (conference && conference !== INDEPENDENT) found.set(conference, [...(found.get(conference) || []), id]);
  return [[ALL, Object.keys(teams)], ...[...found].filter(([, members]) => members.length >= MIN_GROUP).sort(([a], [b]) => (a < b ? -1 : 1))];
}

/** How far off the tested weeks' predictions were in games of each group's teams: [[name, games, error]...]. `answers` has null for a week that isn't known. */
export function groupErrors(lesson, answers, groups) {
  const rows = lesson.weeks.flatMap((week, i) => (answers[i] ? week.rows.map((row, k) => ({ game: row.game, off: Math.abs(row.points - answers[i][k]) })) : []));
  return groups.map(([name, members]) => {
    const own = new Set(members.map(Number)), theirs = rows.filter(({ game }) => own.has(game.home) || own.has(game.away));
    return [name, new Set(theirs.map(({ game }) => game.id)).size, theirs.length ? mean(theirs.map(({ off }) => off)) : null];
  });
}

/** Teams' own numbers entering the week. */
export function teamInputs(p, teams = Object.keys(TEAMS)) {
  return Object.fromEntries(teams.map(team => {
    const row = numbersOf(p, +team, orderOf(p.season, p.week));
    return [team, Object.fromEntries(NAMES.slice(1, 1 + row.length).map((name, k) => [name, row[k]]))];
  }));
}

export const results = p => Object.fromEntries(p.rows.map(row => [row.game.id, `${row.game.season} ${row.game.score[0]}-${row.game.score[1]}`]));
export const through = p => `${p.rows.at(-1).game.season} Week ${p.rows.at(-1).game.week}`;

/** Finished games before a week, for the standings: all of them, or only those that count in the conference of `members`. */
export const finished = (games, season, week, members = null) => games
  .filter(game => game.season === season && game.week < week && game.score[0] !== null && game.score[1] !== null && (!members || (game.conference && members.includes(String(game.home)) && members.includes(String(game.away)))))
  .map(game => ({ home: String(game.home), away: String(game.away), score: game.score }));

/** A season's games as live.js follows them: those the app shows. Our numbers for games and teams are ESPN's own. */
export const followed = games => games.filter(game => predictedGame(game) && game.start !== null).map(game => ({
  id: String(game.id), kickoff: game.start, final: game.score[0] !== null && game.score[1] !== null, teams: [String(game.home), String(game.away)], espn: String(game.id), by: "id", sides: [String(game.home), String(game.away)],
}));
/** The games with a final score, among those the app shows. */
export const counted = games => games.filter(game => predictedGame(game) && game.score[0] !== null && game.score[1] !== null).length;

/** The week's first kickoff with one of `members`, or anyone's: a poll published after it doesn't count. */
export function firstKickoff(games, season, week, members = Object.keys(TEAMS)) {
  const ours = new Set(members.map(Number));
  const listed = games.filter(game => game.season === season && game.week === week && game.start !== null);
  const own = listed.filter(game => ours.has(game.home) || ours.has(game.away));
  return listed.length ? Math.min(...(own.length ? own : listed).map(game => game.start)) : null;
}

/** Every pairing of some teams, the SEC's unless others are given, at both homes, with their numbers entering the week. */
export function pairings(p, teams = Object.keys(TEAMS)) {
  const order = orderOf(p.season, p.week), sides = [], x = new Float64Array(2 * teams.length * (teams.length - 1) * WIDE);
  for (const team of teams) for (const other of teams) for (const home of team === other ? [] : [1, 0]) {
    const [ours, theirs] = home ? p.ratings.matchup(+team, +other) : p.ratings.matchup(+other, +team).reverse();
    x.set(inputs(p, +team, +other, home, order, [ours, theirs]), sides.length * WIDE);
    sides.push([team, other]);
  }
  return { teams, stats: teamInputs(p, teams), x, width: WIDE, sides };
}
