/* Everything behind the page: the data, the saved models, training and the numbers a report shows.
   Runs in its own worker; app.js asks it questions and draws the answers. */

import * as engine from "./engine.js";
import * as nfl from "./nfl.js";
import * as quarterbacks from "./quarterbacks.js";
import { extrasOf, layoutOf } from "./files.js";
import * as college from "./college.js";
import * as learn from "./learn.js";
import * as ranking from "./ranking.js";
import * as trying from "./backtest.js";
import * as optimal from "./optimize.js";
import * as store from "./store.js";
import * as live from "./live.js";

const LEAGUES = { nfl, college };
// Raise this when saved models or files from before can't be used any more.
const VERSION = 1;
const DAY = 86400000, KEEP_MODELS = 4, KEEP_WEEKS = 3000, TRIED_SEASONS = 2, SETTLED = 9 * DAY;
// Lowest, highest and whether it must be a whole number: training.py's limits.
const LIMITS = {
  nfl: { history_games: [4, 40, true], half_life_games: [1, 40, false], train_seasons: [1, 6, true] },
  college: { lookback_games: [3, 15, true], first_season: [2018, 2100, true] },
};

// ---------------------------------------------------------------- workers

// Android's WebView can't start a worker from a worker, so the page does it and passes on a line to it.
const hired = new Map();
function hire(broken) {
  const { port1, port2 } = new MessageChannel(), id = crypto.randomUUID();
  hired.set(id, broken);
  postMessage({ hire: id, port: port2 }, [port2]);
  return {
    listen: heard => { port1.onmessage = heard; },
    postMessage: message => port1.postMessage(message),
    terminate: () => { hired.delete(id); port1.close(); postMessage({ fire: id }); },
  };
}

/** A few workers that take jobs as they become free. */
class Crew {
  constructor(size) {
    this.members = Array.from({ length: size }, () => hire(why => this.stop(new Error(why || "The phone couldn't start a calculation."))));
    this.waiting = new Map();
    this.free = [...this.members];
    this.queue = [];
    this.count = 0;
    for (const member of this.members) {
      member.listen(({ data }) => {
        const { resolve, reject } = this.waiting.get(data.id);
        this.waiting.delete(data.id);
        this.free.push(member);
        if (data.error) reject(new Error(data.error)); else resolve(data.result);
        this.next();
      });
    }
  }
  run(name, job) {
    if (this.stopped) return Promise.reject(this.stopped);
    return new Promise((resolve, reject) => { this.queue.push({ name, job, resolve, reject }); this.next(); });
  }
  next() {
    while (this.free.length && this.queue.length) {
      const { name, job, resolve, reject } = this.queue.shift(), id = ++this.count;
      this.waiting.set(id, { resolve, reject });
      this.free.pop().postMessage({ id, name, job });
    }
  }
  stop(reason) {
    this.stopped = reason;
    this.members.forEach(member => member.terminate());
    [...this.waiting.values(), ...this.queue].forEach(({ reject }) => reject(reason));
    this.waiting.clear();
    this.queue = [];
    this.free = [];
  }
}
// Half the cores, so the phone stays usable; more than four gain little.
const crewSize = Math.max(1, Math.min(4, Math.floor((navigator.hardwareConcurrency || 2) / 2)));

// ---------------------------------------------------------------- data

let packed = null;
const files = new Map();
/** A file's new rows. Rankings made from the old ones go, and those under way aren't kept. */
let renewals = 0;
function renew(key, file) { files.set(key, file); grouped = null; renewals++; }
/** Whether any of these had only a stand-in when it was last asked for. */
const anyUnread = keys => keys.some(key => !files.has(key));

/** Reads each file once, so that a long run isn't changed by results that arrive meanwhile. */
function pinned() {
  const kept = new Map();
  return { now: null, rowsOf: async key => {
    if (!kept.get(key)) kept.set(key, await rowsOf(key));
    return kept.get(key);
  } };
}
/** Games' ESPN numbers, conferences and quarterbacks, where a copy has none. Nothing else is taken over. */
function fillIn(rows, shipped) {
  const idOf = game => game.game_id ?? game.id, sides = game => [game.home ?? "", game.away ?? "", game.home_team, game.away_team].join(), known = new Map(shipped.map(game => [idOf(game), game]));
  return rows.map(game => {
    const same = known.get(idOf(game)), added = {};
    // Only for the same teams on the same sides, by number and name.
    if (same && sides(same) === sides(game)) for (const name of ["espn", "conf", "home_qb_id", "away_qb_id"]) if (!(name in game) && same[name]) added[name] = same[name];
    return { ...game, ...added };
  });
}
/** A published file's rows: the newest kept copy, else the one shipped with the app, else null. */
async function rowsOf(key) {
  if (!files.has(key)) {
    let kept = await store.getOr("files", key, "unreadable");
    const unreadable = kept === "unreadable";
    if (kept?.version !== layoutOf(key)) kept = null;
    if (!kept && packed.files.includes(key)) kept = await (await fetch(`../pack/${key}.json`)).json();
    // A copy from an earlier version gets the details it lacks from the shipped one, until it is downloaded again.
    if (kept && (kept.extras || 0) < extrasOf(key) && packed.files.includes(key)) kept = { ...kept, rows: fillIn(kept.rows, (await (await fetch(`../pack/${key}.json`)).json()).rows) };
    // Only for now: the next question tries to read the kept copy again.
    if (unreadable) return kept || null;
    files.set(key, kept || null);
  }
  return files.get(key);
}

/** The season running or coming up: seasons run into January or February. */
const seasonNow = () => { const now = new Date(); return now.getUTCFullYear() - (now.getUTCMonth() < 6 ? 1 : 0); };

async function currentSeason(league) {
  if (league === "nfl") return Math.max(...((await rowsOf("nfl-games"))?.rows || []).map(game => game.season));
  const season = seasonNow();
  return (await rowsOf(`college-games-${season}`))?.rows.length ? season : season - 1;
}

const playKeys = (league, season, settings) => LEAGUES[league].seasonsNeeded(season, settings).map(year => `${league}-plays-${year}`);
const gameKeys = (league, season, settings) => league === "nfl" ? ["nfl-games"]
  : college.seasonsNeeded(season, settings).map(year => `college-games-${year}`);

const newestRows = key => rowsOf(key);
async function load(league, season, settings, rowsOf = newestRows) {
  const gather = async keys => (await Promise.all(keys.map(rowsOf))).flatMap(file => file?.rows || []);
  const keys = playKeys(league, season, settings), missing = [];
  for (const key of [...keys, ...gameKeys(league, season, settings)]) {
    // The season under way may have no plays yet.
    if (!await rowsOf(key) && !key.endsWith(`plays-${season}`)) missing.push(key);
  }
  if (missing.length) throw new Error("Some earlier seasons for these settings haven't been downloaded yet. They load by themselves when the phone is online.");
  return { games: await gather(gameKeys(league, season, settings)), sums: await gather(keys), ...(league === "nfl" ? { about: await aboutGames(season, rowsOf) } : {}) };
}
/** What the forest can't know from recent form. Files that aren't there are left out: the predictions work without them. */
async function aboutGames(season, rowsOf = newestRows) {
  const gather = async kind => (await Promise.all(quarterbacks.filesNeeded(season).filter(key => key.startsWith("nfl-" + kind)).map(rowsOf))).flatMap(file => file?.rows || []);
  return { known: quarterbacks.known(await gather("passing"), await gather("charts"), await gather("injuries")) };
}

/** The saved training settings. When they can't be read, the defaults stand in and `lost` says so. */
async function settingsOf(league) {
  const kept = await store.getOr("settings", league, "unreadable"), lost = kept === "unreadable";
  return { settings: { ...LEAGUES[league].DEFAULTS, ...(lost ? {} : kept) }, lost };
}

let reader = null;
let refreshing = Promise.resolve();
/** Looks for newer files. The app itself limits how often each one is really asked about. `pressed`: the person asked. */
function refresh(league, pressed = false) {
  const turn = refreshing.then(() => refreshNow(league, pressed === true));
  refreshing = turn.catch(() => {});
  return turn;
}

async function refreshNow(league, pressed) {
  const { settings } = await settingsOf(league), finals = await finalsOf(league);
  // `asked` counts this season's files that a server was really asked about; `until` is when a server that refused may be asked again.
  const said = { changed: false, problem: null, checked: 0, pressed, asked: 0, until: 0, results: 0 };
  // College games come first: they say which season is on.
  const first = league === "nfl" ? "nfl-games" : `college-games-${seasonNow()}`;
  await update(league, first, false, said);
  const season = await currentSeason(league), record = (await modelFor(league, await currentWeek(league)))?.record, wanted = new Set();
  for (const used of [settings, record?.settings]) {
    if (used) [...gameKeys(league, season, used), ...playKeys(league, season, used)].forEach(key => wanted.add(key));
  }
  // Passing from before last season is settled, so its copy stays.
  if (league === "nfl") for (const key of quarterbacks.filesNeeded(season)) if (!key.startsWith("nfl-passing") || +key.slice(-4) >= season - 1 || !await rowsOf(key)) wanted.add(key);
  for (const key of wanted) if (key !== first) await update(league, key, !key.endsWith(String(season)), said);
  if (league === "college") await updatePolls(season, (await currentWeek(league)).week, said);
  said.results = Math.max(0, await finalsOf(league) - finals);
  return said;
}
/** How many of this season's shown games have a final score. */
async function finalsOf(league) {
  const season = await currentSeason(league), rows = (await rowsOf(league === "nfl" ? "nfl-games" : `college-games-${season}`))?.rows || [];
  return LEAGUES[league].counted(rows.filter(game => game.season === season));
}

/** Scores of games under way, for showing only: {games: {id: entry}, failed, asked}. ESPN is asked once at most, and only when a game is due or under way. */
async function liveScores(league, pressed = false) {
  const now = Date.now(), season = await currentSeason(league), rows = (await rowsOf(league === "nfl" ? "nfl-games" : `college-games-${season}`))?.rows || [];
  const followed = LEAGUES[league].followed(rows.filter(game => game.season === season)), kept = await store.getOr("settings", "live-" + league);
  const said = { games: live.stillGood(kept?.games || {}, followed, now), failed: !!kept?.failed, asked: false }, day = live.dayOf(followed, said.games, now);
  if (day) {
    try {
      const answer = await fetch(`/remote/live-${league}-${day}/json${pressed === true ? "?pressed=1" : ""}`);
      // Asked a moment ago, or ESPN wants to be left alone: what is known stays.
      if (answer.status === 503) return said;
      said.asked = true;
      if (answer.status !== 200) throw new Error(`ESPN's scoreboard didn't load (${answer.status}).`);
      const found = live.readScores(await answer.json(), followed, now);
      said.games = { ...Object.fromEntries(Object.entries(said.games).filter(([, entry]) => entry.stop)), ...found };
      said.failed = false;
    } catch (error) {
      // Everything else works without them.
      console.warn("live", error);
      said.failed = true;
    }
  } else said.failed = false;
  await store.put("settings", "live-" + league, { games: said.games, failed: said.failed }).catch(problem => console.warn("live", problem));
  return said;
}

async function update(league, key, old, said) {
  const kept = await rowsOf(key), looked = await store.getOr("settings", "looked-" + key);
  const standIn = anyUnread([key]);
  // A finished season is corrected now and then: once a day is enough, unless its copy needs replacing.
  if (old && kept && !standIn && looked && Date.now() - looked < DAY) return;
  const behind = (kept?.extras || 0) < extrasOf(key);
  try {
    const found = await (await fetch(`/remote/${key}/check${said.pressed && !old ? "?pressed=1" : ""}`)).json();
    if (found.problem) said.problem = found.problem;
    said.checked = Math.max(said.checked, found.checked || 0);
    if (found.state === "wait") said.until = Math.max(said.until || 0, found.until || 0); else if (!old) said.asked++;
    if (found.state !== "ok") return;
    if (old) await store.put("settings", "looked-" + key, Date.now());
    if (found.etag === kept?.etag && !behind) {
      // The copy shipped with the app is the current one, so it replaces the one that can't be read.
      if (standIn) {
        const file = { ...kept, version: layoutOf(key) };
        await store.put("files", key, file);
        files.set(key, file);
      }
      return;
    }
    if (!reader || reader.stopped) reader = new Crew(1);
    const rows = await reader.run("read", { league, plays: key.includes("-plays-"), key, etag: found.etag, size: found.size });
    // Before a season's first report, nobody is ruled out.
    if (!rows.length && !key.startsWith("nfl-injuries")) throw new Error("The published file is empty.");
    const file = { version: layoutOf(key), extras: extrasOf(key), etag: found.etag, rows };
    await store.put("files", key, file);
    renew(key, file);
    said.changed = true;
  } catch (error) {
    // The last good copy stays.
    console.warn(key, error);
    said.problem = error.message;
  }
}

async function updatePolls(season, week, said) {
  const key = `polls-${season}-${week}`, kept = (await rowsOf(key))?.rows, kickoff = college.firstKickoff((await rowsOf(`college-games-${season}`)).rows, season, week);
  if (kept?.same_as) return updatePolls(season, kept.same_as, said);
  if (kept?.settled) return;
  try {
    const answer = await fetch(`/remote/${key}/json`);
    if (answer.status !== 200) return;
    const found = ranking.readPolls(await answer.json(), season, week);
    if (!found.same_as && !Object.keys(found.polls).length) return;
    const file = { version: layoutOf(key), rows: { ...found, settled: kickoff !== null && Date.now() > kickoff + SETTLED } };
    await store.put("files", key, file);
    renew(key, file);
    said.changed = true;
    if (found.same_as) await updatePolls(season, found.same_as, said);
  } catch (error) {
    // The page works without the polls.
    console.warn(key, error);
  }
}

async function pollsFor(games, season, week, members) {
  let kept = (await rowsOf(`polls-${season}-${week}`))?.rows;
  if (kept?.same_as) kept = (await rowsOf(`polls-${season}-${kept.same_as}`))?.rows;
  return ranking.before(kept?.polls || {}, college.firstKickoff(games, season, week, members));
}

// ---------------------------------------------------------------- models

async function currentWeek(league) {
  const season = await currentSeason(league), key = league === "nfl" ? "nfl-games" : `college-games-${season}`;
  const games = (await rowsOf(key))?.rows;
  if (!games?.length) throw new Error("There is no schedule yet. It loads by itself when the phone is online.");
  const week = LEAGUES[league].defaultWeek(games, season), listed = games.filter(game => game.season === season);
  return { season, week, games: listed, ahead: listed.filter(game => game.week >= week).map(game => String(game.game_id ?? game.id)) };
}

/** The best saved model that hasn't seen this week's results: training.find_model. */
async function modelFor(league, { season, week, ahead }) {
  const { settings } = await settingsOf(league);
  const usable = (await store.all("models")).filter(({ record }) =>
    record.league === league && record.version === VERSION && learn.mayPredict(record, season, week, ahead));
  const better = (a, b) => a.record.season - b.record.season || a.record.week - b.record.week
    || learn.sameSettings(a.record.settings, settings) - learn.sameSettings(b.record.settings, settings) || a.record.trained_at - b.record.trained_at;
  return usable.sort(better).at(-1) || null;
}

// ---------------------------------------------------------------- the report

async function report(league) {
  const model = LEAGUES[league], now = await currentWeek(league), { season, week } = now;
  const { settings, lost } = await settingsOf(league), saved = await modelFor(league, now), used = saved?.record.settings || settings;
  const { games, sums, about } = await load(league, season, used), p = model.prepare(games, sums, season, week, used, { ...about, chosen: await chosenStarters(now) });
  const weeks = [...new Set(now.games.map(game => game.week))].sort((a, b) => a - b);
  const out = {
    league, season, week, settings, settings_lost: lost, used, defaults: model.DEFAULTS, week_names: Object.fromEntries(weeks.map(w => [w, model.weekName(season, w)])),
    last_plan_week: league === "nfl" ? Math.max(...now.games.filter(game => game.game_type === "REG").map(game => game.week)) : model.PICKEM.last_week,
    rules: model.PICKEM, stats_through: model.through(p), rankings: null,
    teams: Object.entries(model.TEAMS).map(([id, name]) => ({ id, name: [name].flat()[0], short: league === "nfl" ? id : name[1] })),
    others: league === "nfl" ? {} : model.others(p), labels: model.LABELS, model: null, postseason: league === "nfl" ? null : model.postseason(p),
    past: model.pastGames(p, saved?.made.tested || {}), old_method: !!saved && (saved.record.method || 1) !== learn.METHOD[league],
    used_text: learn.describe[league](used), ...(league === "nfl" ? model.nextRound(games, season, week) : { groups: model.groups(model.topTeams(games, season)).map(([name, members]) => [name, members.length]) }),
  };
  // By season, with the season under way always among them.
  if (league === "nfl") out.rounds = Object.fromEntries([...new Set([season, ...out.past.map(game => game.season)])].map(year => [year, model.playoffs(games, year)]));
  // [season, week, name] of every week that can be looked back on.
  out.past_weeks = [...new Map(out.past.map(game => [game.season + "|" + game.week, [game.season, game.week, model.weekName(game.season, game.week)]])).values()];
  const names = Object.keys(model.LABELS).filter(name => !["home", "is_home", "rating", "opponent_rating"].includes(name));
  out.input_names = names.map(name => model.LABELS[name]);
  const ahead = weeks.filter(w => w >= week).map(w => [w, weekGames(league, { ...now, week: w })]);
  [out.schedule_week, out.schedule] = ahead.find(([, games]) => games.length) || [week, []];
  if (out.postseason) out.schedule = ahead.flatMap(([, games]) => games).filter(game => !game.final).sort((a, b) => ((a.kickoff || "~") < (b.kickoff || "~") ? -1 : 1));
  if (saved) {
    const { trees, tested, ...made } = saved.made, { results, ...record } = saved.record, adjusted = league === "nfl" && !out.old_method;
    Object.assign(out, made, {
      model: { ...made.facts, ...model.RULES, ...used }, record: { ...record, line: `${record.rows.toLocaleString("en-US")} rows, ${learn.describe[league](used)}, through ${record.through}` },
      rankings: await ranked(league, p, games, sums, trees, { about: adjusted ? about : {} }), games: model.comingGames(p, trees, adjusted), changes: learn.outOfDate(league, saved.record, lost ? used : settings, model.results(p)),
    });
    out.inputs = Object.fromEntries(Object.entries(out.rankings.stats).map(([team, row]) => [team, names.map(name => row[name])]));
  }
  return out;
}

/** Starters the person chose for games still to be played: {game: [home, away]}, as quarterbacks.js reads them. */
async function chosenStarters({ games, week }) {
  const open = new Set(games.filter(game => game.week >= week && (game.home_score ?? null) === null).map(game => String(game.game_id ?? game.id)));
  return Object.fromEntries(Object.entries(await store.getOr("settings", "starters") || {}).filter(([id]) => open.has(id)));
}
/** Another quarterback for one side of a game, "" for an unnamed backup, or null for the one assumed. No training. */
async function chooseStarter(id, side, passer) {
  const chosen = await chosenStarters(await currentWeek("nfl")), pair = [...(chosen[id] || [null, null])];
  pair[side] = passer;
  if (pair.some(each => each !== null)) chosen[id] = pair; else delete chosen[id];
  await store.put("settings", "starters", chosen);
}

/** This week's games, for the page before there is a model. */
const weekGames = (league, { week, games }) => games.filter(game => game.week === week && (league === "nfl" || college.predictedGame(game)))
  .map(game => ({ away: game.away_team, home: game.home_team, neutral: league === "nfl" ? game.location === "Neutral" : game.neutral, kickoff: league === "nfl" ? nfl.kickoff(game.gameday, game.gametime) : game.start && new Date(game.start).toISOString(), final: league !== "nfl" && game.completed }));

// What college groups are ranked from, and their rankings so far, for one model and week.
let grouped = null;
/** A conference's teams, or every top-division team, as the SEC's are in the report. Only worked out when it is asked for. */
async function groupRanking(league, group) {
  const now = await currentWeek(league), saved = await modelFor(league, now), { season, week } = now;
  if (league !== "college" || !saved) throw new Error("There is no trained model to rank these teams with.");
  const key = [saved.record.id, season, week].join(), before = renewals;
  // New results may replace `grouped` at any moment.
  let own = grouped;
  if (own?.key !== key) {
    const { games, sums } = await load(league, season, saved.record.settings);
    own = { key, games, p: college.prepare(games, sums, season, week, saved.record.settings), made: new Map(), errors: null };
    if (before === renewals) grouped = own;
  }
  const teams = college.topTeams(own.games, season), groups = college.groups(teams), members = groups.find(([name]) => name === group)?.[1];
  if (!members) throw new Error("The schedule on this phone doesn't list these teams.");
  if (!own.errors) {
    const lesson = college.lessons(own.p), known = await heldWeeks(league), { names } = await learn.plan(lesson, known);
    own.errors = college.groupErrors(lesson, names.map(name => known.get(name)), groups);
  }
  if (!own.made.has(group)) own.made.set(group, { ...await ranked(league, own.p, own.games, null, saved.made.trees, { name: group, members }), names: teams, errors: own.errors });
  return own.made.get(group);
}

/** The model's order of the teams beside the actual ones, all entering the same week. */
async function ranked(league, p, games, sums, trees, { name = "SEC", members = Object.keys(LEAGUES[league].TEAMS), about } = {}) {
  const model = LEAGUES[league], { season, week } = p, teams = members, all = name === college.ALL;
  const pairs = league === "nfl" ? nfl.pairings(games, sums, season, week, p.settings, about) : college.pairings(p, teams);
  const described = ranking.describe(pairs.stats, model.COUNTS), yardsticks = [], columns = {}, notes = [];
  const rows = ranking.orderTeams(pairs, engine.predict(trees, pairs.x, pairs.width).map((points, i) => points + (pairs.add?.[i] || 0))).map(row => ({ ...row, inputs: described[row.team] }));
  const add = (title, where, actual, note, shown) => yardsticks.push({
    name: title, where, note, places: Object.fromEntries(teams.map((team, i) => [team, actual[i]])),
    shown: Object.fromEntries(teams.map((team, i) => [team, shown ? shown(team, actual[i]) : actual[i] === null ? "" : String(actual[i])])),
    agreement: ranking.agreement(rows.map(row => row.rank), rows.map(row => actual[teams.indexOf(row.team)])),
  });
  const entering = model.weekName(season, week);
  if (league === "nfl") {
    const actual = ranking.standings(nfl.finished(games, season, week), teams);
    add("Standings", "standings", teams.map(team => actual[team].place),
      `Standings are by win percentage in regular-season games before ${entering}. A tie counts as half a win. Teams with the same percentage share a place; the league's own tie-breakers and playoff seeds aren't applied.`);
    columns.Record = Object.fromEntries(teams.map(team => [team, actual[team].record]));
  } else {
    const overall = ranking.standings(college.finished(games, season, week), teams);
    if (!all) {
      const own = ranking.standings(college.finished(games, season, week, teams), teams);
      add(`${name} standing`, `${name} standings`, teams.map(team => own[team].place),
        `The standing is by win percentage in ${name} games before ${entering}, without the championship game. Teams with the same percentage share a place; the conference's own tie-breakers aren't applied.`);
      columns[`${name} record`] = Object.fromEntries(teams.map(team => [team, own[team].record]));
    }
    columns["All games"] = Object.fromEntries(teams.map(team => [team, overall[team].record]));
    const polls = await pollsFor(games, season, week, teams);
    for (const [kind, title, where] of [["cfp", "Committee", "playoff committee's ranking"], ["ap", "AP poll", "AP poll"]]) {
      if (!polls[kind]) {
        notes.push(`There is no ${where} on file for ${entering}.${kind === "cfp" ? " The committee first ranks teams in November." : ""}`);
        continue;
      }
      const { date, ranks } = polls[kind], when = new Date(date).toLocaleDateString("en-US", { dateStyle: "long", timeZone: "UTC" });
      add(title, where, all ? teams.map(team => ranks[team] ?? null) : ranking.orderOf(ranks, teams), `The ${where} of ${when}, from ESPN. ${all ? "Teams it doesn't rank are unranked and aren't compared." : `The comparison uses the ranked teams' order within the ${name}, with the national rank beside it; unranked teams have no place.`}`,
        (team, place) => place === null ? "unranked" : all ? String(ranks[team]) : `${place} (no. ${ranks[team]})`);
    }
    if (all) add("Overall record", "overall records", teams.map(team => overall[team].place),
      `Places are by win percentage in all games before ${entering}, whoever the opponents were. Teams with the same percentage share a place.`, team => (overall[team].place === null ? "" : overall[team].record));
  }
  return { rows, stats: pairs.stats, yardsticks, columns, notes, counts: model.COUNTS };
}

// ---------------------------------------------------------------- training

let training = null;

// The tested weeks shipped with the app, read once.
const shipped = new Map();
async function heldWeeks(league) {
  if (!shipped.has(league)) shipped.set(league, Object.entries(await (await fetch(`../pack/held-${league}.json`)).json()).map(([name, answers]) => [name, Float64Array.from(answers)]));
  const known = new Map(shipped.get(league));
  for (const row of await store.all("held")) if (row.league === league) known.set(row.name, row.answers);
  return known;
}

async function lessonFor(league, trial = null, pin = pinned()) {
  const now = pin.now ||= await currentWeek(league), { settings: saved, lost } = await settingsOf(league), model = LEAGUES[league], settings = trial || saved;
  if (lost) throw new Error("The phone couldn't read the saved training settings. Try again, or save them again first.");
  const { games, sums, about } = await load(league, now.season, settings, pin.rowsOf), p = model.prepare(games, sums, now.season, now.week, settings, about);
  // A stand-in for a copy that can't be read now is good enough to look at, not to learn from.
  if (anyUnread([...playKeys(league, now.season, settings), ...gameKeys(league, now.season, settings)])) throw new Error("The phone couldn't read some saved results. Try again in a moment.");
  return { now, settings, p, lesson: model.lessons(p), known: await heldWeeks(league) };
}

/** How many past weeks a run would test, and about how many seconds it takes on this phone. */
async function estimate(league, wanted = null) {
  if (wanted) {
    const lessons = await trialLessons(league, clean(league, wanted));
    let weeks = 0, rows = 0;
    for (const { lesson, known } of lessons) for (const i of (await learn.plan(lesson, known)).fresh) { weeks++; rows += lesson.weeks[i].y.length; }
    return { weeks, seconds: weeks ? speed(lessons[0].lesson) * rows / lessons[0].lesson.final.y.length / crewSize : 0 };
  }
  const { lesson, known } = await lessonFor(league), { fresh } = await learn.plan(lesson, known), forest = speed(lesson);
  // A forest's time grows with the rows it learns from.
  const rows = fresh.reduce((sum, i) => sum + lesson.weeks[i].y.length, 0) / lesson.final.y.length;
  return { weeks: fresh.length, seconds: Math.max(forest, forest * (1 + rows) / crewSize) };
}

/** About how many seconds the full forest takes on this phone. */
function speed(lesson) {
  const sample = Math.ceil(lesson.rules.trees / 50);
  // The first tries are slow while the phone warms up, or is busy with something else: the quickest counts.
  const began = performance.now();
  let quickest = Infinity;
  for (let tries = 0; tries < 3 || (tries < 12 && performance.now() - began < 700); tries++) {
    const start = performance.now();
    engine.grow({ ...lesson.final, asked: new Float64Array(0), rules: { ...lesson.rules, trees: sample } });
    quickest = Math.min(quickest, performance.now() - start);
  }
  return quickest / sample * lesson.rules.trees / 1000;
}

async function train(league, progress) {
  if (training) throw new Error("A training run is already under way.");
  const crew = training = new Crew(crewSize), start = performance.now();
  try {
    const { now, settings, p, lesson, known } = await lessonFor(league), model = LEAGUES[league];
    const run = await learn.train(lesson, known, {
      workers: crewSize, progress, grow: job => crew.run("grow", job),
      keep: (name, answers) => store.put("held", name, { name, league, answers, at: Date.now() }),
    });
    const made = model.learned(p, lesson, run.forest, run.answers), before = await modelFor(league, now);
    if (training !== crew) throw new Error("Stopped.");
    const at = Date.now(), record = {
      id: `${league}-${at}`, version: VERSION, method: learn.METHOD[league], league, season: now.season, week: now.week, settings, trained_at: at, seconds: (performance.now() - start) / 1000,
      rows: lesson.rows.length, through: model.through(p), accuracy: made.accuracy[0], results: model.results(p),
      previous: before && { settings: before.record.settings, accuracy: before.record.accuracy },
    };
    await store.put("models", record.id, { record, made });
    // The new model is saved and in use now, whether or not old ones can be cleared away.
    await tidy(league).catch(problem => console.warn("tidy", problem));
    return { seconds: record.seconds };
  } finally {
    if (training === crew) training = null;
    crew.stop(new Error("Stopped."));
  }
}

function stop() {
  const crew = training;
  training = null;
  crew?.stop(new Error("Stopped."));
}

/** Old models and tested weeks make room for new ones. */
async function tidy(league) {
  const models = (await store.all("models")).filter(({ record }) => record.league === league).sort((a, b) => b.record.trained_at - a.record.trained_at);
  await store.remove("models", models.slice(KEEP_MODELS).map(({ record }) => record.id));
  const weeks = (await store.all("held")).filter(row => row.league === league).sort((a, b) => b.at - a.at);
  await store.remove("held", weeks.slice(KEEP_WEEKS).map(row => row.name));
}

// ---------------------------------------------------------------- trying out settings

/** The current settings' lesson and a trial's, without the seasons before the ones compared. */
async function trialLessons(league, wanted, pin = pinned()) {
  const { settings } = await settingsOf(league), lessons = [];
  for (const trial of learn.sameSettings(settings, wanted) ? [settings] : [settings, wanted]) lessons.push(await trialLesson(league, trial, pin));
  return lessons;
}
async function trialLesson(league, trial, pin) {
  const { season } = pin.now ||= await currentWeek(league), missing = [];
  // Earlier seasons that only this trial needs.
  for (const key of [...gameKeys(league, season, trial), ...playKeys(league, season, trial)]) if (!await pin.rowsOf(key)) missing.push(key);
  for (const key of missing) {
    await update(league, key, !key.endsWith(String(season)), {});
    if (!await pin.rowsOf(key) && !key.endsWith(`plays-${season}`)) throw new Error("An earlier season couldn't be downloaded. Check the connection and try again.");
  }
  const found = await lessonFor(league, trial, pin);
  found.lesson.weeks = found.lesson.weeks.filter(week => gameOf(league, found.p, week).season >= season - TRIED_SEASONS);
  return found;
}
/** Names the results of some seasons up to a week. A correction changes the name; new weeks don't. */
async function stampOf(league, years, through, rowsOf = newestRows) {
  const read = async keys => (await Promise.all(keys.map(rowsOf))).flatMap(file => file?.rows || []), wanted = new Set(years);
  const games = (await read(league === "nfl" ? ["nfl-games"] : years.map(year => `college-games-${year}`))).filter(game => wanted.has(game.season) && orderOf(game) <= through);
  // ESPN's numbers and the conferences came later and aren't results, so they don't count. The quarterbacks are in the history.
  const ids = new Set(games.map(game => game.game_id ?? game.id)), sums = (await read(years.map(year => `${league}-plays-${year}`))).filter(row => ids.has(row[0]));
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(JSON.stringify([games.map(({ espn, conf, home_qb_id, away_qb_id, ...game }) => game), sums, ...(league === "nfl" ? nfl.quarterbackHistory(games, (await aboutGames(Math.max(...years), rowsOf)).known, Math.max(...years)) : [])]))));
  return Array.from(hash.subarray(0, 16), byte => byte.toString(16).padStart(2, "0")).join("");
}
const orderOf = game => 100 * game.season + game.week;

/** Every setting tested on this season's and the last two's games. The more there are, the luckier the best one. */
async function triedOf(league, more = []) {
  const { season } = await currentWeek(league), kept = await store.get("settings", "tried-" + league).catch(() => { throw new Error("The phone couldn't read how many settings were tried. Try again in a moment, or clear the trials."); }), old = kept?.season === season ? kept.names : [];
  const names = [...new Set([...old, ...more.map(learn.describe[league])])];
  if (names.length > old.length) await store.put("settings", "tried-" + league, { season, names });
  return names;
}
const othersTried = async (league, settings) => (await triedOf(league)).filter(name => name !== learn.describe[league](settings)).length;

/** A game of a tested week, for its season and week. */
const gameOf = (league, p, week) => (league === "nfl" ? p.games[week.rows[0] >> 1] : week.rows[0].game);

/** Tests trial settings on past weeks beside the current ones. Changes neither the model nor the saved settings. */
async function backtest(league, wanted, progress) {
  if (training) throw new Error("A training run is already under way.");
  const crew = training = new Crew(crewSize), goOn = () => { if (training !== crew) throw new Error("Stopped."); };
  try {
    // Trials that can't be read now must not be replaced by the new ones alone.
    await trialsOf(league);
    await triedOf(league);
    const pin = pinned(), lessons = await trialLessons(league, clean(league, wanted), pin), made = [];
    goOn();
    const totals = await Promise.all(lessons.map(async ({ lesson, known }) => (await learn.plan(lesson, known)).fresh.length)), total = totals.reduce((sum, n) => sum + n, 0);
    for (const [i, { lesson, known, p, settings }] of lessons.entries()) {
      const before = totals.slice(0, i).reduce((sum, n) => sum + n, 0);
      const { answers } = await learn.train(lesson, known, {
        workers: crewSize, final: false, progress: done => progress(before + done, total), grow: job => crew.run("grow", job),
        keep: (name, found) => store.put("held", name, { name, league, answers: found, at: Date.now() }),
      });
      goOn();
      const games = LEAGUES[league].testedGames(p, lesson, answers), { season } = pin.now, through = Math.max(...games.map(orderOf));
      made.push({ id: `${Date.now()}-${i}`, settings, games, season, through, stamp: await stampOf(league, LEAGUES[league].seasonsNeeded(season, settings), through, pin.rowsOf) });
    }
    const others = (await trialsOf(league)).filter(old => !made.some(trial => learn.sameSettings(trial.settings, old.settings)));
    goOn();
    await triedOf(league, made.map(trial => trial.settings));
    goOn();
    await store.put("settings", "trials-" + league, [...others.slice(-(trying.KEEP - made.length)), ...made]);
    await tidy(league).catch(problem => console.warn("tidy", problem));
  } finally {
    if (training === crew) training = null;
    crew.stop(new Error("Stopped."));
  }
}

const trialsOf = async league => await store.get("settings", "trials-" + league).catch(() => { throw new Error("The phone couldn't read the earlier trials. Try again in a moment, or clear them."); }) || [];

/** Every kept trial beside the current settings. Those from before a past result was corrected can't be compared. */
async function trials(league) {
  const { settings } = await settingsOf(league);
  let kept, tried;
  try { [kept, tried] = [await trialsOf(league), await othersTried(league, settings)]; } catch { return { trials: [], kept: 0, old: 0, unreadable: true }; }
  const stamps = new Map(), valid = [];
  for (const trial of kept) {
    const years = LEAGUES[league].seasonsNeeded(trial.season, trial.settings), key = [trial.through, ...years].join();
    if (!stamps.has(key)) stamps.set(key, await stampOf(league, years, trial.through));
    if (stamps.get(key) === trial.stamp) valid.push(trial);
  }
  const found = trying.compare(valid, trial => learn.sameSettings(trial.settings, settings), tried);
  found?.trials.forEach(trial => { trial.text = learn.describe[league](trial.settings); });
  return { trials: [], ...found, kept: kept.length, old: kept.length - valid.length };
}

/** Forgets one trial, or all of them. */
async function forgetTrials(league, id = null) {
  // What was tried still counts, unless it can't be read: then clearing starts it afresh.
  if (id === null) await triedOf(league).catch(() => store.remove("settings", ["tried-" + league]));
  await store.put("settings", "trials-" + league, id === null ? [] : (await trialsOf(league)).filter(trial => trial.id !== id));
}

// ---------------------------------------------------------------- searching for the best settings

// The search grows small forests and the finalists full ones: small ones rank settings alike, in a fraction of the time.
const SEARCH_TREES = { nfl: 200, college: 100 }, FINALISTS = 3, BUDGET = [8, 30];
/** What a search would do. `wanted`: from and to as [season, week], the number of trials, and whether to fetch earlier college seasons. */
async function searchPlan(league, { from, to, budget, earlier }, pin = pinned()) {
  if (!(Number.isInteger(budget) && budget >= BUDGET[0] && budget <= BUDGET[1])) throw new Error(`The number of trials goes from ${BUDGET[0]} to ${BUDGET[1]}.`);
  const model = LEAGUES[league], { season } = pin.now ||= await currentWeek(league), { settings: saved } = await settingsOf(league);
  // A first season still to come means last season, as in training.
  const settings = league === "college" ? { ...saved, first_season: college.firstSeason(saved, season) } : saved;
  const [low, high] = [from, to].map(([year, week]) => 100 * year + week), inside = game => orderOf(game) >= low && orderOf(game) <= high;
  const current = await trialLesson(league, settings, pin), standard = await trialLesson(league, model.DEFAULTS, pin);
  const rows = current.lesson.weeks.filter(week => inside(gameOf(league, current.p, week)));
  // Every trial is judged on the games that both the current and the default settings can predict.
  const tested = ({ p, lesson }) => new Set(lesson.weeks.filter(week => inside(gameOf(league, p, week))).flatMap(week => week.rows.filter(row => league === "nfl" || row.shown).map(row => (league === "nfl" ? p.games[row >> 1].game_id : row.game.id))));
  const usual = tested(standard), games = [...tested(current)].filter(id => usual.has(id));
  if (games.length < trying.MIN_GAMES) throw new Error(`There are only ${games.length} tested games in that time frame. Choose a longer one, with at least ${trying.MIN_GAMES}.`);
  const oldest = earlier ? LIMITS.college.first_season[0] : Math.min(settings.first_season, model.DEFAULTS.first_season);
  const dims = optimal.space(league, settings, model.DEFAULTS, Math.floor(low / 100), oldest);
  const total = dims.reduce((all, { values }) => all * values.length, 1), trials = Math.min(budget, total), small = SEARCH_TREES[league] / current.lesson.rules.trees;
  // A forest's time grows with the rows it learns from.
  const size = weeks => weeks.reduce((sum, week) => sum + week.y.length, 0) / current.lesson.final.y.length, weeks = size(rows), others = size(current.lesson.weeks) - weeks;
  // In full forests. The current and default settings are needed on every week too, but are often known.
  const known = async ({ lesson, known }) => size((await learn.plan(lesson, known)).fresh.map(i => lesson.weeks[i]));
  const forests = trials * weeks * small + FINALISTS * weeks + others + await known(current) + (learn.sameSettings(settings, model.DEFAULTS) ? 0 : await known(standard));
  return { settings, dims, inside, games, trials, small, forests, current };
}
async function estimateSearch(league, wanted) {
  const { trials, forests, current } = await searchPlan(league, wanted);
  return { weeks: trials, seconds: speed(current.lesson) * forests / crewSize };
}

/** Looks for the training settings with the smallest error in a time frame. Changes neither the model nor the saved settings. */
async function optimize(league, wanted, progress) {
  if (training) throw new Error("A training run is already under way.");
  const crew = training = new Crew(crewSize), goOn = () => { if (training !== crew) throw new Error("Stopped."); };
  try {
    const pin = pinned(), { settings, dims, inside, games, trials, forests, small, current: lately } = await searchPlan(league, wanted, pin), { DEFAULTS: defaults, testedGames } = LEAGUES[league];
    const { season } = pin.now, years = new Set(), stamps = new Map(), through = Math.max(...lately.lesson.weeks.map(week => orderOf(gameOf(league, lately.p, week))));
    // The results every setting so far learned from or was judged on, also in the weeks outside the time frame.
    const stamp = async (...tried) => {
      tried.forEach(each => LEAGUES[league].seasonsNeeded(season, each).forEach(year => years.add(year)));
      const all = [...years].sort((a, b) => a - b), key = all.join();
      if (!stamps.has(key)) stamps.set(key, await stampOf(league, all, through, pin.rowsOf));
      return { years: all, stamp: stamps.get(key) };
    };
    // What the trials themselves depend on. New weeks after the time frame leave it as it is.
    const source = await stampOf(league, LEAGUES[league].seasonsNeeded(season, settings), 100 * wanted.to[0] + wanted.to[1], pin.rowsOf);
    const found = { at: Date.now(), asked: JSON.stringify([wanted.from, wanted.to, wanted.earlier, settings, source]), through, ...await stamp(settings, defaults), from: wanted.from, to: wanted.to, settings, trials: [], result: null }, text = learn.describe[league];
    const before = await store.getOr("settings", "best-" + league);
    await triedOf(league);
    goOn();
    // Known weeks take no time, so they don't count towards the speed.
    let spent = 0, grown = 0, began = performance.now();
    const say = () => {
      const best = found.trials.length ? found.trials.reduce((low, trial) => (trial.error < low.error ? trial : low)) : null;
      progress(Math.min(spent, forests), forests, {
        trial: found.trials.length, trials, best: best && { text: text(best.settings), error: best.error },
        left: grown > 1 ? (performance.now() - began) / 1000 / grown * Math.max(forests - spent, 0) : null,
      });
    };
    const test = async (wanted, within, trees) => {
      goOn();
      const { lesson, p, known } = await trialLesson(league, wanted, pin), share = trees ? small : 1;
      goOn();
      lesson.weeks = lesson.weeks.filter(week => within(gameOf(league, p, week)));
      if (trees) lesson.rules = { ...lesson.rules, trees };
      const each = share * lesson.weeks.reduce((sum, week) => sum + week.y.length, 0) / lesson.weeks.length / lesson.final.y.length;
      let before = 0;
      const { answers } = await learn.train(lesson, known, {
        workers: crewSize, final: false, grow: job => crew.run("grow", job), keep: (name, made) => store.put("held", name, { name, league, answers: made, at: Date.now() }),
        progress: done => { spent += (done - before) * each; grown += (done - before) * each; before = done; say(); },
      });
      goOn();
      if (trees) spent += (lesson.weeks.length - before) * each;
      const tested = testedGames(p, lesson, answers);
      return { off: optimal.pointsOff(tested), won: optimal.winners(tested) };
    };
    const save = async () => {
      // The same search begun again repeats its first trials: what it found before stays until there is more.
      if (!found.result && before?.asked === found.asked && (before.result || before.trials.length >= found.trials.length)) return;
      goOn();
      await store.put("settings", "best-" + league, found);
    };
    say();
    // Winners picked, trial by trial, on the games that the first trial has an answer for. The search isn't told.
    let counted = null;
    const shares = [];
    const searched = await optimal.search(dims, [settings, defaults].map(each => optimal.pointOf(dims, each)), trials, async point => {
      const { off, won } = await test(optimal.settingsAt(dims, point), inside, SEARCH_TREES[league]);
      if (games.some(id => !off.has(id))) throw new Error("Some settings can't predict every game in that time frame. Choose a later start.");
      counted ||= games.filter(id => won.has(id));
      shares.push(optimal.winnersOn(won, counted));
      return optimal.errorOn(off, games);
    }, async done => {
      goOn();
      found.trials = done.map(({ point, error }, i) => ({ settings: optimal.settingsAt(dims, point), error, winners: shares[i] }));
      found.counted = counted.length;
      // It counts before its result can be seen, so a stopped search counts too.
      await triedOf(league, [found.trials.at(-1).settings]);
      Object.assign(found, await stamp(found.trials.at(-1).settings));
      await save();
      say();
    });
    // The finalists again with full forests, beside the current and default settings.
    const same = learn.sameSettings, rivals = searched.map(({ point, error }) => ({ settings: optimal.settingsAt(dims, point), error }))
      .filter(trial => !same(trial.settings, settings) && !same(trial.settings, defaults)).sort((a, b) => a.error - b.error).slice(0, FINALISTS);
    const current = await test(settings, () => true), standard = same(settings, defaults) ? current : await test(defaults, () => true);
    let best = { settings, error: optimal.errorOn(current.off, games), full: current };
    const consider = (wanted, full) => { const error = optimal.errorOn(full.off, games); if (error < best.error) best = { settings: wanted, error, full }; };
    consider(defaults, standard);
    for (const rival of rivals) consider(rival.settings, await test(rival.settings, inside));
    const full = best.full === current || best.full === standard ? best.full : await test(best.settings, () => true);
    goOn();
    found.tried = await othersTried(league, settings);
    found.result = { settings: best.settings, defaults, ...optimal.settle(full.off, current.off, standard.off, inside, found.tried, [full, current, standard].map(each => each.won)) };
    await save();
    await tidy(league).catch(problem => console.warn("tidy", problem));
  } finally {
    if (training === crew) training = null;
    crew.stop(new Error("Stopped."));
  }
}

/** The last search, finished or not, or null. */
async function best(league) {
  const found = await store.getOr("settings", "best-" + league), text = learn.describe[league];
  if (!found?.trials.length) return null;
  const name = ([season, week]) => `${season} ${LEAGUES[league].weekName(season, week)}`, { settings } = await settingsOf(league), now = await currentWeek(league);
  const current = league === "college" ? { ...settings, first_season: college.firstSeason(settings, now.season) } : settings;
  const top = found.trials.reduce((low, trial) => (trial.error < low.error ? trial : low)), chosen = found.result?.settings || top.settings;
  return {
    ...found, trials: found.trials.map(trial => ({ ...trial, text: text(trial.settings) })), span: `${name(found.from)} to ${name(found.to)}`, chosen, text: text(chosen), corrected: await stampOf(league, found.years, found.through) !== found.stamp, current_text: text(found.settings), changed: !learn.sameSettings(found.settings, current),
    default_text: found.result && text(found.result.defaults), top: top.error,
  };
}

function clean(league, wanted) {
  const clean = {};
  for (const [name, [low, high, whole]] of Object.entries(LIMITS[league])) {
    const value = Number(wanted[name]);
    if (!(value >= low && value <= high) || (whole && !Number.isInteger(value))) throw new Error("That setting is out of range.");
    clean[name] = value;
  }
  return clean;
}
const saveSettings = (league, wanted) => store.put("settings", league, clean(league, wanted));

// ---------------------------------------------------------------- questions from the page

const ready = (async () => {
  await store.open();
  await engine.start(await (await fetch("../stockpig.wasm")).arrayBuffer());
  packed = await (await fetch("../pack/index.json")).json();
})();
const ANSWERS = { report, chooseStarter, groupRanking, refresh, liveScores, estimate, train, stop, saveSettings, backtest, trials, forgetTrials, estimateSearch, optimize, best };

onmessage = async ({ data: { id, name, args, broken, why } }) => {
  if (broken) return hired.get(broken)?.(why);
  try {
    await ready;
    const tell = (...progress) => postMessage({ id, progress });
    postMessage({ id, result: await ANSWERS[name](...args, tell) });
  } catch (error) {
    if (error.message !== "Stopped.") console.warn(name, error);
    postMessage({ id, error: error.message || String(error) });
  }
};

// For the tests.
export { anyUnread, liveScores, rowsOf, settingsOf, update };
