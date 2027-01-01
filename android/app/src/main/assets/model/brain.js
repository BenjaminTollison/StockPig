/* Everything behind the page: the data, the saved models, training and the numbers a report shows.
   Runs in its own worker; app.js asks it questions and draws the answers. */

import * as engine from "./engine.js";
import * as nfl from "./nfl.js";
import { layoutOf } from "./files.js";
import * as college from "./college.js";
import * as learn from "./learn.js";
import * as ranking from "./ranking.js";
import * as store from "./store.js";

const LEAGUES = { nfl, college };
// Raise this when saved models or files from before can't be used any more.
const VERSION = 1;
const DAY = 86400000, KEEP_MODELS = 4, KEEP_WEEKS = 400, SETTLED = 9 * DAY;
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
/** Whether any of these had only a stand-in when it was last asked for. */
const anyUnread = keys => keys.some(key => !files.has(key));

/** A published file's rows: the newest kept copy, else the one shipped with the app, else null. */
async function rowsOf(key) {
  if (!files.has(key)) {
    let kept = await store.getOr("files", key, "unreadable");
    const unreadable = kept === "unreadable";
    if (kept?.version !== layoutOf(key)) kept = null;
    if (!kept && packed.files.includes(key)) kept = await (await fetch(`../pack/${key}.json`)).json();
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

async function load(league, season, settings) {
  const gather = async keys => (await Promise.all(keys.map(rowsOf))).flatMap(file => file?.rows || []);
  const keys = playKeys(league, season, settings), missing = [];
  for (const key of [...keys, ...gameKeys(league, season, settings)]) {
    // The season under way may have no plays yet.
    if (!await rowsOf(key) && !key.endsWith(`plays-${season}`)) missing.push(key);
  }
  if (missing.length) throw new Error("Some earlier seasons for these settings haven't been downloaded yet. They load by themselves when the phone is online.");
  return { games: await gather(gameKeys(league, season, settings)), sums: await gather(keys) };
}

/** The saved training settings. When they can't be read, the defaults stand in and `lost` says so. */
async function settingsOf(league) {
  const kept = await store.getOr("settings", league, "unreadable"), lost = kept === "unreadable";
  return { settings: { ...LEAGUES[league].DEFAULTS, ...(lost ? {} : kept) }, lost };
}

let reader = null;
let refreshing = Promise.resolve();
/** Looks for newer files. The app itself limits how often each one is really asked about. */
function refresh(league) {
  const turn = refreshing.then(() => refreshNow(league));
  refreshing = turn.catch(() => {});
  return turn;
}

async function refreshNow(league) {
  const { settings } = await settingsOf(league);
  const said = { changed: false, problem: null, checked: 0 };
  // College games come first: they say which season is on.
  const first = league === "nfl" ? "nfl-games" : `college-games-${seasonNow()}`;
  await update(league, first, false, said);
  const season = await currentSeason(league), record = (await modelFor(league, await currentWeek(league)))?.record, wanted = new Set();
  for (const used of [settings, record?.settings]) {
    if (used) [...gameKeys(league, season, used), ...playKeys(league, season, used)].forEach(key => wanted.add(key));
  }
  for (const key of wanted) if (key !== first) await update(league, key, !key.endsWith(String(season)), said);
  if (league === "college") await updatePolls(season, (await currentWeek(league)).week, said);
  return said;
}

async function update(league, key, old, said) {
  const kept = await rowsOf(key), looked = await store.getOr("settings", "looked-" + key);
  const standIn = anyUnread([key]);
  // A finished season is corrected now and then: once a day is enough, unless its copy needs replacing.
  if (old && kept && !standIn && looked && Date.now() - looked < DAY) return;
  try {
    const found = await (await fetch(`/remote/${key}/check`)).json();
    if (found.problem) said.problem = found.problem;
    said.checked = Math.max(said.checked, found.checked || 0);
    if (found.state !== "ok") return;
    if (old) await store.put("settings", "looked-" + key, Date.now());
    if (found.etag === kept?.etag) {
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
    if (!rows.length) throw new Error("The published file is empty.");
    const file = { version: layoutOf(key), etag: found.etag, rows };
    await store.put("files", key, file);
    files.set(key, file);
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
    files.set(key, file);
    said.changed = true;
    if (found.same_as) await updatePolls(season, found.same_as, said);
  } catch (error) {
    // The page works without the polls.
    console.warn(key, error);
  }
}

async function pollsFor(games, season, week) {
  let kept = (await rowsOf(`polls-${season}-${week}`))?.rows;
  if (kept?.same_as) kept = (await rowsOf(`polls-${season}-${kept.same_as}`))?.rows;
  return ranking.before(kept?.polls || {}, college.firstKickoff(games, season, week));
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
  const { games, sums } = await load(league, season, used), p = model.prepare(games, sums, season, week, used);
  const weeks = [...new Set(now.games.map(game => game.week))].sort((a, b) => a - b);
  const out = {
    league, season, week, settings, settings_lost: lost, used, defaults: model.DEFAULTS, week_names: Object.fromEntries(weeks.map(w => [w, model.weekName(season, w)])),
    last_plan_week: league === "nfl" ? Math.max(...now.games.filter(game => game.game_type === "REG").map(game => game.week)) : model.PICKEM.last_week,
    rules: model.PICKEM, stats_through: model.through(p), rankings: null,
    teams: Object.entries(model.TEAMS).map(([id, name]) => ({ id, name: [name].flat()[0], short: league === "nfl" ? id : name[1] })),
    others: league === "nfl" ? {} : model.others(p), labels: model.LABELS, model: null, postseason: league === "nfl" ? null : model.postseason(p),
    past: model.pastGames(p, saved?.made.tested || {}), old_method: !!saved && (saved.record.method || 1) !== learn.METHOD[league],
    used_text: learn.describe[league](used), ...(league === "nfl" ? model.nextRound(games, season, week) : {}),
  };
  // [season, week, name] of every week that can be looked back on.
  out.past_weeks = [...new Map(out.past.map(game => [game.season + "|" + game.week, [game.season, game.week, model.weekName(game.season, game.week)]])).values()];
  const names = Object.keys(model.LABELS).filter(name => !["home", "is_home", "rating", "opponent_rating"].includes(name));
  out.input_names = names.map(name => model.LABELS[name]);
  const ahead = weeks.filter(w => w >= week).map(w => [w, weekGames(league, { ...now, week: w })]);
  [out.schedule_week, out.schedule] = ahead.find(([, games]) => games.length) || [week, []];
  if (out.postseason) out.schedule = ahead.flatMap(([, games]) => games).filter(game => !game.final).sort((a, b) => ((a.kickoff || "~") < (b.kickoff || "~") ? -1 : 1));
  if (saved) {
    const { trees, tested, ...made } = saved.made, { results, ...record } = saved.record;
    Object.assign(out, made, {
      model: { ...made.facts, ...model.RULES, ...used }, record: { ...record, line: `${record.rows.toLocaleString("en-US")} rows, ${learn.describe[league](used)}, through ${record.through}` },
      rankings: await ranked(league, p, games, sums, trees), games: model.comingGames(p, trees), changes: learn.outOfDate(league, saved.record, lost ? used : settings, model.results(p)),
    });
    out.inputs = Object.fromEntries(Object.entries(out.rankings.stats).map(([team, row]) => [team, names.map(name => row[name])]));
  }
  return out;
}

/** This week's games, for the page before there is a model. */
const weekGames = (league, { week, games }) => games.filter(game => game.week === week && (league === "nfl" || college.predictedGame(game)))
  .map(game => ({ away: game.away_team, home: game.home_team, neutral: league === "nfl" ? game.location === "Neutral" : game.neutral, kickoff: league === "nfl" ? nfl.kickoff(game.gameday, game.gametime) : game.start && new Date(game.start).toISOString(), final: league !== "nfl" && game.completed }));

/** The model's order of the teams beside the actual ones, all entering the same week. */
async function ranked(league, p, games, sums, trees) {
  const model = LEAGUES[league], { season, week } = p, teams = Object.keys(model.TEAMS);
  const pairs = league === "nfl" ? nfl.pairings(games, sums, season, week, p.settings) : college.pairings(p);
  const described = ranking.describe(pairs.stats, model.COUNTS), yardsticks = [], columns = {}, notes = [];
  const rows = ranking.orderTeams(pairs, engine.predict(trees, pairs.x, pairs.width)).map(row => ({ ...row, inputs: described[row.team] }));
  const add = (name, where, actual, note, shown) => yardsticks.push({
    name, where, note, places: Object.fromEntries(teams.map((team, i) => [team, actual[i]])),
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
    const own = ranking.standings(college.finished(games, season, week, true), teams), overall = ranking.standings(college.finished(games, season, week, false), teams);
    add("SEC standing", "SEC standings", teams.map(team => own[team].place),
      `The standing is by win percentage in SEC games before ${entering}, without the championship game. Teams with the same percentage share a place; the conference's own tie-breakers aren't applied.`);
    columns["SEC record"] = Object.fromEntries(teams.map(team => [team, own[team].record]));
    columns["All games"] = Object.fromEntries(teams.map(team => [team, overall[team].record]));
    const polls = await pollsFor(games, season, week);
    for (const [kind, name, where] of [["cfp", "Committee", "playoff committee's ranking"], ["ap", "AP poll", "AP poll"]]) {
      if (!polls[kind]) {
        notes.push(`There is no ${where} on file for ${entering}.${kind === "cfp" ? " The committee first ranks teams in November." : ""}`);
        continue;
      }
      const { date, ranks } = polls[kind], when = new Date(date).toLocaleDateString("en-US", { dateStyle: "long", timeZone: "UTC" });
      add(name, where, ranking.orderOf(ranks, teams), `The ${where} of ${when}, from ESPN. The comparison uses the ranked teams' order within the SEC, with the national rank beside it; unranked teams have no place.`,
        (team, place) => place === null ? "unranked" : `${place} (no. ${ranks[team]})`);
    }
  }
  return { rows, stats: pairs.stats, yardsticks, columns, notes, counts: model.COUNTS };
}

// ---------------------------------------------------------------- training

let training = null;

async function heldWeeks(league) {
  const known = new Map(Object.entries((await (await fetch(`../pack/held-${league}.json`)).json())).map(([name, answers]) => [name, Float64Array.from(answers)]));
  for (const row of await store.all("held")) if (row.league === league) known.set(row.name, row.answers);
  return known;
}

async function lessonFor(league) {
  const now = await currentWeek(league), { settings, lost } = await settingsOf(league), model = LEAGUES[league];
  if (lost) throw new Error("The phone couldn't read the saved training settings. Try again, or save them again first.");
  const { games, sums } = await load(league, now.season, settings), p = model.prepare(games, sums, now.season, now.week, settings);
  // A stand-in for a copy that can't be read now is good enough to look at, not to learn from.
  if (anyUnread([...playKeys(league, now.season, settings), ...gameKeys(league, now.season, settings)])) throw new Error("The phone couldn't read some saved results. Try again in a moment.");
  return { now, settings, p, lesson: model.lessons(p), known: await heldWeeks(league) };
}

/** How many past weeks a run would test, and about how many seconds it takes on this phone. */
async function estimate(league) {
  const { lesson, known } = await lessonFor(league), { fresh } = await learn.plan(lesson, known), sample = Math.ceil(lesson.rules.trees / 50);
  // The first tries are slow while the phone warms up, or is busy with something else: the quickest counts.
  const began = performance.now();
  let quickest = Infinity;
  for (let tries = 0; tries < 3 || (tries < 12 && performance.now() - began < 700); tries++) {
    const start = performance.now();
    engine.grow({ ...lesson.final, asked: new Float64Array(0), rules: { ...lesson.rules, trees: sample } });
    quickest = Math.min(quickest, performance.now() - start);
  }
  const forest = quickest / sample * lesson.rules.trees / 1000;
  // A forest's time grows with the rows it learns from.
  const rows = fresh.reduce((sum, i) => sum + lesson.weeks[i].y.length, 0) / lesson.final.y.length;
  return { weeks: fresh.length, seconds: Math.max(forest, forest * (1 + rows) / crewSize) };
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

async function saveSettings(league, wanted) {
  const clean = {};
  for (const [name, [low, high, whole]] of Object.entries(LIMITS[league])) {
    const value = Number(wanted[name]);
    if (!(value >= low && value <= high) || (whole && !Number.isInteger(value))) throw new Error("That setting is out of range.");
    clean[name] = value;
  }
  await store.put("settings", league, clean);
}

// ---------------------------------------------------------------- questions from the page

const ready = (async () => {
  await store.open();
  await engine.start(await (await fetch("../stockpig.wasm")).arrayBuffer());
  packed = await (await fetch("../pack/index.json")).json();
})();
const ANSWERS = { report, refresh, estimate, train, stop, saveSettings };

onmessage = async ({ data: { id, name, args, broken, why } }) => {
  if (broken) return hired.get(broken)?.(why);
  try {
    await ready;
    const tell = (done, total) => postMessage({ id, progress: [done, total] });
    postMessage({ id, result: await ANSWERS[name](...args, tell) });
  } catch (error) {
    if (error.message !== "Stopped.") console.warn(name, error);
    postMessage({ id, error: error.message || String(error) });
  }
};

// For the tests.
export { anyUnread, rowsOf, settingsOf, update };
