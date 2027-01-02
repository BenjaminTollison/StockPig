"use strict";
/* The phone app's pages: for each league the week's predicted scores, the team rankings and a survival
   report. The numbers come from model/brain.js, which trains only when Train is pressed. Blood works out the plans, win
   chances and score ranges here. Models and settings stay on the phone. */

const LEAGUES = { nfl: "NFL", college: "College" };
const SOURCES = {
  nfl: ["nflverse", "https://github.com/nflverse/nflverse-data"],
  college: ["SportsDataverse", "https://github.com/sportsdataverse/sportsdataverse-data"],
};
const CHECK_MS = 5 * 60_000, LONG_RUN = 15;
// A live score older than this is no longer shown as live.
const LIVE_MS = 15 * 60_000;
const phone = window.Phone;
const paper = document.getElementById("paper");
const reports = { nfl: null, college: null };
// What is going on in each league: loading, the last data check, a training run, a message.
const state = { nfl: { loading: true }, college: { loading: true } };
let engine = null, league = "nfl", view = "scores", openTeam = null;
// Settings lie over the page the person was on, which keeps its place.
let inSettings = false, leftAt = 0;

// ---------------------------------------------------------------- small helpers

/** An element from a tag ("table.wide"), attributes and children. Text is never read as HTML. */
function h(tag, attributes, ...children) {
  const [name, ...classes] = tag.split(".");
  const svg = ["svg", "g", "path", "rect", "line", "circle", "text", "title"].includes(name);
  const e = svg ? document.createElementNS("http://www.w3.org/2000/svg", name) : document.createElement(name);
  if (classes.length) e.setAttribute("class", classes.join(" "));
  for (const [key, value] of Object.entries(attributes || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) e.addEventListener(key.slice(2), value);
    else e.setAttribute(key, value === true ? "" : value);
  }
  e.append(...children.flat(3).filter(c => c !== null && c !== undefined && c !== false));
  return e;
}
const percent = (p, digits = 0) => {
  const shown = (100 * p).toFixed(digits);
  // Never "0%" or "100%": the sample can't show that something is certain.
  if (+shown === 0) return `under ${digits ? "0.1" : "1"}%`;
  if (+shown === 100) return `over ${digits ? "99.9" : "99"}%`;
  return shown + "%";
};
const fixed = (x, digits) => x === null || x === undefined ? "n/a" : x.toFixed(digits).replace("-", "\u2212");
const math = (tex, display = false) => {
  const e = h(display ? "div" : "span");
  katex.render(tex, e, { displayMode: display, throwOnError: false });
  return e;
};
/** Text with $maths$ in it. */
const prose = (tag, ...parts) => h(tag, null, parts.map(part =>
  typeof part === "string" ? part.split("$").map((s, i) => i % 2 ? math(s) : s) : part));
const listed = names => names.length < 2 ? names.join("") : names.slice(0, -1).join(", ") + " and " + names.at(-1);
const plural = (n, word) => `${n.toLocaleString("en-US")} ${word}${n === 1 ? "" : "s"}`;
const day = (when, options) => new Intl.DateTimeFormat("en-US", options).format(when);

function table(caption, heads, rows, options = {}) {
  const cell = (tag, value, i) => h(tag + (options.words?.includes(i) || (i === 0 && !options.numbers) ? "" : ".num"), null, value);
  return h("figure" + (options.tight ? ".tight" : ""), null,
    caption && h("figcaption", null, h("b", null, `Table ${++table.count}. `), caption),
    h("div.scroll", null, h("table", null,
      h("thead", null, h("tr", null, heads.map((x, i) => cell("th", x, i)))),
      h("tbody", null, rows.map(row => row instanceof Element ? row : h("tr", null, row.map((x, i) => cell("td", x, i))))))));
}
/** One part of a page. If it can't be drawn, the rest is still shown, and it says what went wrong. */
function part(name, make) {
  try { return make(); } catch (error) { return failed(name, error); }
}
function failed(name, error) {
  console.error(error);
  return h("div.note", null, h("p", null, `${name} couldn't be shown: ${String(error.message || error).replace(/\.$/, "")}. Everything else still works.`),
    h("p", null, "Other training settings may help. ", h("button.link", { onclick: () => openSettings(league) }, "Open Settings")));
}
function section(title, ...content) {
  return h("section", null, h("h2", null, h("span.n", null, String(++section.count)), title), content);
}

// ---------------------------------------------------------------- Blood

async function startEngine() {
  const bytes = await (await fetch("stockpig.wasm")).arrayBuffer();
  engine = (await WebAssembly.instantiate(bytes, {})).instance.exports;
  engine.__wasm_call_ctors?.();
}

function blood(name, request) {
  const input = new TextEncoder().encode(JSON.stringify(request));
  const at = engine.blood_alloc(input.length, 16) >>> 0;
  if (!at) throw new Error("The phone is out of memory.");
  new Uint8Array(engine.memory.buffer, at, input.length).set(input);
  let reply = null;
  for (let room = 1 << 18; reply === null;) {
    const out = engine.blood_alloc(room, 16) >>> 0;
    if (!out) throw new Error("The phone is out of memory.");
    const n = Number(engine[name](at, input.length, out, room));
    // The call may have grown the memory, which detaches older views of it.
    if (n <= room) reply = new TextDecoder().decode(new Uint8Array(engine.memory.buffer, out, n));
    engine.blood_free(out, room);
    room = Math.max(n, room);
  }
  engine.blood_free(at, input.length);
  const answer = JSON.parse(reply);
  if (!answer.ok) throw new Error(answer.data.error);
  return answer.data;
}

/** The errors behind a game's chances: for a past game, only those known before it. */
function residuals(d, game) {
  return { paired: game?.seen ? d.errors.slice(0, game.seen) : d.errors, all: game?.seen ? [] : d.all_errors || [] };
}
/** In a bowl or Super Bowl neither side is at home, so each error pair counts both ways round. */
const bothWays = game => !!game.neutral && !game.regular;
// Worked out once per report, and kept apart from it.
const remembered = new WeakMap();
function memory(d) {
  if (!remembered.has(d)) remembered.set(d, { names: new Map(d.teams.map(t => [t.id, t.short])), outcomes: new Map(), chances: new Map() });
  return remembered.get(d);
}
const nameOf = (d, id) => memory(d).names.get(id) || (d.others || {})[id] || id;
const fullName = (d, id) => d.teams.find(t => t.id === id)?.name || nameOf(d, id);

function outcome(d, game) {
  const known = memory(d).outcomes;
  if (!known.has(game.game_id)) {
    known.set(game.game_id, blood("stockpig_game", {
      expected_home: game.expected[0], expected_away: game.expected[1], both_ways: bothWays(game), residuals: residuals(d, game),
    }));
  }
  return known.get(game.game_id);
}

/** The home and away win chances alone, or null if they can't be worked out. A season's games are done in one go. */
function chancesOf(d, game) {
  const known = memory(d).chances;
  if (!known.has(game.game_id)) {
    const work = games => blood("stockpig_outcomes", {
      residuals: residuals(d), games: games.map(each => [each.expected[0], each.expected[1], each.seen || 0, bothWays(each)]),
    }).forEach((chances, i) => known.set(games[i].game_id, chances));
    const games = (game.season ? d.past.filter(each => each.season === game.season) : d.games).filter(each => each.expected);
    try { work(games); } catch {
      // One bad game doesn't take the others with it.
      for (const each of games) try { work([each]); } catch (error) { console.error(error); known.set(each.game_id, null); }
    }
  }
  return known.get(game.game_id);
}
/** Whether a game has a prediction and win chances. */
const predicted = (d, game) => !!game.expected && !!chancesOf(d, game);

function makePlan(d, choice) {
  const request = {
    start_week: choice.from, goal_week: choice.goal, last_week: choice.rules.last_week,
    double_weeks: choice.rules.double_weeks, once_only: choice.rules.once_only,
    teams: d.teams.map(t => t.id), used: choice.rules.once_only ? choice.used : [],
    games: d.games.filter(g => g.regular && !started(g) && g.week >= choice.from && g.week <= choice.rules.last_week)
      .map(g => ({
        week: g.week, game_id: g.game_id, home_id: g.home, away_id: g.away, home: nameOf(d, g.home), away: nameOf(d, g.away),
        neutral: g.neutral, expected_home: g.expected[0], expected_away: g.expected[1],
      })),
    residuals: residuals(d),
  };
  const clock = performance.now();
  const plan = blood("stockpig_plan", request);
  plan.ms = performance.now() - clock;
  return plan;
}

/** What ESPN says about a game our own source has no result for, or null. Only to look at. */
function liveOf(game) {
  const { live } = state[league], entry = !game.final && live?.games[game.game_id];
  // Before kickoff there is only news if something is the matter.
  if (entry && !started(game) && entry.text === "not started yet") return null;
  return entry && String(entry.teams) === `${game.home},${game.away}` && (entry.stop || (!live.failed && Date.now() - entry.at < LIVE_MS)) ? entry : null;
}
const scored = game => !!liveOf(game)?.score;
/** Live scores are only asked for the league on screen. */
const watched = name => name === league && !inSettings && document.visibilityState !== "hidden";
const clockText = at => day(at, { hour: "numeric", minute: "2-digit" });

const started = g => g.final !== null || (g.kickoff !== null && Date.parse(g.kickoff) <= Date.now());

// ---------------------------------------------------------------- the model's worker

let brain = null, asked = 0;
const waiting = new Map();

function ask(name, args = [], progress = null) {
  return new Promise((resolve, reject) => {
    waiting.set(++asked, { resolve, reject, progress });
    brain.postMessage({ id: asked, name, args });
  });
}

function startBrain() {
  brain = new Worker("model/brain.js", { type: "module" });
  const helpers = new Map();
  brain.onmessage = ({ data }) => {
    if (data.hire) {
      const helper = new Worker("model/worker.js", { type: "module" });
      helpers.set(data.hire, helper);
      helper.onerror = event => brain.postMessage({ broken: data.hire, why: event.message });
      return helper.postMessage({ port: data.port }, [data.port]);
    }
    if (data.fire) {
      helpers.get(data.fire)?.terminate();
      return helpers.delete(data.fire);
    }
    const call = waiting.get(data.id);
    if (data.progress) return call.progress?.(...data.progress);
    waiting.delete(data.id);
    if (data.error) call.reject(new Error(data.error)); else call.resolve(data.result);
  };
  brain.onerror = event => {
    const problem = new Error(event.message || "The model couldn't start.");
    waiting.forEach(call => call.reject(problem));
    waiting.clear();
  };
}

/** Works out a league's report again from what is on the phone. */
async function load(name) {
  try {
    const made = await ask("report", [name]), old = reports[name];
    // The other groups' rankings are worked out again when shown. Until then the last ones of the same model and week stay.
    const same = old?.record && old.week === made.week && old.record.id === made.record?.id;
    reports[name] = Object.assign(made, { ranked: {}, ranked_before: same ? { ...old.ranked_before, ...old.ranked } : {} });
    state[name].problem = null;
  } catch (error) { state[name].problem = error.message; }
  state[name].loading = false;
  if (name === league || inSettings) draw();
}

/** Looks for new results. The app asks about each file at most every five minutes, or once a minute when `pressed`, however often this runs. */
async function refresh(name, pressed = false) {
  let said = null;
  try {
    said = await ask("refresh", pressed ? [name, true] : [name]);
    Object.assign(state[name], { checked: said.checked || state[name].checked, trouble: said.problem });
    // What the button brought is old news once the app has asked again by itself.
    if (!pressed && said.asked) state[name].news = null;
    if (said.changed || !reports[name]) await load(name);
  } catch (error) { state[name].trouble = error.message; }
  showChecked(name);
  return said;
}
/** Scores of games under way, only to look at. Nothing is asked when no game is due. */
async function refreshLive(name, pressed = false) {
  const now = state[name], before = JSON.stringify(now.live);
  try { now.live = await ask("liveScores", pressed ? [name, true] : [name]); } catch (error) { console.warn("live", error); now.live = null; }
  if (JSON.stringify(now.live) !== before && name === league && view === "scores" && !inSettings && reports[name]) draw();
  return now.live;
}
/** The Refresh button in Settings. It never trains. */
async function pressRefresh(name) {
  const now = state[name];
  if (now.asking || !brain) return;
  Object.assign(now, { asking: true, news: null });
  showChecked(name);
  try {
    const said = await refresh(name, true), live = document.visibilityState === "hidden" ? null : await refreshLive(name, true);
    now.news = newsText(now, said, live);
  } finally { now.asking = false; }
  showChecked(name);
}
/** What pressing Refresh brought. */
function newsText(now, said, live) {
  const time = at => day(at, { hour: "numeric", minute: "2-digit" }), tried = `Tried at ${time(Date.now())}: `;
  const on = Object.values(live?.games || {}).filter(entry => entry.live).length, scores = live?.failed ? " Live scores aren't available right now." : on ? ` ${plural(on, "game")} under way.` : "";
  if (said?.until > Date.now() && !said.asked) return `${tried}the server asked for a pause until ${time(said.until)}, so this is the last good copy.${scores}`;
  if (now.trouble && (!said || said.asked)) return `${tried}${now.trouble}, so this is the last good copy.${scores}`;
  if (!said.asked) return `That was less than a minute ago. Try again in a minute.${scores}`;
  return (said.results ? `${plural(said.results, "new result")}.` : said.changed ? "No new results, but other game data was updated." : "Nothing new.") + scores;
}
async function refreshAll() {
  clearTimeout(refreshAll.timer);
  refreshAll.timer = setTimeout(refreshAll, CHECK_MS + 2000);
  if (document.visibilityState === "hidden") return;
  for (const name of [league, ...Object.keys(LEAGUES).filter(other => other !== league)]) {
    await refresh(name);
    if (watched(name)) await refreshLive(name);
  }
}

/** Where a page says when its results were last checked. */
const freshness = name => h("p.small", { id: "checked-" + name }, pageParts(name));
const pageParts = name => [checkedText(name), state[name].trouble && [" ", h("button.link", { onclick: () => openSettings(name) }, "Try again in Settings")]].flat().filter(Boolean);
/** The same in Settings, with the button and what it brought. */
const refreshBox = name => h("div.fresh", { id: "fresh-" + name }, freshParts(name));
function freshParts(name) {
  const { asking } = state[name];
  return [h("p.small", { role: "status" }, asking ? "Checking for new results\u2026" : checkedText(name, true), " Source: ", h("a", { href: SOURCES[name][1] }, SOURCES[name][0]), "."),
    h("button.button", { disabled: !!asking, onclick: () => pressRefresh(name) }, asking ? "Checking\u2026" : "Refresh")];
}
function showChecked(name) {
  const line = document.getElementById("checked-" + name), fresh = document.getElementById("fresh-" + name);
  if (line) line.replaceChildren(...pageParts(name));
  if (fresh) fresh.replaceChildren(...freshParts(name));
}

/** `all`: also what the button brought. */
function checkedText(name, all = false) {
  const { checked } = state[name], news = all && state[name].news, trouble = news ? null : state[name].trouble;
  const at = checked ? `Results checked ${day(checked, { weekday: "short", hour: "numeric", minute: "2-digit" })}` : trouble ? "" : "Checking for new results\u2026";
  if (news) return checked ? `${at}. ${news}` : news;
  return !trouble ? at + (checked ? "." : "") : `${at}${at && ". "}The last check didn't work (${trouble}), so this is the last good copy.`;
}

/** Kickoffs may have passed while the app was in the background. */
window.resumed = () => { if (reports[league]) draw(); if (brain) refreshAll(); };
window.goBack = () => {
  if (inSettings) { closeSettings(); return true; }
  if (openTeam === null && view === "scores") return false;
  if (openTeam !== null) openTeam = null; else view = "scores";
  draw(); return true;
};

// ---------------------------------------------------------------- the person's choices

function rulesOf(d, saved) {
  const r = saved.rules || d.rules, last = Math.min(r.last_week, d.last_plan_week);
  const first = Math.min(r.first_week, last);
  return { first_week: first, last_week: last, once_only: r.once_only, double_weeks: r.double_weeks.filter(w => w >= first && w <= last) };
}

function loadChoice(name) {
  const d = reports[name];
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(`${name}-${d.season}`)) || {}; } catch { /* start fresh */ }
  const rules = rulesOf(d, saved);
  // Weeks that can still be planned: some league game hasn't kicked off.
  const weeks = [];
  for (let w = Math.max(d.week, rules.first_week); w <= rules.last_week; w++) {
    if (weeks.length || d.games.some(g => g.week === w && g.regular && !started(g))) weeks.push(w);
  }
  const from = weeks.includes(saved.from) ? saved.from : weeks[0];
  const later = weeks.filter(w => w >= from);
  return {
    rules, weeks, from, ownRules: !!saved.rules,
    goal: later.includes(saved.goal) ? saved.goal : later[Math.min(3, later.length - 1)],
    used: (saved.used || []).filter(id => d.teams.some(t => t.id === id)),
  };
}

function change(changes) {
  const key = `${league}-${reports[league].season}`;
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(key)) || {}; } catch { /* start fresh */ }
  localStorage.setItem(key, JSON.stringify({ ...saved, ...changes }));
  draw();
}

// ---------------------------------------------------------------- figures

/** Chances gathered into bands: [first value, last value, chance], every band between the outer ones included. */
function banded(chances, bandOf, endsOf) {
  const sums = new Map();
  for (const [value, chance] of chances) sums.set(bandOf(value), (sums.get(bandOf(value)) || 0) + chance);
  const keys = [...sums.keys()], out = [];
  for (let k = Math.min(...keys); k <= Math.max(...keys); k++) out.push({ k, ends: endsOf(k), chance: sums.get(k) || 0 });
  return out;
}
/** Points in threes: 0 to 2, 3 to 5 and so on. */
const pointBands = chances => banded(chances, v => Math.floor(v / 3), k => [3 * k, 3 * k + 2]);
/** Winning margins in threes on either side of a tie, so no band mixes the two winners. */
const marginBands = chances => banded(chances, v => Math.sign(v) * Math.ceil(Math.abs(v) / 3), k => k > 0 ? [3 * k - 2, 3 * k] : k < 0 ? [3 * k, 3 * k + 2] : [0, 0]);

/**
 * One distribution: a bar for each band, the predicted value as a line and the middle 80% shaded.
 * `at` turns a value into a place, counted in bands.
 */
function distribution({ bands, at, range, predicted, actual, live, fill, axis, tick, ticks, name, says, sides }) {
  const first = bands[0].k, last = bands.at(-1).k, top = Math.max(...bands.map(b => b.chance));
  const W = 360, H = 200, left = 34, right = W - 6, high = 34, base = 156, step = (right - left) / (last - first + 1);
  const x = place => left + (place - first) * step, y = chance => base - (base - high) * chance / top;
  const svg = h("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": name });
  const from = x(at(range[0] - .5)), to = x(at(range[1] + .5));
  svg.append(h("rect.middle", { x: from, y: high, width: to - from, height: base - high }));
  const line = gridStep(top);
  for (let c = 0; c <= top; c += line) svg.append(c ? h("line.grid", { x1: left, x2: right, y1: y(c), y2: y(c) }) : "",
    h("text", { x: left - 5, y: y(c) + 4, "text-anchor": "end" }, `${Math.round(100 * c)}%`));
  const read = h("p.small", { "aria-live": "polite" }, "Tap a bar to read its chance.");
  for (const band of bands) {
    if (band.chance) svg.append(h("rect." + fill(band.k), { x: x(band.k) + 1, y: y(band.chance), width: Math.max(step - 2, 1), height: base - y(band.chance) }));
    const say = () => { read.textContent = `${says(band.ends)}: ${band.chance ? percent(band.chance, 1) : "no past error gives this"}.`; };
    svg.append(h("rect", { x: x(band.k), y: high, width: step, height: base - high, fill: "transparent", onclick: say, onpointerenter: say }));
  }
  svg.append(h("line.axis", { x1: left, x2: right, y1: base, y2: base }));
  for (const value of ticks) {
    const place = x(at(value));
    if (place >= left && place <= right) svg.append(h("line.axis", { x1: place, x2: place, y1: base, y2: base + 4 }), h("text", { x: place, y: base + 17, "text-anchor": "middle" }, tick(value)));
  }
  const mark = x(at(predicted.value)), end = mark > W - 90 ? "end" : mark < left + 60 ? "start" : "middle";
  if (actual !== undefined) svg.append(h(live ? "line.live" : "line.actual", { x1: x(at(actual)), x2: x(at(actual)), y1: high - 6, y2: base }));
  svg.append(h("line.mark", { x1: mark, x2: mark, y1: high - 6, y2: base }), h("text", { x: mark, y: high - 11, "text-anchor": end }, predicted.text),
    h("text", { x: (left + right) / 2, y: H - 8, "text-anchor": "middle" }, axis));
  if (sides) svg.append(h("text", { x: left, y: 10 }, sides[0]), h("text", { x: right, y: 10, "text-anchor": "end" }, sides[1]));
  return { svg, read };
}
/**
 * Both teams' points back to back: the first team's bars stand on the axis and the second's hang from
 * it, on the same scales. The points are written between the two, clear of the bars.
 */
function mirrored(teams, says, name) {
  const all = teams.flatMap(t => t.bands), first = Math.min(...all.map(b => b.k)), last = Math.max(...all.map(b => b.k)), top = Math.max(...all.map(b => b.chance));
  const W = 360, H = 330, left = 34, right = W - 6, tall = 112, step = (right - left) / (last - first + 1), line = gridStep(top);
  const x = place => left + (place - first) * step, at = v => x((v + .5) / 3);
  const svg = h("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": name });
  const read = h("p.small", { "aria-live": "polite" }, "Tap a bar to read its chance.");
  teams.forEach((team, i) => {
    // Everything is measured away from the axis: up for the first team, down for the second.
    const way = i ? 1 : -1, base = i ? 176 : 154, y = far => base + way * far, high = chance => tall * chance / top;
    const block = (far, more) => ({ y: Math.min(base, y(far)), height: far, ...more });
    const from = at(team.range[0] - .5), to = at(team.range[1] + .5);
    svg.append(h("rect.middle", block(tall, { x: from, width: to - from })));
    for (let c = 0; c <= top; c += line) svg.append(c ? h("line.grid", { x1: left, x2: right, y1: y(high(c)), y2: y(high(c)) }) : "",
      h("text", { x: left - 5, y: y(high(c)) + 4, "text-anchor": "end" }, `${Math.round(100 * c)}%`));
    for (const band of team.bands) if (band.chance) svg.append(h("rect." + team.fill, block(high(band.chance), { x: x(band.k) + 1, width: Math.max(step - 2, 1) })));
    // Every band can be read on both sides, also where only one team has a bar.
    for (let k = first; k <= last; k++) {
      const chance = team.bands.find(b => b.k === k)?.chance;
      const say = () => { read.textContent = `${says(team, [3 * k, 3 * k + 2])}: ${chance ? percent(chance, 1) : "no past error gives this"}.`; };
      svg.append(h("rect", block(tall, { x: x(k), width: step, fill: "transparent", onclick: say, onpointerenter: say })));
    }
    svg.append(h("line.axis", { x1: left, x2: right, y1: base, y2: base }));
    const mark = at(team.expected), end = mark > W - 90 ? "end" : mark < left + 60 ? "start" : "middle";
    if (team.scored !== undefined) svg.append(h(team.live ? "line.live" : "line.actual", { x1: at(team.scored), x2: at(team.scored), y1: base, y2: y(tall + 6) }));
    svg.append(h("line.mark", { x1: mark, x2: mark, y1: base, y2: y(tall + 6) }), h("text", { x: mark, y: y(tall + 11) + (i ? 9 : 0), "text-anchor": end }, `predicted ${fixed(team.expected, 1)}`),
      h("text.side", { x: left, y: y(tall + 28) + (i ? 9 : 0) }, team.scored === undefined ? team.name : `${team.name}, ${team.live ? `${team.scored} so far` : `scored ${team.scored}`}`));
  });
  for (const value of tens(3 * first, 3 * last + 2, 10)) svg.append(h("line.axis", { x1: at(value), x2: at(value), y1: 154, y2: 158 }), h("line.axis", { x1: at(value), x2: at(value), y1: 172, y2: 176 }),
    h("text", { x: at(value), y: 169, "text-anchor": "middle" }, String(value)));
  svg.append(h("text", { x: right, y: H - 5, "text-anchor": "end" }, "points scored"));
  return { svg, read };
}
const gridStep = top => [.01, .02, .05, .1, .2, .5].find(gap => top / gap <= 4) || 1;
const tens = (from, to, gap) => { const out = []; for (let v = Math.ceil(from / gap) * gap; v <= to; v += gap) out.push(v); return out; };
const figure = ({ svg, read }, caption) => h("figure.plot", null, svg, h("figcaption", null, h("b", null, `Figure ${++figure.count}. `), caption), read);

/** "PHI by 7": a margin counts from the home team's side. */
const byText = (d, game, margin, digits = 0) => +margin.toFixed(digits) === 0 ? "even" : `${nameOf(d, margin > 0 ? game.home : game.away)} by ${Math.abs(margin).toFixed(digits)}`;

/** One game's distributions: both teams' points and the winning margin. */
function graphs(d, game) {
  const entry = liveOf(game), score = game.final || entry?.score, live = !!entry?.live, source = entry ? " from ESPN" : "";
  const result = outcome(d, game), [home, away] = game.expected, sides = [["away", game.away, 2], ["home", game.home, 1]];
  // An actual score no past error led to still gets its place on the axis.
  const ends = value => (score ? [[value, 0]] : []), scored = score && [score[1], score[0]];
  const points = sides.map(([, , place], i) => pointBands([...result.scores.filter(row => row[place]).map(row => [row[0], row[place]]), ...ends(scored?.[i])]));
  const span = ([low, high]) => low === high ? `${low}` : `${low} to ${high}`, middle = key => `${result[key].p10} to ${result[key].p90}`;
  const teams = figure(mirrored(sides.map(([key, id], i) => ({
    id, name: fullName(d, id), bands: points[i], range: [result[key].p10, result[key].p90], expected: result[key].expected, scored: scored?.[i], live, fill: key + "-fill",
  })), ({ id }, ends) => `${nameOf(d, id)} scores ${span(ends)}`, `Chance of each score, ${fullName(d, game.away)} above the axis and ${fullName(d, game.home)} below it`),
  `The chance of each final score, in bands of three points: ${fullName(d, game.away)} above the axis, ${fullName(d, game.home)} below it, on the same scales. Shaded: the middle 80%, ${middle("away")} for ${nameOf(d, game.away)} and ${middle("home")} for ${nameOf(d, game.home)}.${live ? ` Dotted lines: the live score at ${clockText(entry.at)}.` : score ? ` Solid lines: the actual scores${source}.` : ""}`);

  const { margin } = result, marginAt = v => .5 + (Math.abs(v) <= .5 ? v : Math.sign(v) * (.5 + (Math.abs(v) - .5) / 3));
  const won = score && score[0] - score[1], lean = marginBands([...margin.chances, ...ends(won)]), tie = lean.find(b => b.k === 0)?.chance || 0;
  const said = ends => ends[0] === 0 && ends[1] === 0 ? "A tie" : `${nameOf(d, ends[0] > 0 ? game.home : game.away)} wins by ${span(ends.map(Math.abs).sort((a, b) => a - b))}`;
  const winning = figure(distribution({
    bands: lean, actual: score ? won : undefined, live, at: marginAt, range: [margin.p10, margin.p90], fill: k => k > 0 ? "home-fill" : k < 0 ? "away-fill" : "tie-fill",
    predicted: { value: home - away, text: `predicted ${byText(d, game, home - away, 1)}` }, axis: "winning margin, in points",
    ticks: tens(lean[0].ends[0], lean.at(-1).ends[1], 10), tick: v => String(Math.abs(v)), says: said, sides: [`\u2190 ${nameOf(d, game.away)} wins`, `${nameOf(d, game.home)} wins \u2192`],
    name: `Chance of each winning margin, ${matchup(d, game)}`,
  }), `The winning margin, in bands of three points on each side of a tie. The bars on ${nameOf(d, game.home)}'s side add up to its ${percent(result.home.win_probability)} win chance${tie ? `, with half of the ${percent(tie, 1)} for a tie` : ""}. Shaded: the middle 80%, ${byText(d, game, margin.p10)} to ${byText(d, game, margin.p90)}.${live ? ` Dotted line: the live margin at ${clockText(entry.at)}, ${byText(d, game, won)}.` : score ? ` Solid line: the actual margin${source}, ${byText(d, game, won)}.` : ""}`);

  const values = (heads, rows) => h("div.scroll", null, h("table", null, h("thead", null, h("tr", null, heads.map((x, i) => h(i ? "th.num" : "th", null, x)))),
    h("tbody", null, rows.map(row => h("tr", null, row.map((x, i) => h(i ? "td.num" : "td", null, x)))))));
  const share = chance => chance ? percent(chance, 1) : "\u2013", both = [];
  const ks = points.flat().map(b => b.k);
  for (let k = Math.min(...ks); k <= Math.max(...ks); k++) both.push([span([3 * k, 3 * k + 2]), ...points.map(bands => share(bands.find(b => b.k === k)?.chance))]);
  return [teams, winning, h("details", null, h("summary", null, "The same chances as tables"),
    values(["Points", nameOf(d, game.away), nameOf(d, game.home)], both),
    values(["Margin", "Chance"], lean.map(b => [said(b.ends), share(b.chance)])))];
}

/** How often teams given each chance really won. */
function reliabilityFigure(rows) {
  const W = 340, H = 230, l = 44, b = 196, size = [W - l - 12, b - 12], x = p => l + p * size[0], y = p => b - p * size[1];
  const svg = h("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Predicted win chance against how often the home team really won" });
  for (const p of [0, .25, .5, .75, 1]) {
    svg.append(h("line.grid", { x1: l, x2: x(1), y1: y(p), y2: y(p) }),
      h("text", { x: l - 6, y: y(p) + 4, "text-anchor": "end" }, `${100 * p}%`), h("text", { x: x(p), y: b + 16, "text-anchor": "middle" }, `${100 * p}%`));
  }
  svg.append(h("line.axis", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), "stroke-dasharray": "4 4" }),
    h("text", { x: x(.5), y: H - 2, "text-anchor": "middle" }, "predicted chance"));
  for (const row of rows) {
    if (row["Actually won"] === null) continue;
    const px = x(row["Average chance"]), py = y(row["Actually won"]);
    svg.append(h("circle.home-fill", { cx: px, cy: py, r: 5, stroke: "var(--paper)", "stroke-width": 2 }),
      h("text", { x: px + 9, y: py + 14 }, `${row.Games} games`));
  }
  return h("figure.plot", null, svg, h("figcaption", null, h("b", null, `Figure ${++figure.count}. `),
    "How often the home team really won, against the chance it was given. On the dashed line the two are equal."));
}

// ---------------------------------------------------------------- training

const seconds = n => n < 90 ? plural(Math.max(1, Math.round(n)), "second") : `${Math.round(n / 60)} minutes`;

/** Says how long it will take first, and asks before a long run. */
/** What the page says around each kind of run. */
const RUNS = {
  train: {
    unit: "forest", offer: (weeks, takes) => `This will take about ${seconds(takes)} on this phone: a new forest, and one for each of ${plural(weeks, "past week")} to test it honestly. The next training is quick, because tested weeks are kept.`,
    done: took => `Trained in ${seconds(took)}.`, stopped: "Training stopped. The model in use hasn't changed, and the weeks already tested are kept.",
    failed: why => `Training stopped: ${why} The model in use hasn't changed.`,
  },
  backtest: {
    unit: "past week", offer: (weeks, takes) => `This will take about ${seconds(takes)} on this phone: one forest for each of ${plural(weeks, "past week")}. Tested weeks are kept, also for training with these settings.`,
    done: took => `Tested in ${seconds(took)}. The results are below.`, stopped: "The backtest stopped. The weeks already tested are kept, so it carries on from there next time.",
    failed: why => `The backtest stopped: ${why}`,
  },
  optimize: {
    estimate: "estimateSearch", offer: (trials, takes) => `This will take about ${seconds(takes)} on this phone: ${plural(trials, "trial")}, then the best ones again in full. Seasons that aren't on the phone yet are downloaded first. Tested weeks are kept.`,
    says: (now, total, { trial, trials, best, left }) => `${trial < trials ? `Trial ${trial + 1} of ${trials}` : "Testing the best ones in full"}.${best ? ` Best so far: ${fixed(best.error, 2)} points off with ${best.text}.` : ""}${left ? ` About ${seconds(left)} left.` : ""}`,
    done: took => `Searched in ${seconds(took)}. The result is below.`, stopped: (now, since) => now.best?.at >= since ? "The search stopped. The best settings found so far are below, and the same search carries on from there." : `The search stopped before it found anything new.${now.best ? " Below is the earlier search." : ""}`,
    failed: why => `The search stopped: ${why}`,
  },
};
const train = (name, sure = false) => begin(name, "train", null, sure);

/** Trains, or tests trial settings. A long run asks first. */
async function begin(name, kind, wanted = null, sure = false) {
  const now = state[name], words = RUNS[kind];
  if (Object.values(state).some(other => other.run)) { now.said = "A training run is already under way."; return draw(); }
  const since = Date.now();
  now.said = null; now.offer = null;
  const estimating = now.run = { kind, text: "Working out how long this takes\u2026", done: 0, total: 0 };
  draw();
  try {
    const { weeks, seconds: takes } = await ask(words.estimate || "estimate", [name, wanted]);
    // The worker had nothing to stop yet.
    if (estimating.stopped) throw new Error("Stopped.");
    if (!sure && takes > LONG_RUN) {
      now.offer = { text: words.offer(weeks, takes), start: () => begin(name, kind, wanted, true) }; now.run = null;
      return draw();
    }
    phone?.busy(true);
    const began = performance.now();
    await ask(kind, wanted ? [name, wanted] : [name], (done, total, info) => {
      const left = done > 1 ? (performance.now() - began) / 1000 / done * (total - done) : null;
      now.run = { kind, done, total, text: words.says ? words.says(done, total, info) : `${done} of ${plural(total, words.unit)} ${kind === "train" ? "grown" : "tested"}${left ? `, about ${seconds(left)} left` : ""}` };
      showRun(name, now.run);
    });
    const took = (performance.now() - began) / 1000;
    if (kind === "train") await load(name); else await loadTrials(name);
    now.said = words.done(took);
  } catch (error) {
    // A stopped search has something to show too.
    if (kind !== "train") await loadTrials(name);
    now.said = error.message !== "Stopped." ? words.failed(error.message) : typeof words.stopped === "function" ? words.stopped(now, since) : words.stopped;
  } finally {
    now.run = null;
    phone?.busy(false);
    // Also when the other league is open: its button waited for this.
    draw();
  }
}
function showRun(name, run) {
  const text = document.getElementById("run-text-" + name), bar = document.getElementById("run-bar-" + name);
  if (text) text.textContent = run.text;
  if (bar && run.total) { bar.setAttribute("max", run.total); bar.setAttribute("value", run.done); }
}

const FIELDS = {
  nfl: [
    ["history_games", "Games to look back", 4, 40, 1, "The most games behind each team's recent form."],
    ["half_life_games", "Games until a game counts half", 1, 40, 0.5, "Lower means recent games count for more."],
    ["train_seasons", "Earlier seasons to learn from", 1, 6, 1, "The season so far is always added. More seasons may need a download."],
  ],
  college: [
    ["lookback_games", "Games to look back", 3, 15, 1, "Finished games behind each team's recent form."],
    ["first_season", "First training season", 2018, 2100, 1, "Earlier seasons give more games to learn from, but older football. They may need a download."],
  ],
};

function trainingSettings(name, d) {
  const now = state[name], draft = now.draft || d.settings;
  const save = async wanted => {
    try {
      await ask("saveSettings", [name, wanted]);
      Object.assign(now, { draft: null, offer: null, said: "Saved. Press Train to use these settings." });
      await load(name);
      await loadTrials(name);
      refresh(name);
    } catch (error) { now.said = error.message; draw(); }
  };
  return h("details", { open: now.settingsOpen, ontoggle: e => { now.settingsOpen = e.target.open; } },
    h("summary", null, "Training settings"),
    h("div.choices", null,
      settingFields(name, draft, (key, value) => { now.draft = { ...(now.draft || d.settings), [key]: value }; }, true),
      h("p.small", null, "Saving doesn't train. Used teams, the goal week and the pick'em settings never need training."),
      h("div.row", null, h("button.button", { onclick: () => save(now.draft || d.settings) }, "Save"),
        h("button.button", { onclick: () => save(d.defaults) }, "Back to the defaults"))));
}

/** One line on every page: the model it uses, and when something needs doing, a way to that league's settings. */
const settingFields = (name, values, change, explain) => FIELDS[name].map(([key, label, min, max, step, help]) => h("label", null, label,
  h("input", { type: "number", inputmode: "decimal", min, max, step, value: values[key], oninput: e => change(key, e.target.value) }),
  explain && h("span.small", null, `${help} From ${min} to ${max === 2100 ? "last season" : max}.`)));

// ---------------------------------------------------------------- trying out settings

/** The kept trials, once Settings has been opened. */
async function loadTrials(name) {
  try { [state[name].trials, state[name].best] = await Promise.all([ask("trials", [name]), ask("best", [name])]); } catch (error) { console.warn("trials", error); }
}
const VERDICTS = {
  current: () => "These are the current settings.",
  same: () => "No clear difference: chance alone can explain it, so there is no reason to change your settings.",
  worse: () => "Worse than the current settings, by more than chance explains.",
  better: check => `Better than the current settings by more than chance explains, and it held up in ${check}.`,
  unconfirmed: check => `Better in the earlier seasons, but not in ${check}, which had no part in the comparison. That is how luck looks.`,
  unknown: () => "There are too few games or weeks to tell a real difference from chance.",
};
/** A change with its uncertainty. Below zero is fewer points off. */

/** Fills the settings in. Saving and training stay with the person. */
const useThese = (name, settings) => h("button.button", { onclick: () => {
  Object.assign(state[name], { draft: { ...settings }, settingsOpen: true, said: "Filled in under Training settings. Save them, then press Train to use them." });
  draw();
  document.getElementById("settings-" + name)?.scrollIntoView({ block: "start" });
} }, "Use these settings");

const BEST = {
  current: () => "The search found nothing better than your current settings.",
  same: () => "The gain is within what chance alone can do, so there is no reason to change your settings.",
  few: () => "The time frame has too few weeks to tell a real gain from chance, so there is no reason yet to change your settings.",
  unchecked: () => "The gain is more than chance explains, but there are too few other games to check it on.",
  better: () => "The gain is more than chance explains, and the settings are also better on the other weeks.",
  lucky: () => "The gain is more than chance explains, but it is gone on the other weeks. That is how luck looks, so there is no reason to change your settings.",
};

/** The weeks a search judges settings on. */
function frameOf(name, d) {
  const weeks = [...d.past_weeks].sort((a, b) => a[0] - b[0] || a[1] - b[1]).filter(([season]) => season >= d.season - 2), now = state[name];
  const wanted = now.frame ||= { kind: "this", from: null, to: null, budget: 20, earlier: false };
  const year = wanted.kind === "last" ? d.season - 1 : d.season, those = weeks.filter(([season]) => season === year), key = week => week && week[0] + "|" + week[1];
  const pick = (chosen, other) => weeks.find(week => key(week) === chosen) || other;
  const [from, to] = wanted.kind === "weeks" ? [pick(wanted.from, those[0] || weeks[0]), pick(wanted.to, weeks.at(-1))] : [those[0], those.at(-1)];
  return { weeks, wanted, from, to, key };
}

function optimizeBox(name, d) {
  const now = state[name], { weeks, wanted, from, to, key } = frameOf(name, d), busy = Object.values(state).some(other => other.run);
  const select = (label, value, options, change) => h("label", null, label, h("select", { onchange: e => { change(e.target.value); draw(); } }, options.map(([each, text]) => h("option", { value: each, selected: each === value }, text))));
  const named = weeks.map(week => [key(week), `${week[0]} ${week[2]}`]), ready = from && to && weeks.indexOf(from) <= weeks.indexOf(to);
  return h("details", { open: now.bestOpen, ontoggle: e => { now.bestOpen = e.target.open; } },
    h("summary", null, "Optimize: find the best settings"),
    h("p.small", null, "Looks for the training settings whose predictions were closest to the actual scores in a time frame, each week predicted from earlier games only. Your model and saved settings stay as they are."),
    h("div.choices", null,
      select("Time frame", wanted.kind, [["this", "This season"], ["last", "Last season"], ["weeks", "From week to week"]], value => { wanted.kind = value; }),
      wanted.kind === "weeks" && h("div.row", null, select("From", key(from), named, value => { wanted.from = value; }), select("To", key(to), named, value => { wanted.to = value; })),
      h("label", null, "Trials", h("input", { type: "number", inputmode: "numeric", min: 8, max: 30, step: 1, value: wanted.budget, oninput: e => { wanted.budget = e.target.value; } }),
        h("span.small", null, "From 8 to 30. More trials take longer and seldom find much more.")),
      name === "college" && h("label.choice", null, h("input", { type: "checkbox", checked: wanted.earlier, onchange: e => { wanted.earlier = e.target.checked; } }), "Also try learning from earlier seasons. Large downloads."),
      !ready && h("p.small", null, from && to ? "The first week has to come before the last." : "No past weeks there yet."),
      h("div.row", null, h("button.button", { disabled: busy || !ready, onclick: () => begin(name, "optimize", { from: from.slice(0, 2), to: to.slice(0, 2), budget: Number(wanted.budget), earlier: wanted.earlier }) }, "Optimize"))),
    now.best && searchResult(name, now.best), searchMethod());
}
function searchResult(name, found) {
  const { result, trials } = found, figure = part("The graphs", () => searchGraphs(name, found));
  const row = (text, key) => h("tr", null, h("td", null, text), h("td.num", null, fixed(result.frame[key], 2)), result.rest && h("td.num", null, fixed(result.rest[key], 2)));
  const gain = ({ change, margin }) => `${signed(change, 2)} \u00b1 ${fixed(margin, 2)}`, isBest = result && result.verdict === "current", plain = result && found.default_text === found.current_text;
  return h("div", null,
    h("p", null, h("b", null, result ? "Best settings found. " : "Best so far, from an unfinished search. "), `${found.text[0].toUpperCase()}${found.text.slice(1)}, for ${found.span}, after ${plural(trials.length, "trial")}.`),
    result ? [
      h("p", null, BEST[result.verdict]()),
      h("div.scroll", null, h("table", null, h("caption", null, "Points off per team. Lower is better."),
        h("thead", null, h("tr", null, h("th", null, "Settings"), h("th.num", null, "Time frame"), result.rest && h("th.num", null, "Other weeks"))),
        h("tbody", null, !isBest && row("Best found", "best"), row(`Current${plain ? ", the defaults" : ""}: ${found.current_text}`, "current"), !plain && row(`Default: ${found.default_text}`, "standard"),
          !isBest && h("tr", null, h("td", null, "Best against current"), h("td.num", null, gain(result.frame)), result.rest && h("td.num", null, gain(result.rest))),
          h("tr", null, h("td", null, "Games"), h("td.num", null, String(result.frame.games)), result.rest && h("td.num", null, String(result.rest.games)))))),
      winnersTable(result, { isBest, plain, current: `Current${plain ? ", the defaults" : ""}`, standard: "Default" }),
      h("p.small", null, `The error in the time frame flatters the best settings, because they were picked for being lowest there. ${result.rest ? "The other weeks weren't used to pick them, so they are a fairer check, though not a separate one: earlier games also train later predictions. " : ""}The \u00b1 is a 95% margin${isBest ? "" : `, widened in the time frame for the ${plural(found.tried, "other setting")} tried so far`}.`),
    ] : h("p.small", null, `${fixed(found.top, 2)} points off in the quick test. It hasn't been compared in full yet: press Optimize again to finish.`),
    found.corrected && h("p.small", null, "A past result or the model has changed since this search. Run it again for up-to-date figures."),
    found.changed && h("p.small", null, "The saved settings changed since this search: \u201ccurrent\u201d means the ones from then."),
    figure,
    !isBest && h("div.row", null, useThese(name, found.chosen)));
}
/** What the graphs of a search can have along the bottom. */
const axesOf = name => [["trial", "Trial number"], ...FIELDS[name].map(([key, label]) => [key, label])];
const share = value => (value === null || value === undefined ? "\u2013" : `${fixed(100 * value, 1)}%`);

/** Every trial's error and its share of winners picked, over the same axis. Tapping a dot says more about that trial. */
function searchGraphs(name, found) {
  const now = state[name], { trials, chosen, settings } = found, axis = now.axis || "trial", same = (a, b) => Object.keys(a).every(key => a[key] === b[key]);
  const places = trials.map((trial, i) => (axis === "trial" ? i + 1 : trial.settings[axis])), at = now.dot?.search === found.at ? now.dot.i : null, open = trials[at];
  const marks = { current: trials.findIndex(trial => same(trial.settings, settings)), best: trials.findIndex(trial => same(trial.settings, chosen)) };
  const common = { places, marks, at, label: axis === "trial" ? "trial" : axesOf(name).find(([key]) => key === axis)[1].toLowerCase(), pick: i => { now.dot = { search: found.at, i }; draw(); } };
  const errors = trials.map(trial => trial.error), won = trials.map(trial => trial.winners ?? null), known = won.filter(value => value !== null), n = found.counted;
  return h("div", null,
    h("div.choices", null, h("label", null, "Along the bottom", h("select", { onchange: e => { now.axis = e.target.value; draw(); } }, axesOf(name).map(([key, text]) => h("option", { value: key, selected: key === axis }, text))))),
    h("figure", null, dots({ ...common, values: errors, least: .02, text: value => fixed(value, 2), line: axis === "trial", says: `Points off per team for each of ${plural(trials.length, "trial")}` }),
      h("figcaption", null, `Points off per team for each trial, in the quick test. ${marks.best === marks.current ? "The hollow dot is the current settings, the best found." : "The hollow dot is the current settings, the diamond the best found."}${axis === "trial" ? " The line is the best so far." : ""}`)),
    known.length ? h("figure", null, dots({ ...common, values: won, least: .04, text: share, says: `Share of winners picked for each of ${plural(trials.length, "trial")}` }),
      h("figcaption", null, `Winners picked: how often the likelier team won, for the same trials, on the ${plural(n, "game")} with enough tested games before them. The search doesn't use it.`))
      : h("p.small", null, "This search is from before the app counted the winners picked. Run it again to see them."),
    h("p.small", { "aria-live": "polite" }, open ? `Trial ${at + 1}: ${open.text}. ${fixed(open.error, 2)} points off per team, ${open.winners === null || open.winners === undefined ? "winners not counted" : `${share(open.winners)} of winners picked`}.` : "Tap a dot for that trial's settings."),
    axis !== "trial" && h("p.small", null, "The other settings change from dot to dot too, so this doesn't show the effect of this setting alone."),
    known.length > 0 && h("p.small", null, `One game is ${fixed(100 / n, 1)} percentage points of winners, so a small gap between dots is only a few games.`,
      found.result?.frame.winners && found.result.verdict !== "current" && " The table above compares the best and current settings game by game, with a margin for chance."),
    h("details", { open: now.allTrials, ontoggle: e => { now.allTrials = e.target.open; } }, h("summary", null, "All trials"), h("div.scroll", null, h("table", null,
      h("thead", null, h("tr", null, ["Trial", "Settings", "Off", "Winners"].map((text, i) => h(i > 1 ? "th.num" : "th", null, text)))),
      h("tbody", null, trials.map((trial, i) => h("tr", null, h("td", null, String(i + 1)), h("td", null, trial.text), h("td.num", null, fixed(trial.error, 2)), h("td.num", null, share(trial.winners)))))))));
}
/** One dot for each trial. `least` is the smallest range shown, so that tiny differences look tiny. */
function dots({ places, values, marks, at, label, text, line, least, says, pick }) {
  const W = 360, H = 190, left = 44, right = W - 8, high = 12, base = 150, known = values.map((value, i) => i).filter(i => values[i] !== null);
  const seen = known.map(i => values[i]), middle = (Math.min(...seen) + Math.max(...seen)) / 2, span = Math.max(Math.max(...seen) - Math.min(...seen), least), low = middle - span / 2;
  const first = Math.min(...places), last = Math.max(...places), x = i => left + 8 + (right - left - 16) * (last > first ? (places[i] - first) / (last - first) : .5), y = value => base - 8 - (base - high - 16) * (value - low) / span;
  const svg = h("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${says}, from ${text(Math.min(...seen))} to ${text(Math.max(...seen))}`, onclick: event => {
    const box = svg.getBoundingClientRect(), px = (event.clientX - box.left) * W / box.width, py = (event.clientY - box.top) * H / box.height;
    pick(known.reduce((near, i) => (Math.hypot(x(i) - px, y(values[i]) - py) < Math.hypot(x(near) - px, y(values[near]) - py) ? i : near)));
  } });
  for (const value of [low, middle, low + span]) svg.append(h("line.grid", { x1: left, x2: right, y1: y(value), y2: y(value) }), h("text", { x: left - 5, y: y(value) + 4, "text-anchor": "end" }, text(value)));
  if (at !== null) svg.append(h("line.mark", { x1: x(at), x2: x(at), y1: high - 4, y2: base }));
  if (line) {
    let best = Infinity, path = "";
    values.forEach((value, i) => { const before = best; best = Math.min(best, value); path += i ? `H${x(i)}${best < before ? `V${y(best)}` : ""}` : `M${x(0)} ${y(best)}`; });
    svg.append(h("path.best", { d: path }));
  }
  const dot = (i, kind) => svg.append(h("circle." + kind, { cx: x(i), cy: y(values[i]), r: kind === "trial" ? 3.5 : 5 }));
  known.filter(i => i !== marks.current && i !== marks.best).forEach(i => dot(i, "trial"));
  if (known.includes(marks.best) && marks.best !== marks.current) { const [cx, cy] = [x(marks.best), y(values[marks.best])]; svg.append(h("path.found", { d: `M${cx} ${cy - 7}L${cx + 7} ${cy}L${cx} ${cy + 7}L${cx - 7} ${cy}Z` })); }
  if (known.includes(marks.current)) dot(marks.current, "current");
  const end = (value, anchor, px) => h("text", { x: px, y: base + 16, "text-anchor": anchor }, String(value));
  svg.append(h("line.axis", { x1: left, x2: right, y1: base, y2: base }), ...(last > first ? [end(first, "middle", left + 8), end(last, "middle", right - 8)] : [end(first, "middle", x(0))]), h("text", { x: right, y: H - 4, "text-anchor": "end" }, label));
  return svg;
}
/** The likelier team's record with the best settings and the current ones. Shown beside the error, never used to choose. */
function winnersTable({ frame, rest }, { isBest, plain, current, standard }) {
  if (!frame.winners) return "";
  const both = [frame.winners, rest?.winners].filter(Boolean), cells = make => both.map(part => h("td.num", null, make(part)));
  const row = (text, key) => h("tr", null, h("td", null, text), cells(part => share(part[key])));
  return h("div.scroll", null, h("table", null, h("caption", null, "Winners picked: how often the likelier team won. The search doesn't use it."),
    h("thead", null, h("tr", null, h("th", null, "Settings"), h("th.num", null, "Time frame"), rest?.winners && h("th.num", null, "Other weeks"))),
    h("tbody", null, !isBest && row("Best found", "best"), row(current, "current"), !plain && row(standard, "standard"),
      !isBest && h("tr", null, h("td", null, "Best against current, in percentage points"), cells(({ change, margin }) => `${signed(100 * change)} \u00b1 ${margin === null ? "n/a" : fixed(100 * margin, 1)}`)),
      h("tr", null, h("td", null, "Games"), cells(part => String(part.games))))));
}
const searchMethod = () => h("details", null, h("summary", null, "How the search works"),
  prose("p", "For settings $\\theta$, the error is the average miss over the $n$ games of the time frame. $\\Delta$ is a score minus its prediction, from earlier games only, for the home and the away team:"),
  math("E(\\theta) = \\frac{1}{2n} \\sum_{g=1}^{n} \\left( |\\Delta^h_g(\\theta)| + |\\Delta^a_g(\\theta)| \\right)", true),
  prose("p", "Testing settings is slow, so a Gaussian process stands in for $E$. It treats nearby settings as alike and allows for noise $\\varepsilon$:"),
  math("E(\\theta_i) = f(\\theta_i) + \\varepsilon_i, \\quad f \\sim \\mathcal{GP}(m, k)", true),
  math("k(\\theta, \\theta') = \\sigma^2 \\left( 1 + \\sqrt{5}\\, r + \\tfrac{5}{3} r^2 \\right) e^{-\\sqrt{5}\\, r}", true),
  prose("p", "where $r$ is the distance between the settings, scaled for each setting. The first trials are the current settings, the defaults and a few spread over the whole range. Each next trial has the largest expected improvement on $f^*,$ the lowest error the process believes in so far:"),
  math("\\mathrm{EI}(\\theta) = (f^* - \\mu)\\,\\Phi(z) + s\\,\\varphi(z)", true),
  math("z = (f^* - \\mu) / s", true),
  prose("p", "with $\\mu$ and $s$ the process's prediction and its uncertainty at $\\theta$. Only values the settings allow are tried. The search uses smaller forests; the best three are tested again at full size."));

function backtestBox(name, d) {
  const now = state[name], draft = now.trial || d.settings, found = now.trials, busy = Object.values(state).some(other => other.run);
  const forget = async id => { await ask("forgetTrials", [name, id]); await loadTrials(name); draw(); };
  return h("details", { open: now.trialOpen, ontoggle: e => { now.trialOpen = e.target.open; } },
    h("summary", null, "Backtest: try settings on past games"),
    h("p.small", null, "Predicts the past weeks again with the settings below, each week from earlier games only, and compares them with the current settings on the same games. Your model and saved settings stay as they are."),
    h("div.choices", null, settingFields(name, draft, (key, value) => { now.trial = { ...(now.trial || d.settings), [key]: value }; }),
      h("div.row", null, h("button.button", { disabled: busy, onclick: () => begin(name, "backtest", { ...(now.trial || d.settings) }) }, "Run backtest"))),
    found?.trials.length ? trialResults(name, d, found, forget)
      : found?.kept > found?.old && h("p.small", null, "The saved settings changed since these trials, or they share no games. Run a backtest to compare them with the current ones."),
    found?.old > 0 && h("p.small", null, `${plural(found.old, "kept trial")} came before a past result or the model changed, so ${found.old === 1 ? "it isn't" : "they aren't"} compared. Run ${found.old === 1 ? "it" : "them"} again to include ${found.old === 1 ? "it" : "them"}.`),
    found?.unreadable && h("p.small", null, "The phone couldn't read the earlier trials just now."),
    (found?.kept > 0 || found?.unreadable) && h("button.link", { onclick: () => forget(null) }, "Clear all trials"));
}

function trialResults(name, d, found, forget) {
  const { check, seasons, trials, average, line } = found, earlier = check === null ? [] : seasons.filter(season => season < check);
  const span = earlier.length ? earlier.length > 1 ? `${earlier[0]} to ${earlier.at(-1)}` : String(earlier[0]) : null, later = seasons.at(-1) > check ? `${check} on` : String(check);
  const columns = check === null ? [["all", "All games"]] : [...(span ? [["earlier", span]] : []), ["check", `${later} (check)`]], cell = (values, key) => (values[key] === undefined || values[key] === null ? "" : fixed(values[key], 2));
  const order = [...trials].sort((a, b) => (span ? a.figures.earlier.off - b.figures.earlier.off : 0));
  return h("div", null,
    h("div.scroll", null, h("table", null, h("caption", null, `Points off per team on the ${plural(found.games, "game")} that every trial predicted. Lower is better.`),
      h("thead", null, h("tr", null, h("th", null, "Settings"), columns.map(([, text]) => h("th.num", null, text)))),
      h("tbody", null,
        order.map(trial => h("tr", null, h("td", null, trial.text, trial.verdict === "current" && " (current)"), columns.map(([key]) => h("td.num", null, cell({ [key]: trial.figures[key]?.off }, key))))),
        Object.values(line).some(value => value !== null) && h("tr", null, h("td", null, "Betting line"), columns.map(([key]) => h("td.num", null, cell(line, key)))),
        h("tr", null, h("td", null, "League average"), columns.map(([key]) => h("td.num", null, cell(average, key))))))),
    h("div.scroll", null, h("table", null, h("caption", null, "Winners picked: how often the likelier team won, on the same games."),
      h("thead", null, h("tr", null, h("th", null, "Settings"), columns.map(([, text]) => h("th.num", null, text)))),
      h("tbody", null, order.map(trial => h("tr", null, h("td", null, trial.text, trial.verdict === "current" && " (current)"), columns.map(([key]) => h("td.num", null, trial.figures[key] ? share(trial.figures[key].right) : ""))))))),
    span && h("p.small", null, `Settings are compared on ${span}. ${later} is held back as a check, because the best of several trials is partly lucky on the games it was picked on. The more settings you try, the larger a difference has to be to count.`),
    order.filter(trial => trial.verdict !== "current").map(trial => h("details", null, h("summary", null, trial.text), h("p", null, VERDICTS[trial.verdict](later)),
      h("div.scroll", null, h("table", null,
        h("thead", null, h("tr", null, ["Season", "Games", "Off", "Change", "Won", "Brier"].map((text, i) => h(i ? "th.num" : "th", null, text)))),
        h("tbody", null, [...seasons, "all"].map(key => {
          const f = trial.figures[key];
          return h("tr", null, h("td", null, key === "all" ? "All" : String(key)),
            [String(f.games), fixed(f.off, 2), [signed(f.change, 2), h("br"), "\u00b1 " + fixed(f.margin, 2)], `${Math.round(100 * f.right)}%`, fixed(f.brier, 3)].map(text => h("td.num", null, text)));
        })))),
      h("p.small", null, `Off: points off per team. Change: that compared with the current settings, with its 95% margin, widened for the ${plural(found.tried, "other setting")} tried on these games so far; n/a means too few weeks. Won: how often the likelier team won. The Brier score judges the win chances; lower is better.`),
      h("div.row", null,
        useThese(name, trial.settings),
        h("button.button", { onclick: () => forget(trial.id) }, "Remove")))));
}

/** What a model trained by an earlier version of the app lacks: in short, and in Settings. */
const NEWER = {
  nfl: ["Predictions can now count who starts at quarterback.", "The model now counts who starts at quarterback. Press Train to use that; until then it predicts as before."],
  college: ["The model now learns from every team's games.", "The model now learns from every top-division team's games, not only the SEC's. Press Train to use that; until then the old model predicts."],
};
function modelLine(d) {
  const r = d.record, run = state[league].run, link = text => h("button.link", { onclick: () => openSettings(league) }, text);
  // Trying out settings changes nothing here.
  if (run?.kind === "train") return h("p.note", null, `${r ? "A new model" : "The first model"} is being trained. `, link("See how far it is"));
  if (!r) return h("p.note", null, `There is no model for ${d.postseason ? "the bowls and playoffs" : d.week_names[d.week]} yet, so there are no predictions. `, link("Train it in Settings"));
  if (d.old_method) return h("p.note", null, NEWER[league][0], " ", link("Train it in Settings"));
  if (!d.changes?.length) return h("p.small", null, `Uses the model trained ${day(r.trained_at, { dateStyle: "medium", timeStyle: "short" })}, on games through ${r.through}.`);
  const settings = Object.keys(d.used).some(key => d.used[key] !== d.settings[key]), results = d.changes.length > settings;
  return h("p.note", null, `${settings && results ? "Results and training settings have" : settings ? "The training settings have" : "Results have"} changed since the model was trained. `, link("Train it in Settings"));
}

/** Which model the pages use, what is newer, and the only button that trains. */
function modelBox(name, d) {
  const now = state[name], r = d.record;
  const other = Object.keys(LEAGUES).find(key => key !== name && state[key].run);
  const busy = now.run && h("div", null, h("p", { id: "run-text-" + name, "aria-live": "polite" }, now.run.text),
    h("progress", { id: "run-bar-" + name, max: now.run.total || null, value: now.run.total ? now.run.done : null }),
    h("button.button", { onclick: () => { now.run.stopped = true; showRun(name, { text: "Stopping\u2026" }); ask("stop"); } }, "Stop"),
    h("p.small", null, "You can read the other pages meanwhile. Keep the app open: finished weeks are saved if you stop."));
  const offer = now.offer && h("div.note", null,
    h("p", null, now.offer.text),
    h("div.row", null, h("button.button.train", { disabled: !!other, onclick: now.offer.start }, "Start"), h("button.button.train", { onclick: () => { now.offer = null; draw(); } }, "Not now")));
  return h("div", null, refreshBox(name),
    r ? h("p", null, h("b", null, "Model. "), `Trained ${day(r.trained_at, { dateStyle: "medium", timeStyle: "short" })} on ${r.line}.`,
      d.stats_through !== r.through && ` Team stats run through ${d.stats_through}.`)
      : h("p", null, h("b", null, "No model yet. "), `Press Train to get predictions for ${d.week_names[d.week]}.`),
    !d.old_method && d.changes?.length > 0 && h("p.note", null, d.changes.join(" "), " Press Train to update the predictions."),
    d.old_method && h("p.note", null, NEWER[name][1]),
    d.settings_lost && h("p.note", null, "The phone couldn't read your saved training settings just now, so the defaults are shown below. Saving would replace yours."),
    now.said && h("p.note", { role: "status" }, now.said),
    busy || offer || h("button.button.train", { disabled: !!other, onclick: () => train(name) }, "Train"),
    !busy && other && h("p.small", null, `${LEAGUES[other]} is training or testing now. This can start when it's done.`),
    r?.previous && comparison(r),
    trainingSettings(name, d), backtestBox(name, d), optimizeBox(name, d));
}

function comparison(r) {
  // The change between the figures as shown, so the sentence always adds up.
  const [before, after] = [r.previous.accuracy.MAE.toFixed(2), r.accuracy.MAE.toFixed(2)], change = after - before;
  return h("p.small", null, before === after ? `The last training left the average error at ${before} points.` :
    `The last training made the average error ${Math.abs(change).toFixed(2)} points ${change > 0 ? "higher (worse)" : "lower (better)"}: ${before} before, ${after} now.`);
}

// ---------------------------------------------------------------- the survival report

function kickoffText(game) {
  if (!game.kickoff) return "";
  return day(Date.parse(game.kickoff), { weekday: "short", hour: "numeric", minute: "2-digit" });
}
const matchup = (d, g) => `${nameOf(d, g.away)} ${g.neutral ? "vs" : "@"} ${nameOf(d, g.home)}`;

function detail(d, game) {
  const result = outcome(d, game), { margin, total } = result, [home, away] = game.expected, live = liveOf(game), side = (key, id) => {
    const t = result[key];
    return [h("span", null, h("span.key." + key), nameOf(d, id)), fixed(t.expected, 1), `${t.p10} to ${t.p90}`, percent(t.win_probability)];
  };
  const both = d.inputs[game.home] && d.inputs[game.away];
  const digits = i => [game.home, game.away].some(id => Math.abs(d.inputs[id][i]) >= 10) ? 1 : 3;
  const rows = [side("away", game.away), side("home", game.home),
    ["Margin", byText(d, game, home - away, 1), `${byText(d, game, margin.p10)} to ${byText(d, game, margin.p90)}`, ""], ["Total", fixed(home + away, 1), `${total.p10} to ${total.p90}`, ""]];
  return h("div", null,
    h("p", null, h("b", null, `${fullName(d, game.away)} ${game.neutral ? "vs" : "at"} ${fullName(d, game.home)}. `), game.bowl && `${game.bowl}. `,
      game.final ? `Final score: ${nameOf(d, game.away)} ${game.final[1]}, ${nameOf(d, game.home)} ${game.final[0]}.` : `${kickoffText(game)}.`, live && ` ${liveText(d, game, live)}`,
      game.line && game.line[0] !== null && ` ${lineText(d, game)}`),
    h("div.scroll", null, h("table", null,
      h("thead", null, h("tr", null, ["", "Predicted", "Middle 80%", "Wins"].map((x, i) => h(i ? "th.num" : "th", null, x)))),
      h("tbody", null, rows.map(row => h("tr", null, row.map((x, i) => h(i === 0 ? "td" : i === 2 ? "td.right" : "td.num", null, x))))))),
    starters(d, game),
    graphs(d, game),
    h("p.small", null, game.seen ? `These chances rest on the ${plural(game.seen, "game")} tested before this one: each game's prediction errors are added to this prediction, giving one possible final score.`
      : d.errors.length >= 20 ? `These chances rest on ${plural(d.errors.length, "past game")}: each game's prediction errors are added to this prediction, giving one possible final score.`
      : `These chances rest on ${plural(d.all_errors.length, "past team score")}: every pair of their prediction errors is added to this prediction, giving one possible final score.`),
    both && !game.seen && h("details", null, h("summary", null, "What the model knew about each team"),
      h("div.scroll", null, h("table", null,
        h("thead", null, h("tr", null, h("th", null, "Before this week"), h("th.num", null, nameOf(d, game.away)), h("th.num", null, nameOf(d, game.home)))),
        h("tbody", null, d.input_names.map((name, i) => h("tr", null, h("td", null, name),
          h("td.num", null, fixed(d.inputs[game.away][i], digits(i))), h("td.num", null, fixed(d.inputs[game.home][i], digits(i))))))))));
}

const pointsText = points => (Math.abs(points) < .05 ? "no points" : `${signed(points)} ${Math.abs(points).toFixed(1) === "1.0" ? "point" : "points"}`);
/** Who is assumed to start at quarterback, what that adds, and a switch to somebody else. */
function starters(d, game) {
  if (!game.passers) return null;
  // Once it has kicked off there is nothing left to choose.
  const open = !game.final && !started(game), mine = game.passers.some(side => side.assumed !== undefined);
  const choose = async (side, passer) => {
    try { await ask("chooseStarter", [game.game_id, side, passer]); await load("nfl"); } catch (error) { state.nfl.problem = error.message; draw(); }
  };
  const one = side => {
    const { passer, name, points, others, assumed } = game.passers[side], usual = assumed === undefined ? passer : assumed, team = nameOf(d, side ? game.away : game.home);
    const options = [...others, ["", "Another backup"]];
    return h("div.starter", null,
      open ? h("label", null, `${team} quarterback`, h("select", { onchange: e => choose(side, e.target.value === (usual || "") ? null : e.target.value) },
        options.map(([id, who]) => h("option", { value: id, selected: id === (passer || "") }, who + (assumed !== undefined && id === (usual || "") ? " (assumed)" : "")))))
        : h("p", null, h("b", null, `${team} quarterback: `), name || "a backup"),
      h("p.small", null, `${assumed !== undefined ? "Your choice" : "Assumed"}: ${pointsText(points)}`));
  };
  return h("div.starters", null, h("div.row", null, one(1), one(0)),
    h("p.small", null, "The points say how this quarterback compares with those behind the team's recent games. ",
      mine ? "The prediction above uses your choice until the game is over." : open && "The app assumes the first healthy one on the depth chart. Pick another if you know better."));
}

/** A game under way, or over before our own source has its result. */
function liveText(d, game, { score, over, live, text, at }) {
  const says = score && `${nameOf(d, game.away)} ${score[1]}, ${nameOf(d, game.home)} ${score[0]}`;
  if (over) return `Final score, from ESPN: ${says}${text === "final" ? "" : ` (${text.replace("final, ", "")})`}. It counts once ${SOURCES[league][0]} has it.`;
  return live ? `Live at ${clockText(at)}: ${says}, ${text}. The prediction and the chances are from before kickoff and don't follow the score.` : `ESPN at ${clockText(at)}: ${text}.`;
}
/** Where the live scores come from and when, under a list that has some. */
function liveNote(games) {
  const shown = games.map(liveOf).filter(Boolean), { live } = state[league], off = live?.failed && games.some(game => !game.final && started(game) && !liveOf(game)) && "Live scores aren't available right now. ";
  if (!shown.length) return off && h("p.small", null, off.trim());
  return h("p.small", null, off, `Scores marked live or from ESPN are from ${clockText(Math.max(...shown.map(entry => entry.at)))}, and are checked every five minutes while the app is open. They are only shown: the predictions are from before kickoff, and everything else waits for ${SOURCES[league][0]}'s results.`);
}

function lineText(d, game) {
  const [spread, total] = game.line;
  const side = spread === 0 ? "even" : `${nameOf(d, spread > 0 ? game.home : game.away)} by ${Math.abs(spread)}`;
  return `Betting line: ${side}${total === null ? "" : `, ${total} points in total`}.`;
}

// The game whose graphs are open in each league, until the app closes.
const picked = { nfl: null, college: null };
const pick = game => { picked[league] = game.game_id; draw(); document.getElementById("graphs")?.scrollIntoView({ block: "start", behavior: "instant" }); };

/** The week's games, one line for each team, the away team first. */
/** Whether the likelier team won a finished game. */
function wasRight(d, game) {
  const [home, away] = chancesOf(d, game), first = home >= away ? 0 : 1;
  return game.final[first] > game.final[1 - first];
}
const two = (a, b) => [h("div", null, a), h("div", null, b)];
const GAMES_CAPTION = "Predicted points and win chances. Tap a game for its graphs. Times are your phone's.";
const gamesHeads = (over, games = []) => ["Game", "Points", "Wins", ...(over ? [games.some(scored) ? "Score" : "Final"] : [])];
const anyScore = games => games.some(game => game.final || scored(game));

/** One game's row. A game from before this model's week has no prediction, so no graphs either. */
function gameRow(d, game, open, over, when = kickoffText(game)) {
  const teams = two(fullName(d, game.away), `${game.neutral ? "vs" : "at"} ${fullName(d, game.home)}`), chances = game.expected && chancesOf(d, game);
  const live = liveOf(game), score = game.final || live?.score;
  const about = h("div.small", null, [game.bowl, game.conferences?.join(" vs "), when].filter(Boolean).join(". "), live ? [". ", h("b", null, live.live ? "Live" : live.over ? "Final" : "ESPN"), live.over ? `, from ESPN${live.text === "final" ? "" : `, ${live.text.replace("final, ", "")}`}` : `: ${live.text}`] : !game.final && started(game) && ", under way or awaiting its score",
    game.final && chances && (wasRight(d, game) ? ". Likelier team won" : ". Likelier team didn't win"));
  const numbers = (away, home) => h("td.num", null, two(away, home)), final = over && (score ? numbers(String(score[1]), String(score[0])) : h("td"));
  if (!chances) {
    if (game.expected) about.append(" The win chances couldn't be worked out.");
    const points = game.expected ? [1, 0].map(i => fixed(game.expected[i], 1)) : ["\u2013", "\u2013"];
    return h("tr", null, h("td", null, teams, about), numbers(...points), numbers("\u2013", "\u2013"), final);
  }
  return h("tr.open-me" + (game === open ? ".chosen" : ""), { onclick: () => pick(game) },
    h("td", null, h("button", { "aria-label": `Graphs for ${matchup(d, game)}`, onclick: e => { e.stopPropagation(); pick(game); } }, teams), about),
    numbers(fixed(game.expected[1], 1), fixed(game.expected[0], 1)), numbers(percent(chances[1]), percent(chances[0])), final);
}
function gamesTable(d, games, open) {
  const over = anyScore(games);
  // Long ago, the date says more than the weekday.
  const when = game => (game.season && game.kickoff ? day(Date.parse(game.kickoff), { month: "short", day: "numeric" }) : undefined);
  return table(GAMES_CAPTION, gamesHeads(over, games), games.map(game => gameRow(d, game, open, over, when(game))));
}

/** The bowls and playoffs now: games to come by date, then this week's finished ones, latest first. */
function bowlSections(d, games, open) {
  const on = games.filter(scored), ahead = games.filter(game => !game.final && !scored(game) && !(game.season && started(game))), rows = [], { undecided } = d.postseason;
  const group = text => h("tr.group", null, h("th", { colspan: 3, scope: "colgroup" }, text));
  let last = null;
  for (const game of ahead) {
    const date = game.kickoff ? day(Date.parse(game.kickoff), { weekday: "long", month: "long", day: "numeric" }) : "Date to be decided";
    if (date !== last) rows.push(group(last = date));
    rows.push(gameRow(d, game, open, false, game.kickoff ? day(Date.parse(game.kickoff), { hour: "numeric", minute: "2-digit" }) : ""));
  }
  if (undecided.length && shows[league] !== "sec") rows.push(group("Teams to be decided"), ...undecided.map(({ round, games, kickoff }) => h("tr", null, h("td", { colspan: 3 },
    `${round}${games > 1 ? `, ${games} games` : ""}`, kickoff && h("div.small", null, day(kickoff, { month: "long", day: "numeric" }))))));
  const part = (name, list) => list.length > 0 && section(name, gamesTable(d, list, open));
  return [
    part(on.some(game => liveOf(game).live) ? "Under way" : "Just finished", on), liveNote(games),
    section("Games to come", rows.length ? table(GAMES_CAPTION, gamesHeads(false), rows) : h("p", null, shows[league] !== "all" ? "None of these are left to play."
      : games.some(game => !game.final && started(game)) ? "No later games are scheduled." : "The season is over.")),
    // Older games whose score never came aren't called finished.
    part("Awaiting results", games.filter(game => !game.final && !scored(game) && game.season && started(game))),
    part("Finished this week", games.filter(game => game.final).reverse()),
  ];
}

/** The NFL's playoff games by round. Games whose teams aren't known yet are counted, without a date: the schedule has none. */
function roundSections(d, view, open) {
  const over = anyScore(view.games), span = !view.games.length ? 1 : over ? 4 : 3, rows = [];
  // The rounds span a month, so a weekday alone doesn't say when.
  const when = game => (game.kickoff ? day(Date.parse(game.kickoff), { month: "short", day: "numeric", ...(view.season === d.season && { weekday: "short", hour: "numeric", minute: "2-digit" }) }) : "");
  for (const [week, name, missing] of view.rounds) {
    if (view.week === PLAYOFFS) rows.push(h("tr.group", null, h("th", { colspan: span, scope: "colgroup" }, name)));
    rows.push(...view.games.filter(game => game.week === week).map(game => gameRow(d, game, open, over, when(game))));
    if (missing) rows.push(h("tr", null, h("td", { colspan: span }, `${plural(missing, "game")}, teams to be decided`)));
  }
  const waiting = view.rounds.some(([, , missing]) => missing);
  return section("Playoff games", table(view.games.length ? GAMES_CAPTION : "The games to come.", view.games.length ? gamesHeads(over, view.games) : ["Game"], rows), liveNote(view.games),
    waiting && h("p.small", null, "Games appear here by themselves, with predictions and graphs, once the league's schedule has their teams."));
}

/** How the model did on every playoff game it was tested on: few, so a wide range. */
function playoffRecord(d) {
  const done = [...d.past.map(game => [game.season, game]), ...d.games.map(game => [d.season, game])].filter(([season, game]) => game.final && predicted(d, game) && game.week >= (d.rounds[season]?.[0][0] ?? Infinity));
  if (!done.length) return "";
  const n = done.length, right = done.filter(([, game]) => wasRight(d, game)).length, seasons = [...new Set(done.map(([season]) => season))].sort();
  const off = done.reduce((sum, [, game]) => sum + Math.abs(game.final[0] - game.expected[0]) + Math.abs(game.final[1] - game.expected[1]), 0) / (2 * n);
  // Wilson's 95% interval.
  const z = 1.96, share = right / n, middle = (share + z * z / (2 * n)) / (1 + z * z / n), half = z * Math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n);
  return section("The model in past playoffs", h("p", null, `On ${plural(n, "playoff game")} from the ${listed(seasons.map(String))} ${seasons.length > 1 ? "seasons" : "season"}, a team's score was off by ${fixed(off, 1)} points on average, and the likelier team won ${right} (${Math.round(100 * share)}%).`),
    h("p.small", null, `That is few games: the true share of winners could be anywhere from ${Math.round(100 * (middle - half))}% to ${Math.round(100 * (middle + half))}%.`));
}

/** This week's games or, when it has none, those of the next week that does. */
function weekShown(d) {
  const week = Math.min(...d.games.map(g => g.week).filter(w => w >= d.week));
  return { week, games: d.games.filter(g => g.week === week) };
}
// ---------------------------------------------------------------- choosing a week

/** The season and week looked at in each league, until the app closes. Null is now. */
const chosen = { nfl: null, college: null };
/** Which bowls are shown: all, those with an SEC team, or the playoff. */
const shows = { nfl: "all", college: "all" };
const SHOWS = { all: "All", sec: "SEC", playoff: "Playoff" };

/** In the selector, the NFL's playoff rounds together. */
const PLAYOFFS = 100;
/** A season's playoff rounds: [week, name, games without teams yet]. Seasons gone by only have what was played. */
const roundsOf = (d, season) => (d.rounds?.[season] || []).filter(([week]) => season === d.season || d.past.some(game => game.season === season && game.week === week));
/** Whether the regular season is over, also while the first round is still to be announced. */
const inPlayoffs = d => !!d.rounds && (d.week >= d.rounds[d.season][0][0] || !!d.waiting || !!d.over);

/** A week's name with its season. A season's last games are in the next January, so a date there has its own year. */
const inSeason = (week, season) => (/ \d{4}$/.test(week) ? `${week} (${season} season)` : /^(Week|Bowls,) /.test(week) ? `${week}, ${season}` : `${week}, ${season} season`);

/** What the Score Predictor shows. In the bowls, week 0 is "now": every game to come, and this week's results. */
function viewOf(d) {
  const all = [...d.past, ...d.games.map(game => ({ game, season: d.season, week: game.week }))], of = item => item.game || item;
  const now = { season: d.season, week: d.postseason ? 0 : inPlayoffs(d) ? PLAYOFFS : d.games.length ? weekShown(d).week : d.week };
  const { season, week } = chosen[league] || now, ofSeason = all.filter(item => item.season === season);
  const rounds = roundsOf(d, season), opening = rounds[0]?.[0] ?? Infinity;
  const label = number => {
    if (number === PLAYOFFS) return "Playoffs";
    if (number >= opening) return rounds.find(([each]) => each === number)?.[1] || d.week_names[number];
    const games = ofSeason.filter(item => item.week === number).map(of), days = games.filter(game => game.bowl && game.kickoff).map(game => Date.parse(game.kickoff));
    if (!days.length) return (season === d.season && d.week_names[number]) || d.past_weeks.find(([s, w]) => s === season && w === number)?.[2] || `Week ${number}`;
    const [first, last] = [Math.min(...days), Math.max(...days)].map(at => day(at, { month: "short", day: "numeric" })), [month, date] = last.split(" ");
    const year = day(Math.max(...days), { year: "numeric" });
    return `Bowls, ${first === last ? first : `${first} to ${first.startsWith(month) ? date : last}`}${year === String(season) ? "" : `, ${year}`}`;
  };
  const weeks = [...new Set([...ofSeason.map(item => item.week), ...(season === d.season && now.week ? [now.week] : []), ...(rounds.length ? [PLAYOFFS] : []), ...rounds.map(([number]) => number)])]
    // All rounds together come before the first of them.
    .sort((a, b) => (a === PLAYOFFS ? opening - .5 : a) - (b === PLAYOFFS ? opening - .5 : b)).map(number => [number, label(number) + (season === d.season && number === now.week ? " (now)" : "")]);
  if (season === d.season && d.postseason) weeks.unshift([0, "Now: all to come"]);
  const isNow = season === d.season && week === now.week;
  const late = d.past.filter(game => game.season === d.season && !game.final && game.bowl);
  const games = week === 0 ? [...late, ...d.games] : ofSeason.filter(item => (week === PLAYOFFS ? item.week >= opening : item.week === week)).map(of);
  return {
    season, week, now, isNow, weeks, games, rounds: rounds.filter(([number]) => week === PLAYOFFS || week === number), playoffs: week >= opening, seasons: [...new Set(all.map(item => item.season))].sort((a, b) => b - a),
    label: week === 0 ? "Bowls and Playoffs" : label(week), bowls: games.some(game => game.bowl), tested: games.some(game => game.seen),
  };
}

function weekSelector(d, view) {
  const go = (season, week) => { chosen[league] = season === view.now.season && week === view.now.week ? null : { season, week }; picked[league] = null; draw(); };
  const last = season => (roundsOf(d, season).length ? PLAYOFFS : Math.max(...d.past.filter(game => game.season === season).map(game => game.week)));
  return h("div.choices.week", null, h("div.row", null,
    select("Season", view.season, view.seasons.map(season => [season, String(season)]), season => (season === d.season ? go(season, view.now.week) : go(season, last(season)))),
    select("Week", view.week, view.weeks, week => go(view.season, week))),
  view.bowls && league === "college" && h("div.chips", { role: "group", "aria-label": "Which games" }, Object.entries(SHOWS).map(([key, text]) =>
    h("button", { "aria-pressed": String(shows.college === key), onclick: () => { shows.college = key; draw(); } }, text))));
}

/** How the chosen week's predictions did, beside the season's. */
function weekSummary(d, view) {
  const season = [...d.past.filter(game => game.season === view.season), ...(view.season === d.season ? d.games : [])];
  const sum = games => {
    const done = games.filter(game => game.final && predicted(d, game));
    if (!done.length) return null;
    const off = done.reduce((total, game) => total + Math.abs(game.final[0] - game.expected[0]) + Math.abs(game.final[1] - game.expected[1]), 0) / (2 * done.length);
    const right = done.filter(game => wasRight(d, game)).length;
    return [String(done.length), fixed(off, 1), done.length > 1 ? `${right} (${Math.round(100 * right / done.length)}%)` : String(right)];
  };
  const week = sum(view.games), whole = sum(season);
  if (!week) return "";
  return section("How it did", table("The predictions against the actual scores.", ["", view.week === 0 ? "This week" : view.label, view.season === d.season ? "Season so far" : "Whole season"],
    ["Games", "Points off per team, on average", "Likelier team won"].map((name, i) => [name, week[i], whole[i]])));
}

const noGames = (d, week) => week !== d.week && h("p.note", null, `There are no ${league === "nfl" ? "NFL" : "SEC"} games in ${d.week_names[d.week] || `Week ${d.week}`}, so this is the next week with some.`);

/** The recommended picks for the first week that can still be played, with their score distributions. */
function picksSection(d, plan) {
  const now = plan?.season?.weeks[0] || plan?.goal?.weeks[0];
  if (!now) return "";
  const seen = new Set();
  return section("Recommended picks in detail", now.picks.map(pick => {
    const game = d.games.find(g => g.game_id === pick.game_id);
    if (!game || seen.has(game.game_id)) return "";
    seen.add(game.game_id);
    return [h("h3", null, `${fullName(d, pick.team_id)}, ${d.week_names[now.week]}`), detail(d, game)];
  }));
}

function planTable(d, plan, caption) {
  const rows = [];
  for (const week of plan.weeks) {
    week.picks.forEach((pick, i) => rows.push([
      i ? "" : String(week.week), fullName(d, pick.team_id),
      `${pick.location === "Home" ? "" : pick.location === "Away" ? "@ " : "vs "}${pick.opponent}`,
      percent(pick.win_probability), i === week.picks.length - 1 ? percent(week.cumulative_survival) : "",
    ]));
  }
  return table(caption, ["Wk", "Pick", "Against", "Wins", "Alive"], rows, { words: [1, 2] });
}

function select(label, value, options, onchange) {
  return h("label", null, label, h("select", { onchange: e => onchange(+e.target.value) },
    options.map(([v, text]) => h("option", { value: v, selected: v === value }, text))));
}

function planSection(d, choice, plan) {
  const week = w => d.week_names[w] || `Week ${w}`;
  if (!choice.weeks.length) {
    return section("Pick'em plan", h("p", null, `Your pick'em season ended with ${week(choice.rules.last_week)}. `,
      d.postseason ? ["Predictions carry on for the ", h("button.link", { onclick: () => show("scores") }, "bowls and playoffs"), "."] : "Predictions carry on in the Score Predictor."),
      settings(d, choice));
  }
  const { rules } = choice, picks = (a, b) => { let n = 0; for (let w = a; w <= b; w++) n += rules.double_weeks.includes(w) ? 2 : 1; return n; };
  const expected = picks(rules.first_week, choice.from - 1);
  const byName = [...d.teams].sort((a, b) => a.name.localeCompare(b.name));
  const chips = h("div.chips", null, byName.map(t => h("button.used", {
    "aria-pressed": String(choice.used.includes(t.id)), "aria-label": `${t.name} used`,
    onclick: () => change({ used: choice.used.includes(t.id) ? choice.used.filter(id => id !== t.id) : [...choice.used, t.id] }),
  }, t.short)));
  const whole = plan.season, goal = plan.goal;
  return section("Pick'em plan",
    h("div.choices", null,
      h("div.row", null,
        select("Plan from", choice.from, choice.weeks.map(w => [w, week(w)]), from => change({ from })),
        select("Goal week", choice.goal, choice.weeks.filter(w => w >= choice.from).map(w => [w, week(w)]), g => change({ goal: g }))),
      rules.once_only && h("details", { open: planSection.open, ontoggle: e => { planSection.open = e.target.open; } },
        h("summary", null, `Teams already used: ${choice.used.length ? choice.used.map(id => nameOf(d, id)).join(", ") : "none"}`), chips),
      rules.once_only && choice.used.length > 0 && choice.used.length !== expected
        && h("p.small", null, `By ${week(choice.from)} your rules imply ${plural(expected, "used team")}; you've marked ${choice.used.length}.`)),
    whole ? [
      prose("p", `Playing every week to ${week(rules.last_week)}, the best plan survives with probability ${percent(whole.survival, 1)}:`),
      planTable(d, whole, `Best plan to ${week(rules.last_week)}. “Alive” is the chance of getting that far.`),
    ] : h("p.note", null, "No complete plan is left: some week doesn't have enough unused teams still to play."),
    goal && choice.goal < rules.last_week && [
      prose("p", `Looking only as far as ${week(choice.goal)}, it is ${percent(goal.survival, 1)}:`),
      planTable(d, goal, `Best plan to ${week(choice.goal)}.`),
    ],
    settings(d, choice));
}

function settings(d, choice) {
  const { rules } = choice, weeks = Array.from({ length: d.last_plan_week }, (_, i) => [i + 1, d.week_names[i + 1] || `Week ${i + 1}`]);
  const set = part => {
    const next = { ...rules, ...part };
    if (next.first_week > next.last_week) next.last_week = next.first_week;
    next.double_weeks = next.double_weeks.filter(w => w >= next.first_week && w <= next.last_week);
    change({ rules: next });
  };
  return h("details", { open: settings.open, ontoggle: e => { settings.open = e.target.open; } },
    h("summary", null, `${LEAGUES[league]} pick'em settings`),
    h("div.choices", null,
      h("div.row", null, select("First week", rules.first_week, weeks, w => set({ first_week: w })), select("Last week", rules.last_week, weeks, w => set({ last_week: w }))),
      h("div.label", null, "Weeks with two picks"),
      h("div.chips", null, weeks.filter(([w]) => w >= rules.first_week && w <= rules.last_week).map(([w]) => h("button", {
        "aria-pressed": String(rules.double_weeks.includes(w)), "aria-label": `Week ${w}`,
        onclick: () => set({ double_weeks: rules.double_weeks.includes(w) ? rules.double_weeks.filter(x => x !== w) : [...rules.double_weeks, w].sort((a, b) => a - b) }),
      }, String(w)))),
      h("label.check", null, h("input", { type: "checkbox", checked: rules.once_only, onchange: e => set({ once_only: e.target.checked }) }), "Each team only once a season"),
      choice.ownRules && h("button.button", { onclick: () => change({ rules: null }) }, "Back to the defaults")));
}

function accuracySection(d) {
  const [model, ...others] = d.accuracy, base = others.at(-1), line = others.find(a => a.Prediction === "Betting line"), gain = 1 - model.MAE / base.MAE;
  return section("How good is it?",
    prose("p", `In ${plural(model.Games, "past game")} predicted only from earlier ones, a team's score was off by ${model.MAE.toFixed(2)} points on average, `
      + `${gain >= 0 ? `${percent(gain)} less` : `${percent(-gain)} more`} than guessing the league average. `
      + (line ? `The betting line's error was ${line.MAE.toFixed(2)}. ` : "")
      + (d.range_held ? `The 80% ranges held the real score ${percent(d.range_held)} of the time.` : "")),
    table("Error on past games, in points per team. Lower is better, except for R\u00b2.", ["Prediction", "MAE", "RMSE", "R\u00b2"],
      d.accuracy.map(a => [a.Prediction, fixed(a.MAE, 2), fixed(a.RMSE, 2), fixed(a["R\u00b2"], 3)])),
    d.by_season && table("Average error (MAE) season by season." + (JSON.stringify(d.used) === JSON.stringify(d.defaults) ? " The default settings were chosen on 2023 to 2025." : ""),
      ["Season", "Model", "Line", "Average", "Games"],
      d.by_season.map(s => [s.Season, fixed(s["This model"], 2), fixed(s["Betting line"], 2), fixed(s["League average"], 2), String(s.Games)])),
    d.calibration && reliabilityFigure(d.calibration),
    prose("p", "Every past week was predicted by a forest grown only from the games before it, so none of these games was known in advance."),
    league === "nfl" && !d.old_method && prose("p", "These errors may still flatter the model a little. The way quarterbacks count was picked after an earlier design had failed on the 2024 to 2026 seasons, so it wasn't tested on games nobody had looked at."),
    prose("p", `With $n = ${d.errors.length}$ past games, a chance near 50% could be off by about ${Math.round(100 / Math.sqrt(d.errors.length) * 1.96 / 2)} points either way from the sample size alone.`));
}

function methodSection(d) {
  // The method below is this version's, not that of a model trained before it.
  if (d.old_method) return section("Method", prose("p", "The model in use was trained by an earlier version of the app. Its method is described here once you train again."));
  const m = d.model, sum = "\\sum_{i=1}^{n}";
  const nfl = [
    prose("p", `Each team's score is predicted by a random forest: the average of $B = ${m.trees}$ decision trees, each grown on a random sample of past scores, with $k = ${d.importance.length}$ inputs $x$. Every split looks at ${m.looksAt} random inputs and every leaf keeps at least ${m.minLeaf} scores:`),
    math("\\hat{s} = \\frac{1}{B} \\sum_{b=1}^{B} T_b(x)", true),
    prose("p", `The average score learned from was ${m.average_points.toFixed(1)}. Form is each team's last ${m.history_games} games, where a game counts half as much as one ${m.half_life_games} games later:`),
    math(`w_g = 2^{-g/${m.half_life_games}}`, true),
    prose("p", "The forest doesn't know when another quarterback starts, so that is added afterwards. Each passer's rating $r$ is the points his pass plays added to the expected score, per play, in his own games before this one. A game counts half as much as one 16 games later, and 150 average backup plays are mixed in, so that a few good games don't count for much. With $q$ the assumed starter and $\\bar{r}$ the ratings behind the team's recent form, weighted the same way, the team gets"),
    math("0.52 \\cdot 35 \\cdot (r_q - \\bar{r})", true),
    prose("p", "more points: 35 pass plays a game, of which scores have followed about half. Starters come from nflverse's depth charts, as they stood three hours before kickoff since 2025 and by week before that, and from each week's final injury report, whose time isn't on file. Rankings use each team's usual starter."),
  ];
  const college = [
    prose("p", `Each team's score is predicted by a random forest: the average of $B = ${m.trees}$ decision trees, each grown on a random sample of past games, with $k = ${d.importance.length}$ inputs $x$. Most describe both teams' last ${m.lookback_games} games. Every split looks at ${m.looksAt} random inputs and every leaf keeps at least ${m.minLeaf} scores:`),
    math("\\hat{s} = \\frac{1}{B} \\sum_{b=1}^{B} T_b(x)", true),
    prose("p", "It learns from the games of every top-division team. Two inputs are the points each team would be expected to score, from past scores alone, after allowing for the opponents. For team $i$ against $j$, with home advantage $h$, they are fitted before every week as"),
    math("r_{ij} = \\mu + h + a_i + d_j", true),
    prose("p", "where $a_i$ is the attack of one team and $d_j$ the defence of the other. A score counts half as much as one 10 weeks later. At a neutral site both teams count as playing away. The errors behind the win chances come from all tested games; the accuracy above is for SEC games and bowls."),
  ];
  return section("Method", league === "nfl" ? nfl : college,
    prose("p", `It learned from ${plural(m.scores, "team score")}, ${m.from} to ${m.to}. The win chance replays every past error pair $(e^h_i, e^a_i)$ on this game, sharing equal scores:`),
    math(`P(\\text{home}) = \\frac{1}{n} ${sum} \\left( \\mathbf{1}[h_i > a_i] + \\tfrac{1}{2}\\,\\mathbf{1}[h_i = a_i] \\right)`, true),
    math("h_i = \\operatorname{round}(\\hat{s}_h + e^h_i), \\quad a_i = \\operatorname{round}(\\hat{s}_a + e^a_i)", true),
    table(league === "nfl" ? "What moves a prediction: points added when an input rises from half a typical change below its average to half above, and its share of the forest's splits." : "How much each input matters to the forest (shares of 1).",
      league === "nfl" ? ["Input", "Points", "Share"] : ["Input", "Share"],
      d.importance.map(({ input, points, share }) => league === "nfl" ? [input, fixed(points, 2), fixed(share, 3)] : [input, fixed(share, 3)])));
}

function planMethod(plan) {
  return section("Method",
    prose("p", "A plan's survival is the product of its picks' chances, and the best plan is the exact maximum over every allowed assignment of teams to weeks:"),
    math("\\max_{\\text{picks}} \\; \\prod_{w} \\prod_{t \\in \\text{picks}_w} p_{t,w}", true),
    prose("p", "This treats games as independent. The win chances are the Score Predictor's."),
    plan && h("p.small", null, `Both plans and their win chances took ${plan.ms.toFixed(1)} ms on this phone.`));
}

function scheduleSection(d) {
  const week = d.schedule_week ?? d.week;
  return section(d.postseason ? "Bowl and playoff games" : `Games in ${d.week_names[week]}`, !d.postseason && noGames(d, week), table("The schedule. Predictions appear here after training. Times are your phone's.", ["Game", "Kickoff"],
    d.schedule.map(g => [`${g.away} ${g.neutral ? "vs" : "@"} ${g.home}`, d.postseason && g.kickoff ? day(Date.parse(g.kickoff), { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : kickoffText(g)])));
}

const teamName = (d, id) => d.teams.find(t => t.id === id).name;

/** The week a past prediction is for, as the abstract says it. */
function testedWeek(d, view) {
  const week = view.label.replace(/^Bowls, /, "");
  if (view.week === PLAYOFFS) return `the ${view.season} season`;
  if (view.season === d.season) return view.playoffs ? `the ${week}` : week;
  return view.playoffs ? `the ${week} of the ${view.season} season` : / \d{4}$/.test(week) ? `${week}, in the ${view.season} season` : `${week}, ${view.season}`;
}

function abstract(d, view) {
  const sure = view.games.filter(game => predicted(d, game)).map(g => {
    const [home, away] = chancesOf(d, g), first = home >= away;
    return { game: g, p: Math.max(home, away), team: first ? g.home : g.away, other: first ? g.away : g.home };
  }).sort((a, b) => b.p - a.p);
  if (!sure.length) return "";
  const over = sure.filter(({ game }) => game.final), ahead = sure.filter(({ game }) => !started(game)), last = ahead.at(-1), n = sure.length;
  const right = over.filter(({ game }) => wasRight(d, game)).length, kind = view.bowls ? "bowl and playoff game" : view.playoffs ? "NFL playoff game" : league === "nfl" ? "NFL game" : "SEC game";
  return h("div.abstract", null, h("b", null, "Abstract"), view.week === 0 ? `We predict ${plural(n, kind)} from every conference.`
    : view.tested && !ahead.length ? `We test the model on ${plural(n, kind)} from ${testedWeek(d, view)}, ${n > 1 ? "each " : ""}predicted only from earlier games.` : `We predict ${plural(n, kind)}${view.week === PLAYOFFS ? "" : ` in the ${view.label}`.replace("the Week", "Week")}.`,
    over.length > 0 && (n === 1 ? ` The likelier team ${right ? "won" : "didn't win"}.` : ` ${over.length === n ? "All" : over.length} ${over.length === 1 ? "is" : "are"} finished, and the likelier team won ${right || "none"}.`),
    ahead.length > 0 && ` The surest winner ${ahead.length < n ? "still to play " : ""}is ${fullName(d, ahead[0].team)} over ${fullName(d, ahead[0].other)} (${percent(ahead[0].p)})`
      + (ahead.length > 1 ? `; the closest game is ${fullName(d, last.team)} against ${fullName(d, last.other)} (${percent(last.p)}).` : "."));
}

const title = (text, d) => h("header", null, h("h1", null, text), h("p", null, "StockPig"), h("p.small", null, day(Date.now(), { dateStyle: "long" })), pages(), freshness(league));

/** The first page: a week's games, one game's graphs, and how good the predictions are. */
function scoresPage(d) {
  const name = bowls => `${league === "nfl" ? "NFL" : bowls ? "College Football" : "SEC Football"} Score Predictor`;
  if (!d.record) return [title(`${name(d.postseason)}, ${inSeason(d.postseason ? "Bowls and Playoffs" : d.week_names[d.schedule_week ?? d.week], d.season)}`), modelLine(d), scheduleSection(d)];
  const view = viewOf(d), some = view.bowls && league === "college" ? shows.college : "all", games = view.games.filter(game => some === "all" || game[some]);
  const can = games.filter(game => predicted(d, game)), listed = view.week === 0 ? [...can.filter(g => !g.final), ...can.filter(g => g.final)] : can;
  const open = listed.find(g => g.game_id === picked[league]) || listed.find(g => liveOf(g)?.live) || listed.find(g => !started(g)) || listed[0];
  const missing = games.some(game => !game.expected);
  return [
    title(`${name(view.bowls)}, ${inSeason(view.label, view.season)}`), part("The abstract", () => abstract(d, view)), weekSelector(d, view), part("The model's details", () => modelLine(d)),
    view.isNow && d.waiting && h("p.note", null, `${d.week_names[d.week]} is over, and the ${d.waiting} matchups aren't out yet. They appear here by themselves once the league's schedule has them.`),
    view.isNow && d.over && h("p.note", null, "The season is over."),
    view.tested && h("p.small", null, `Each past week was predicted by a forest that had seen only earlier games, with the settings the model was trained with: ${d.used_text}.`,
      Object.keys(d.used).some(key => d.used[key] !== d.settings[key]) && " The settings saved since then aren't in use until you train."),
    missing && h("p.small", null, can.length ? "A dash means there is no stored prediction for the game." : "The app has no stored predictions for this week. Training works out the past weeks it can: each needs enough games before it."),
    part("The games", () => view.week === 0 ? bowlSections(d, games, open) : view.playoffs ? roundSections(d, view, open) : section(view.isNow ? "This week's games" : "Games", games.length ? [view.isNow && noGames(d, view.week), gamesTable(d, games, open), liveNote(games)] : h("p", null, view.isNow ? "No more games are listed this season." : "No games are listed."))),
    part("How the predictions did", () => weekSummary(d, view)), view.playoffs && part("The past playoffs", () => playoffRecord(d)),
    open && h("div", { id: "graphs" }, section("Point distributions",
      h("div.choices", null, select("Game", listed.indexOf(open), listed.map((g, i) => [i, `${fullName(d, g.away)} ${g.neutral ? "vs" : "at"} ${fullName(d, g.home)}`]), i => { picked[league] = listed[i].game_id; draw(); })),
      part("This game's graphs", () => detail(d, open)))),
    part("The model's accuracy", () => accuracySection(d)), part("The method", () => methodSection(d)),
  ].flat().filter(Boolean);
}

/** The survival report, as a list of parts. */
function report(d) {
  const name = `${league === "nfl" ? "NFL" : "SEC Football"} Survival Report for ${inSeason(d.week_names[d.week], d.season)}`;
  if (!d.record) return [title(name), modelLine(d)];
  const choice = loadChoice(league);
  let plan = null, problem = null;
  try { plan = choice.weeks.length ? makePlan(d, choice) : null; } catch (error) { problem = error; }
  const now = plan?.season?.weeks[0], week = w => d.week_names[w] || `Week ${w}`;
  return [
    title(name),
    now && h("div.abstract", null, h("b", null, "Abstract"), `For the pick'em, take ${listed(now.picks.map(p => fullName(d, p.team_id)))} in ${week(now.week)}: the best plan survives to ${week(choice.rules.last_week)} with probability ${percent(plan.season.survival, 1)}.`),
    part("The model's details", () => modelLine(d)),
    problem ? [failed("The pick'em plan", problem), part("The pick'em settings", () => settings(d, choice))] : part("The pick'em plan", () => planSection(d, choice, plan)),
    part("The picks in detail", () => picksSection(d, plan)), part("The method", () => planMethod(plan)),
  ].flat().filter(Boolean);
}

// ---------------------------------------------------------------- team rankings

// What to compare with, by name: groups have some of them in common.
const compare = { nfl: null, college: null }, order = { nfl: 0, college: 0 };
const ORDERS = ["Model rank", "Actual rank", "Biggest disagreement", "Team"];
const move = places => places === null ? "" : places === 0 ? "same" : `${places > 0 ? "\u25b2" : "\u25bc"} ${Math.abs(places)}`;
const plainly = r => (r >= .9 ? "almost the same order" : r >= .7 ? "a similar order" : r >= .4 ? "a loosely similar order" : r > -.4 ? "little in common" : "close to opposite orders");

/** The college teams to rank: the person's choice, the SEC at first and wherever that isn't possible. */
const ALL = "all";
function groupOf(d) {
  const saved = localStorage.getItem("college-group");
  return (d.groups || []).some(([name]) => name === saved) ? saved : "SEC";
}
const groupName = group => (group === ALL ? "top-division" : group);
/** Another group's ranking, or null while it is worked out. `updating`: it is from before the newest results. Nothing is worked out before it is shown. */
function rankingOf(d, group) {
  if (league === "nfl" || group === "SEC") return d.rankings;
  const draws = made => { d.ranked[group] = made; if (reports.college === d && league === "college" && view === "rankings" && !inSettings && groupOf(d) === group) draw(); };
  if (!(group in d.ranked)) {
    d.ranked[group] = null;
    ask("groupRanking", ["college", group]).then(draws, error => draws({ problem: error.message }));
  }
  const before = !d.ranked[group] && d.ranked_before?.[group];
  return before?.rows ? { ...before, updating: true } : d.ranked[group];
}
function groupSelector(d, group) {
  if (league === "nfl" || !d.groups) return false;
  const names = d.groups.map(([name]) => name);
  return h("div.choices", null, select("Teams", names.indexOf(group), d.groups.map(([name, n], i) => [i, `${name === ALL ? "All top-division teams" : name} (${n})`]), i => {
    localStorage.setItem("college-group", names[i]); openTeam = null; finder.text = ""; draw();
  }), names.length < 3 && h("p.small", null, "The other conferences are listed once the phone has checked for results online. ", h("button.link", { onclick: () => openSettings("college") }, "Refresh in Settings")));
}
const SCAN = 25;
/** Finding a team in a long table hides the other rows, without drawing the page again. */
const finder = { text: "", rows: [] };
function findTeams() {
  const wanted = finder.text.trim().toLowerCase();
  let found = 0;
  for (const { row, words } of finder.rows) {
    row.hidden = !!wanted && !words?.includes(wanted);
    if (!row.hidden && words) found++;
  }
  if (finder.none) finder.none.hidden = found > 0;
}

function rankingsPage(d) {
  const group = league === "nfl" ? "NFL" : groupOf(d), all = group === ALL, heading = `${all ? "College" : group} Team Rankings`;
  if (!d.record) return [title(heading), modelLine(d)];
  const week = d.week_names[d.week], found = rankingOf(d, group);
  if (!found?.rows) return [title(`${heading} entering ${inSeason(week, d.season)}`), modelLine(d), groupSelector(d, group),
    found ? h("p.note", null, `These teams couldn't be ranked: ${found.problem} `, h("button.link", { onclick: () => { delete d.ranked[group]; draw(); } }, "Try again"))
      : h("p", { role: "status" }, "Predicting every pairing\u2026")];
  const { rows, yardsticks, columns, notes } = found, teams = `${rows.length} ${league === "nfl" ? "NFL" : groupName(group)} teams`, long = rows.length > 2 * SCAN;
  const nameIn = team => found.names?.[team].name || teamName(d, team), conference = team => all && (found.names[team].conference === "FBS Independents" ? "Independent" : found.names[team].conference);
  const chosen = Math.max(0, yardsticks.findIndex(y => y.name === compare[league])), yardstick = yardsticks[chosen], first = Object.keys(columns)[0];
  const teamRows = rows.map(row => {
    const actual = yardstick.places[row.team];
    return { ...row, name: nameIn(row.team), actual, difference: actual === null ? null : actual - row.rank };
  });
  const last = x => x === null ? Infinity : x, size = row => row.difference === null ? -1 : Math.abs(row.difference);
  const byName = (a, b) => a.name < b.name ? -1 : 1, minus = (a, b) => a === b ? 0 : a - b;
  const sorts = [
    (a, b) => a.rank - b.rank || byName(a, b), (a, b) => minus(last(a.actual), last(b.actual)) || a.rank - b.rank,
    (a, b) => size(b) - size(a) || a.rank - b.rank, byName,
  ];
  const far = [...teamRows].sort(sorts[2])[0], top = [...teamRows].sort(sorts[0])[0], r = yardstick.agreement, both = teamRows.filter(row => row.actual !== null).length;
  const said = r === null ? (both ? `The ${yardstick.where} place too few of these teams apart to compare with.` : `There is nothing to compare with yet: no ${yardstick.where} for this week.`)
    : `The rank correlation with the ${yardstick.where}${both < rows.length ? `, over the ${both} teams in both,` : ""} is ${fixed(r, 2)}, ${plainly(r)}.`
      + (far.difference ? ` The biggest disagreement is ${far.name}, ${plural(Math.abs(far.difference), "place")} ${far.difference > 0 ? "higher" : "lower"} in the model.` : "");
  const body = [], words = new Map();
  for (const [i, row] of teamRows.sort(sorts[order[league]]).entries()) {
    if (long && i % SCAN === 0) body.push(h("tr.group", null, h("th", { colspan: 6, scope: "colgroup" }, `${i + 1} to ${Math.min(i + SCAN, rows.length)}`)));
    const open = openTeam === row.team, toggle = () => { openTeam = open ? null : row.team; draw(); };
    body.push(h("tr.open-me", { onclick: toggle },
      h("td.num", null, String(row.rank)),
      h("td", null, h("button", { "aria-expanded": String(open), onclick: e => { e.stopPropagation(); toggle(); } }, league === "nfl" ? row.name.split(" ").at(-1) : row.name), conference(row.team) && h("div.small", null, conference(row.team))),
      h("td.num", null, signed(row.margin)), h("td.num", null, yardstick.shown[row.team]), h("td.num", null, move(row.difference)), h("td.num", null, columns[first][row.team])));
    words.set(body.at(-1), `${row.name} ${conference(row.team) || ""}`.toLowerCase());
    if (open) { body.push(teamDetail(d, found, nameIn, row)); words.set(body.at(-1), words.get(body.at(-2))); }
  }
  finder.rows = long ? body.map(row => ({ row, words: words.get(row) })) : [];
  finder.none = long && h("p", { role: "status" }, "No team or conference by that name.");
  findTeams();
  return [
    title(`${heading} entering ${inSeason(week, d.season)}`),
    h("div.abstract", null, h("b", null, "Abstract"), `We rank the ${teams} by the scores our model predicts between them, using only games before ${week}. The top team is ${top.name}. ${said}`),
    modelLine(d), groupSelector(d, group), found.updating && h("p.note", { role: "status" }, "Updating this ranking with the newest results\u2026"),
    section("The model beside the actual ranking",
      h("div.choices", null, h("div.row", null,
        select("Compare with", chosen, yardsticks.map((y, i) => [i, y.name]), i => { compare[league] = yardsticks[i].name; draw(); }),
        select("Sort by", order[league], ORDERS.map((name, i) => [i, name]), i => { order[league] = i; draw(); })),
        long && h("label", null, "Find a team or conference", h("input", { id: "find-team", type: "search", value: finder.text, autocomplete: "off", oninput: e => { finder.text = e.target.value; findTeams(); } }))),
      finder.none,
      table(`The model's order beside the ${yardstick.where}. Net is the average predicted points scored minus allowed against every other team. \u25b2 means the model ranks the team higher. ${league === "nfl" ? "" : `The record is in ${all ? "all" : group} games. `}Tap a team for the numbers behind it.`,
        ["Model", "Team", "Net", "Actual", "Diff.", "Record"], body, { words: [1], numbers: [0], tight: true }),
      h("p", null, said, r !== null && " 1 would be the same order, 0 no relation and \u22121 the reverse."),
      h("p.small", null, yardstick.note, notes.map(note => " " + note))),
    found.errors && groupAccuracy(found.errors, group),
    section("Method",
      prose("p", `The trained score model predicts every pairing of the ${teams} twice, once at each team's home, from both teams' numbers entering the week. With $\\hat{s}_{ij}$ the points team $i$ is predicted to score on team $j$, averaged over the two venues:`),
      math(`O_i = \\frac{1}{${rows.length - 1}} \\sum_{j \\ne i} \\hat{s}_{ij}, \\quad D_i = \\frac{1}{${rows.length - 1}} \\sum_{j \\ne i} \\hat{s}_{ji}`, true),
      math("M_i = O_i - D_i", true),
      prose("p", "The offence rank orders $O_i$ from the highest, the defence rank $D_i$ from the lowest, and the model rank $M_i$ from the highest. "
        + (league === "nfl" ? "Recent games count most in the team numbers, so a team can rank well above a record it earned early in the season."
          : "The team numbers aren't adjusted for the strength of past opponents, so a team with an easy recent schedule can rank too high."))),
  ];
}

const signed = (x, digits = 1) => (x > 0 ? "+" : "") + fixed(x, digits);

/** How well games outside the SEC are predicted too, from the tested weeks. */
function groupAccuracy(errors, group) {
  const of = name => errors.find(row => row[0] === name), [, games, off] = of(group), sec = of("SEC");
  if (!games || !sec?.[1]) return false;
  const apart = off - sec[2], against = Math.abs(apart) < .05 ? "the same as" : `${fixed(Math.abs(apart), 1)} points ${apart > 0 ? "more" : "less"} than`;
  return section("How well these teams are predicted",
    h("p", null, `In ${plural(games, "tested game")} of ${group === ALL ? "top-division" : group} teams, a team's score was off by ${fixed(off, 1)} points on average. That is ${against} in the ${plural(sec[1], "game")} of SEC teams.`),
    table("Error on past games by conference, in points per team. Lower is better. Conferences have this season's teams, and a game between two of them counts for both.",
      ["Conference", "Games", "Off by"], [...errors].sort((a, b) => (a[0] === ALL ? -1 : b[0] === ALL ? 1 : (a[2] ?? Infinity) - (b[2] ?? Infinity))).map(([name, n, miss]) => [name === ALL ? "All top-division teams" : name, n.toLocaleString("en-US"), miss === null ? "\u2013" : fixed(miss, 1)])),
    h("p.small", null, "Every past week was predicted by a forest grown only from the games before it. Small differences between conferences can be chance."));
}

function teamDetail(d, { columns, counts, rows }, nameIn, row) {
  const of = rows.length;
  const small = (heads, body) => h("div.scroll", null, h("table", null,
    h("thead", null, h("tr", null, heads.map((x, i) => h(i ? "th.num" : "th", null, x)))),
    h("tbody", null, body.map(cells => h("tr", null, cells.map((x, i) => h(i ? "td.num" : "td", null, x)))))));
  return h("tr.detail", null, h("td", { colspan: 6 },
    h("p", null, `Predicted to score ${fixed(row.scored, 1)} (offence rank ${row.offence_rank}), allow ${fixed(row.allowed, 1)} (defence rank ${row.defence_rank}) and beat ${row.beats} of ${of - 1} opponents. `
      + Object.entries(columns).map(([name, values]) => `${name}: ${values[row.team]}`).join("; ") + "."),
    h("details", null, h("summary", null, "Predicted score against each opponent"),
      small(["Opponent, in the model's order", "Scores", "Allows"], [...rows].filter(other => other.team !== row.team).sort((a, b) => a.rank - b.rank)
        .map(other => [`${other.rank}. ${nameIn(other.team)}`, ...row.against[other.team].map(x => fixed(x, 1))])),
      h("p.small", null, "The average of a game at each team's home.")),
    h("details", null, h("summary", null, "The numbers the model reads"),
      small(["Input", "Value", "Rank", "Pct."], [...Object.keys(counts.offence), ...Object.keys(counts.defence)].map(name => {
        const { value, rank, percentile } = row.inputs[name];
        return [d.labels[name], fixed(value, Math.abs(value) >= 10 ? 1 : 3), String(rank), fixed(percentile, 0)];
      })),
      h("p.small", null, `Rank and percentile are among the ${of} teams; 100 is best. They explain the predictions but don't set the rank.`))));
}

// ---------------------------------------------------------------- drawing

const APPEARANCES = [["phone", "Match phone"], ["light", "Light"], ["dark", "Dark"]];

/** The look of the app, and each league's model and training. */
/** Who made the parts of the app, with their full licences, read from the app when opened. */
function licences() {
  const show = async () => {
    licences.text = await fetch("licenses.txt").then(found => found.text()).catch(() => "The licences couldn't be read. They are also in the app's source, in licenses.txt.");
    if (inSettings) draw();
  };
  const source = ([name, address]) => h("a", { href: address }, name);
  return h("details", { open: licences.open, ontoggle: e => { licences.open = e.target.open; if (licences.open && !licences.text) show(); } },
    h("summary", null, "Licences"),
    h("p.small", null, "Football data from ", source(SOURCES.nfl), " and ", source(SOURCES.college), ", both ", h("a", { href: "https://creativecommons.org/licenses/by/4.0/" }, "CC BY 4.0"),
      ", cut down and added up by StockPig. College polls and live scores from ESPN. The maths and typeface are KaTeX's."),
    licences.text && h("pre.licences", null, licences.text));
}
function settingsPage() {
  const chosen = phone ? phone.appearance() : "phone";
  return [
    h("header", null, h("h1", null, "Settings")),
    h("section", null, h("h2", { id: "appearance" }, "Appearance"),
      h("div", { role: "radiogroup", "aria-labelledby": "appearance" }, APPEARANCES.map(([value, name]) => h("label.choice", null,
        h("input", { type: "radio", name: "appearance", value, checked: value === chosen, onchange: () => phone?.setAppearance(value) }), name)))),
    Object.keys(LEAGUES).map(name => h("section.league", { id: "settings-" + name }, h("h2", null, `${LEAGUES[name]} model and training`),
      state[name].problem && h("p.note", null, state[name].problem),
      reports[name] ? part(`${LEAGUES[name]}'s settings`, () => modelBox(name, reports[name])) : [refreshBox(name), state[name].loading && h("p", null, "Loading\u2026")])),
    h("p.small", null, "Pick'em settings are in each league's survival report."),
    licences(),
  ].flat();
}
const jump = y => window.scrollTo({ top: y, behavior: "instant" });
/** Opens Settings, at one league's part if asked. The league and page underneath stay as they are. */
function openSettings(name = null) {
  if (!inSettings) leftAt = window.scrollY;
  inSettings = true; draw(); jump(0);
  Promise.all(Object.keys(LEAGUES).map(loadTrials)).then(() => inSettings && draw());
  if (name) document.getElementById("settings-" + name)?.scrollIntoView({ block: "start", behavior: "instant" });
}
function closeSettings() { inSettings = false; draw(); jump(leftAt); if (brain && reports[league]) refreshLive(league); }

const VIEWS = { scores: ["Score Predictor", scoresPage], rankings: ["Team rankings", rankingsPage], report: ["Survival report", report] };
function show(name) { view = name; openTeam = null; draw(); window.scrollTo({ top: 0, behavior: "instant" }); }
const pages = () => h("div.pages", { role: "tablist", "aria-label": "Page" },
  Object.entries(VIEWS).map(([name, [text]]) => h("button", { role: "tab", "aria-selected": String(view === name), onclick: () => show(name) }, text)));

function draw() {
  for (const name of Object.keys(LEAGUES)) document.getElementById("tab-" + name).setAttribute("aria-current", name === league ? "page" : "false");
  document.getElementById("gear").setAttribute("aria-pressed", String(inSettings));
  const d = reports[league], now = state[league], y = window.scrollY;
  table.count = section.count = figure.count = 0;
  let parts;
  try {
    parts = inSettings ? settingsPage() : d ? VIEWS[view][1](d) : [
      h("header", null, h("h1", null, `${LEAGUES[league]} predictions`)),
      h("p", null, now.loading ? "Working out the report\u2026" : now.problem),
      freshness(league)];
  } catch (error) {
    console.error(error);
    parts = [h("header", null, h("h1", null, inSettings ? "Settings" : LEAGUES[league]), !inSettings && pages()), inSettings
      ? h("p.note", null, `This page couldn't be shown: ${error.message || error}`) : failed("This page", error)];
  }
  if (d && now.problem && !inSettings) parts.splice(1, 0, h("p.note", null, now.problem));
  // Parts the person unfolded stay so when the same page is drawn again with newer numbers.
  const page = [league, view, inSettings].join(), unfolded = new Set(draw.page === page ? [...paper.querySelectorAll?.("details[open] > summary") || []].map(e => e.textContent) : []);
  draw.page = page;
  const typing = document.activeElement?.id === "find-team" && document.activeElement.selectionStart;
  // As in h(), a part that is left out isn't written as a word.
  paper.replaceChildren(...parts.flat().filter(each => each !== null && each !== undefined && each !== false));
  if (typeof typing === "number") { const field = document.getElementById("find-team"); field?.focus(); field?.setSelectionRange(typing, typing); }
  if (!inSettings && unfolded.size) paper.querySelectorAll("details > summary").forEach(e => { if (unfolded.has(e.textContent)) e.parentElement.open = true; });
  window.scrollTo({ top: y, behavior: "instant" });
  waitForKickoff(d);
}

/** Draw again when the next game starts, so it can't be picked any more. Uses no network. */
function waitForKickoff(d) {
  clearTimeout(waitForKickoff.timer);
  if (!d?.games) return;
  const next = Math.min(...d.games.filter(g => g.kickoff && !started(g)).map(g => Date.parse(g.kickoff)));
  // Looking again at least hourly also covers a phone clock that is changed.
  if (next < Infinity) waitForKickoff.timer = setTimeout(draw, Math.min(Math.max(next - Date.now(), 0) + 50, 3_600_000));
}

// ---------------------------------------------------------------- start

async function start() {
  for (const name of Object.keys(LEAGUES)) {
    document.getElementById("tab-" + name).addEventListener("click", () => {
      if (inSettings && league === name) return closeSettings();
      inSettings = false;
      if (league === name) return window.scrollTo({ top: 0 });
      league = name; openTeam = null; localStorage.setItem("league", name); draw(); window.scrollTo({ top: 0, behavior: "instant" });
      if (brain && reports[name]) refreshLive(name);
    });
  }
  document.getElementById("gear").addEventListener("click", () => inSettings ? closeSettings() : openSettings());
  if (localStorage.getItem("league") === "college") league = "college";
  draw();
  try {
    await startEngine();
    startBrain();
  } catch (error) {
    console.error(error);
    paper.replaceChildren(h("h1", null, "StockPig"), h("p", null, "The app couldn't start. Updating Android System WebView in the Play Store usually fixes this."), h("p.small", null, String(error.message || error)));
    return;
  }
  await load(league);
  await load(league === "nfl" ? "college" : "nfl");
  refreshAll();
}
start();
