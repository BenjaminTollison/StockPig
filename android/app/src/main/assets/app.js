"use strict";
/* The phone app's page. It reads one weekly data file (phone_data.py), and Blood works out the
   plans, win chances and score ranges here on the phone. Nothing is trained and nothing is sent. */

const VERSION = 2;
const LEAGUES = { nfl: "NFL", college: "College" };
const SOURCES = {
  nfl: ["nflverse", "https://github.com/nflverse/nflverse-data"],
  college: ["SportsDataverse", "https://github.com/sportsdataverse/sportsdataverse-data"],
};
const phone = window.Phone;
const paper = document.getElementById("paper");
let data = null, engine = null, league = "nfl", openGame = null, lastCheck = 0, trouble = null;
const chosenWeek = {};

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
  const cell = (tag, value, i) => h(tag + (options.words?.includes(i) || i === 0 ? "" : ".num"), null, value);
  return h("figure", null,
    caption && h("figcaption", null, h("b", null, `Table ${++table.count}. `), caption),
    h("div.scroll", null, h("table", null,
      h("thead", null, h("tr", null, heads.map((x, i) => cell("th", x, i)))),
      h("tbody", null, rows.map(row => row instanceof Element ? row : h("tr", null, row.map((x, i) => cell("td", x, i))))))));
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

const residuals = d => ({ paired: d.errors, all: d.all_errors || [] });
// Worked out once per data file, and kept apart from it.
const remembered = new WeakMap();
function memory(d) {
  if (!remembered.has(d)) remembered.set(d, { names: new Map(d.teams.map(t => [t.id, t.short])), outcomes: new Map() });
  return remembered.get(d);
}
const nameOf = (d, id) => memory(d).names.get(id) || (d.others || {})[id] || id;
const fullName = (d, id) => d.teams.find(t => t.id === id)?.name || nameOf(d, id);

function outcome(d, game) {
  const known = memory(d).outcomes;
  if (!known.has(game.game_id)) {
    known.set(game.game_id, blood("stockpig_game", {
      expected_home: game.expected[0], expected_away: game.expected[1], residuals: residuals(d),
    }));
  }
  return known.get(game.game_id);
}

function makePlan(d, choice) {
  const request = {
    start_week: choice.from, goal_week: choice.goal, last_week: choice.rules.last_week,
    double_weeks: choice.rules.double_weeks, once_only: choice.rules.once_only,
    teams: d.teams.map(t => t.id), used: choice.rules.once_only ? choice.used : [],
    games: d.games.filter(g => g.regular && !started(d, g) && g.week >= choice.from && g.week <= choice.rules.last_week)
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

// ---------------------------------------------------------------- data

const number = x => typeof x === "number" && Number.isFinite(x);
const points = x => number(x) && Math.abs(x) < 1000;
const text = x => typeof x === "string";
const orNull = test => x => x === null || test(x);
const pairOf = test => x => Array.isArray(x) && x.length === 2 && x.every(test);
const all = test => x => Array.isArray(x) && x.every(test);
const has = fields => x => x !== null && typeof x === "object" && Object.entries(fields).every(([name, test]) => test(x[name]));
const optional = test => x => x === undefined || test(x);
const values = test => x => x !== null && typeof x === "object" && Object.values(x).every(test);
const instant = x => text(x) && !Number.isNaN(Date.parse(x));

/** Everything the page reads from a league. */
const EITHER = {
  season: Number.isInteger, week: Number.isInteger, replay: x => typeof x === "boolean", week_names: values(text),
  last_plan_week: Number.isInteger,
  rules: has({ first_week: Number.isInteger, last_week: Number.isInteger, once_only: x => typeof x === "boolean", double_weeks: all(Number.isInteger) }),
  teams: x => all(has({ id: text, name: text, short: text }))(x) && x.length > 0,
  games: all(has({
    week: Number.isInteger, game_id: text, home: text, away: text, neutral: x => typeof x === "boolean", regular: x => typeof x === "boolean",
    kickoff: orNull(instant), expected: pairOf(points), line: orNull(pairOf(orNull(number))), final: orNull(pairOf(number)),
  })),
  errors: all(pairOf(points)), all_errors: optional(all(points)), others: optional(values(text)),
  accuracy: x => all(has({ Prediction: text, MAE: number, RMSE: number, "R\u00b2": number, Games: number }))(x) && x.length > 1,
  input_names: all(text), inputs: values(all(orNull(number))), importance: all(pairOf(x => text(x) || number(x))),
  training: has({ line: text, through: text, stats_through: text, changes: all(text) }),
  seconds: values(number), python_plan_ms: orNull(number),
};
const MODEL = { scores: number, from: text, to: text, average_points: number };
const SHAPES = {
  nfl: has({
    ...EITHER, model: has({ ...MODEL, trees: number, min_leaf: number, split_inputs: number, history_games: number, half_life_games: number }), range_held: orNull(number),
    by_season: all(has({ Season: text, "This model": number, "Betting line": number, "League average": number, Games: number })),
    calibration: all(has({ "Average chance": orNull(number), "Actually won": orNull(number), Games: number })),
  }),
  college: has({
    ...EITHER, model: has({ ...MODEL, lookback_games: number }),
    rankings: all(has({ "Overall Rank": number, Team: text, "Overall Score": number, "Offense Score": number, "Defense Score": number })),
  }),
};

/** Throws a plain sentence when a data file can't be trusted. */
function check(file) {
  if (!file || typeof file !== "object") throw new Error("The data file is damaged.");
  if (file.version > VERSION) throw new Error("The new data needs a newer version of this app.");
  if (file.version !== VERSION) throw new Error("This data was made for an older version of this app.");
  if (!file.nfl && !file.college) throw new Error("The data file is empty.");
  if (!instant(file.created)) throw new Error("The data file is damaged.");
  for (const name of Object.keys(LEAGUES)) {
    const d = file[name];
    if (!d) continue;
    const good = SHAPES[name](d)
      && new Set(d.teams.map(t => t.id)).size === d.teams.length && new Set(d.games.map(g => g.game_id)).size === d.games.length
      && Object.values(d.inputs).every(row => row.length === d.input_names.length);
    if (!good) throw new Error("The data file is damaged.");
  }
  return file;
}

/** Use a file only if every league in it can be drawn, down to each game's details. */
function adopt(file) {
  const before = { data, league };
  try {
    data = check(file);
    for (const name of Object.keys(LEAGUES)) {
      league = name;
      if (!data[name]) continue;
      page(data[name]);
      for (const game of data[name].games) detail(data[name], game);
    }
  } catch (error) {
    data = before.data;
    throw error;
  } finally {
    league = before.league;
  }
}

/** A league missing from the new file keeps what the phone already has. */
function merged(file, old) {
  const out = { version: file.version, created: file.created };
  for (const name of Object.keys(LEAGUES)) out[name] = file[name] || (old && old[name]) || null;
  return out;
}

/** Called by the app with a freshly downloaded file. Returns the text to keep, or null. */
window.accept = text => {
  try {
    const fresh = merged(check(JSON.parse(text)), data);
    adopt(fresh);
    draw();
    return JSON.stringify(fresh);
  } catch (error) { console.warn(error); return null; }
};
window.checked = (when, problem) => {
  lastCheck = when; trouble = problem;
  const line = document.getElementById("checked");
  if (line) line.textContent = checkedText();
};
/** Kickoffs may have passed while the app was in the background. */
window.resumed = () => { if (data) draw(); };
window.goBack = () => {
  if (openGame === null) return false;
  openGame = null; draw(); return true;
};

function checkedText() {
  const at = lastCheck ? `Data checked ${day(lastCheck, { hour: "numeric", minute: "2-digit" })}` : "Data not checked yet";
  if (phone && !phone.canUpdate()) return "This preview uses the data packed with the app; it doesn't download any yet.";
  return at + (trouble ? `; the last check failed (${trouble}), so this is the last good copy.` : ".");
}

const started = (d, g) => !d.replay && (g.final !== null || (g.kickoff !== null && Date.parse(g.kickoff) <= Date.now()));

// ---------------------------------------------------------------- the person's choices

function rulesOf(d, saved) {
  const r = saved.rules || d.rules, last = Math.min(r.last_week, d.last_plan_week);
  const first = Math.min(r.first_week, last);
  return { first_week: first, last_week: last, once_only: r.once_only, double_weeks: r.double_weeks.filter(w => w >= first && w <= last) };
}

function loadChoice(name) {
  const d = data[name];
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(`${name}-${d.season}`)) || {}; } catch { /* start fresh */ }
  const rules = rulesOf(d, saved);
  // Weeks that can still be planned: some league game hasn't kicked off.
  const weeks = [];
  for (let w = Math.max(d.week, rules.first_week); w <= rules.last_week; w++) {
    if (weeks.length || d.games.some(g => g.week === w && g.regular && !started(d, g))) weeks.push(w);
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
  const key = `${league}-${data[league].season}`;
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(key)) || {}; } catch { /* start fresh */ }
  localStorage.setItem(key, JSON.stringify({ ...saved, ...changes }));
  draw();
}

// ---------------------------------------------------------------- figures

/** Both teams' score distributions, back to back, in three-point bands. */
function scoreFigure(d, game, result) {
  const bands = new Map();
  for (const [score, home, away] of result.scores) {
    const key = Math.floor(score / 3), band = bands.get(key) || [0, 0];
    band[0] += home; band[1] += away; bands.set(key, band);
  }
  const keys = [...bands.keys()], first = Math.min(...keys), last = Math.max(...keys), count = last - first + 1;
  const top = Math.max(...[...bands.values()].flat()), W = 360, H = 190, left = 4, base = 88, tall = 70, step = (W - 2 * left) / count;
  const svg = h("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Chance of each score for ${fullName(d, game.away)} and ${fullName(d, game.home)}` });
  const read = h("p.small", { "aria-live": "polite" }, "Tap a band to read its chances.");
  for (const [key, [home, away]] of bands) {
    const x = left + (key - first) * step, up = tall * away / top, down = tall * home / top;
    svg.append(
      h("rect.away-fill", { x: x + 1, y: base - up, width: Math.max(step - 2, 1), height: up }),
      h("rect.home-fill", { x: x + 1, y: base + 18, width: Math.max(step - 2, 1), height: down }));
    const say = () => { read.textContent = `${key * 3} to ${key * 3 + 2} points: ${nameOf(d, game.away)} ${percent(away)}, ${nameOf(d, game.home)} ${percent(home)}`; };
    svg.append(h("rect", { x, y: 0, width: step, height: H, fill: "transparent", onclick: say, onpointerenter: say }));
  }
  for (let s = Math.ceil(first * 3 / 10) * 10; s <= last * 3 + 2; s += 10) {
    svg.append(h("text", { x: left + (s / 3 - first) * step, y: base + 13, "text-anchor": "middle" }, String(s)));
  }
  svg.append(h("line.axis", { x1: 0, x2: W, y1: base, y2: base }), h("line.axis", { x1: 0, x2: W, y1: base + 18, y2: base + 18 }),
    h("text", { x: W, y: 12, "text-anchor": "end" }, nameOf(d, game.away)), h("text", { x: W, y: H - 4, "text-anchor": "end" }, nameOf(d, game.home)));
  return h("figure.plot", null, svg,
    h("figcaption", null, h("b", null, "Figure. "), "Chance of each final score in bands of three points: ",
      h("span.key.away"), nameOf(d, game.away), " above, ", h("span.key.home"), nameOf(d, game.home), " below."), read);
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
  return h("figure.plot", null, svg, h("figcaption", null, h("b", null, "Figure. "),
    "How often the home team really won, against the chance it was given. On the dashed line the two are equal."));
}

// ---------------------------------------------------------------- the paper

function kickoffText(game) {
  if (!game.kickoff) return "";
  return day(Date.parse(game.kickoff), { weekday: "short", hour: "numeric", minute: "2-digit" });
}
const matchup = (d, g) => `${nameOf(d, g.away)} ${g.neutral ? "vs" : "@"} ${nameOf(d, g.home)}`;

function detail(d, game) {
  const result = outcome(d, game), side = (key, id) => {
    const t = result[key];
    return [h("span", null, h("span.key." + key), nameOf(d, id)), fixed(t.expected, 1), `${t.p10} to ${t.p90}`, percent(t.win_probability)];
  };
  const both = d.inputs[game.home] && d.inputs[game.away];
  const digits = i => d.input_names.some((_, k) => [game.home, game.away].some(id => k === i && Math.abs(d.inputs[id][i]) >= 10)) ? 1 : /per |share|turnover/i.test(d.input_names[i]) ? 3 : 2;
  const box = h("div", null,
    h("div.scroll", null, h("table", null,
      h("thead", null, h("tr", null, ["Team", "Expected", "80% range", "Wins"].map((x, i) => h(i ? "th.num" : "th", null, x)))),
      h("tbody", null, [side("away", game.away), side("home", game.home)].map(row => h("tr", null, row.map((x, i) => h(i ? "td.num" : "td", null, x))))))),
    game.line && game.line[0] !== null && h("p.small", null, lineText(d, game)),
    scoreFigure(d, game, result),
    both && h("details", null, h("summary", null, "What the model knew about each team"),
      h("div.scroll", null, h("table", null,
        h("thead", null, h("tr", null, h("th", null, "Before this week"), h("th.num", null, nameOf(d, game.away)), h("th.num", null, nameOf(d, game.home)))),
        h("tbody", null, d.input_names.map((name, i) => h("tr", null, h("td", null, name),
          h("td.num", null, fixed(d.inputs[game.away][i], digits(i))), h("td.num", null, fixed(d.inputs[game.home][i], digits(i))))))))));
  return h("tr.detail", null, h("td", { colspan: 3 }, box));
}

function lineText(d, game) {
  const [spread, total] = game.line;
  const side = spread === 0 ? "even" : `${nameOf(d, spread > 0 ? game.home : game.away)} by ${Math.abs(spread)}`;
  return `Betting line: ${side}${total === null ? "" : `, ${total} points in total`}.`;
}

function gamesTable(d, week) {
  const games = d.games.filter(g => g.week === week), rows = [];
  for (const game of games) {
    const result = outcome(d, game), home = result.home.win_probability >= result.away.win_probability;
    const open = openGame === game.game_id, toggle = () => { openGame = open ? null : game.game_id; draw(); };
    rows.push(h("tr.open-me" + (started(d, game) ? ".done" : ""), { onclick: toggle },
      h("td", null, h("button", { "aria-expanded": String(open), onclick: e => { e.stopPropagation(); toggle(); } }, matchup(d, game)),
        h("div.small", null, game.final ? `Final ${game.final[1]}\u2013${game.final[0]}` : kickoffText(game))),
      h("td.num", null, `${fixed(game.expected[1], 1)}\u2013${fixed(game.expected[0], 1)}`),
      h("td.num", null, `${nameOf(d, home ? game.home : game.away)} ${percent(Math.max(result.home.win_probability, result.away.win_probability))}`)));
    if (open) rows.push(detail(d, game));
  }
  return table("Expected scores, away team first, and the likelier winner. Times are your phone's. Tap a game for its distribution.",
    ["Game", "Score", "Winner"], rows);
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
    return section("Pick'em plan", h("p", null, `Every game up to ${week(choice.rules.last_week)} has kicked off, so there is nothing left to plan this season.`),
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
      choice.ownRules && h("button.button", { onclick: () => change({ rules: null }) }, "Back to the desktop's settings")));
}

function accuracySection(d) {
  const [model, ...others] = d.accuracy, base = others.at(-1), gain = 1 - model.MAE / base.MAE;
  return section("How good is it?",
    prose("p", `In ${plural(model.Games, "past game")} predicted only from earlier ones, a team's score was off by ${model.MAE.toFixed(2)} points on average, `
      + `${gain >= 0 ? `${percent(gain)} less` : `${percent(-gain)} more`} than guessing the league average. `
      + (league === "nfl" ? "The betting line is still better. " : "")
      + (d.range_held ? `The 80% ranges held the real score ${percent(d.range_held)} of the time.` : "")),
    table("Error on past games, in points per team. Lower is better, except for R\u00b2.", ["Prediction", "MAE", "RMSE", "R\u00b2"],
      d.accuracy.map(a => [a.Prediction, fixed(a.MAE, 2), fixed(a.RMSE, 2), fixed(a["R\u00b2"], 3)])),
    d.by_season && table("Average error (MAE) season by season. The settings were chosen on 2023 to 2025, so 2026 is the fairest test.",
      ["Season", "Model", "Line", "Average", "Games"],
      d.by_season.map(s => [s.Season, fixed(s["This model"], 2), fixed(s["Betting line"], 2), fixed(s["League average"], 2), String(s.Games)])),
    d.calibration && reliabilityFigure(d.calibration),
    prose("p", `With $n = ${d.errors.length}$ past games, a chance near 50% could be off by about ${Math.round(100 / Math.sqrt(d.errors.length) * 1.96 / 2)} points either way from the sample size alone.`));
}

function methodSection(d) {
  const m = d.model, sum = "\\sum_{i=1}^{n}";
  const nfl = [
    prose("p", `Each team's score is predicted by a random forest: the average of $B = ${m.trees}$ decision trees, each grown on a random sample of past scores, with $k = ${d.importance.length}$ inputs $x$. Every split looks at ${m.split_inputs} random inputs and every leaf keeps at least ${m.min_leaf} scores:`),
    math("\\hat{s} = \\frac{1}{B} \\sum_{b=1}^{B} T_b(x)", true),
    prose("p", `The average score learned from was ${m.average_points.toFixed(1)}. Form is each team's last ${m.history_games} games, where a game counts half as much as one ${m.half_life_games} games later:`),
    math(`w_g = 2^{-g/${m.half_life_games}}`, true),
  ];
  const college = [
    prose("p", `Each team's score is predicted by a random forest: the average of $B$ decision trees, each grown on a random sample of past games, with $k = ${d.importance.length}$ inputs $x$ from both teams' last ${m.lookback_games} games:`),
    math("\\hat{s} = \\frac{1}{B} \\sum_{b=1}^{B} T_b(x)", true),
  ];
  return section("Method", league === "nfl" ? nfl : college,
    prose("p", `It learned from ${plural(m.scores, "team score")}, ${m.from} to ${m.to}. The win chance replays every past error pair $(e^h_i, e^a_i)$ on this game, sharing equal scores:`),
    math(`P(\\text{home}) = \\frac{1}{n} ${sum} \\left( \\mathbf{1}[h_i > a_i] + \\tfrac{1}{2}\\,\\mathbf{1}[h_i = a_i] \\right)`, true),
    math("h_i = \\operatorname{round}(\\hat{s}_h + e^h_i), \\quad a_i = \\operatorname{round}(\\hat{s}_a + e^a_i)", true),
    prose("p", "A plan's survival is the product of its picks' chances, and the best plan is the exact maximum over every allowed assignment of teams to weeks:"),
    math("\\max_{\\text{picks}} \\; \\prod_{w} \\prod_{t \\in \\text{picks}_w} p_{t,w}", true),
    prose("p", "This treats games as independent."),
    table(league === "nfl" ? "What moves a prediction: points added when an input rises from half a typical change below its average to half above." : "How much each input matters to the forest (shares of 1).",
      ["Input", league === "nfl" ? "Points" : "Share"], d.importance.map(([name, value]) => [name, fixed(value, league === "nfl" ? 2 : 3)])));
}

function timesSection(d, plan) {
  const rows = [];
  if (plan) {
    rows.push(["Both plans and all win chances, Blood on this phone", `${plan.ms.toFixed(1)} ms`]);
    if (d.python_plan_ms) rows.push(["Season plan only, Python on the desktop", `${d.python_plan_ms.toFixed(1)} ms`]);
  }
  for (const [name, seconds] of Object.entries(d.seconds)) rows.push([`${name}, desktop`, `${(1000 * seconds).toFixed(seconds < .01 ? 1 : 0)} ms`]);
  return section("Data and run times",
    h("p", null, d.training.line + ". " + (d.training.stats_through !== d.training.through ? `Team stats run through ${d.training.stats_through}. ` : ""),
      ...d.training.changes.map(c => c + " "), "Training happens only in the desktop app."),
    h("p", null, "Scores and plays: ", h("a", { href: SOURCES[league][1] }, SOURCES[league][0]), `. This file was made ${day(Date.parse(data.created), { dateStyle: "medium", timeStyle: "short" })}. `, h("span", { id: "checked" }, checkedText())),
    table("Run times.", ["Step", "Time"], rows));
}

function rankingSection(d) {
  if (!d.rankings) return null;
  return section("SEC ranking", table(`Offence and defence scores run from 0 to 100, entering Week ${d.week}.`, ["", "Team", "Overall", "Off.", "Def."],
    d.rankings.map(r => [String(r["Overall Rank"]), r.Team, fixed(r["Overall Score"], 1), fixed(r["Offense Score"], 1), fixed(r["Defense Score"], 1)]), { words: [1] }));
}

function abstract(d, choice, plan, week) {
  const label = w => d.week_names[w] || `Week ${w}`, games = d.games.filter(g => g.week === week);
  const best = games.map(g => { const r = outcome(d, g), home = r.home.win_probability >= r.away.win_probability; return { p: Math.max(r.home.win_probability, r.away.win_probability), team: home ? g.home : g.away, other: home ? g.away : g.home }; })
    .sort((a, b) => b.p - a.p);
  const parts = [`We predict ${plural(games.length, league === "nfl" ? "NFL game" : "SEC game")} in ${label(week)}.`];
  if (best.length) parts.push(` The surest winner is ${fullName(d, best[0].team)} over ${fullName(d, best[0].other)} (${percent(best[0].p)})`
    + (best.length > 1 ? `; the closest game is ${fullName(d, best.at(-1).team)} against ${fullName(d, best.at(-1).other)} (${percent(best.at(-1).p)}).` : "."));
  if (plan?.season) {
    const now = plan.season.weeks[0];
    parts.push(` For the pick'em, take ${listed(now.picks.map(p => fullName(d, p.team_id)))} in ${label(now.week)}: the best plan survives to ${label(choice.rules.last_week)} with probability ${percent(plan.season.survival, 1)}.`);
  }
  return h("div.abstract", null, h("b", null, "Abstract"), parts.join(""));
}

/** The whole paper for one league, as a list of parts. */
function page(d) {
  table.count = section.count = 0;
  const choice = loadChoice(league), plan = choice.weeks.length ? makePlan(d, choice) : null;
  const weeks = [...new Set(d.games.map(g => g.week))].sort((a, b) => a - b);
  const current = weeks.find(w => d.games.some(g => g.week === w && !started(d, g))) ?? weeks.at(-1) ?? d.week;
  const shown = weeks.includes(chosenWeek[league]) ? chosenWeek[league] : current;
  const label = w => d.week_names[w] || `Week ${w}`;
  return [
    h("header", null, h("h1", null, `${league === "nfl" ? "NFL" : "SEC Football"} Predictions for ${label(shown)}, ${d.season}`),
      h("p", null, "StockPig"), h("p.small", null, day(Date.parse(data.created), { dateStyle: "long" }))),
    d.replay ? h("p.note", null, `A replay: this looks at the season as it stood before ${label(d.week)}.`) : "",
    abstract(d, choice, plan, shown),
    section("Predicted scores",
      h("div.choices", null, select("Week", shown, weeks.map(w => [w, label(w)]), w => { chosenWeek[league] = w; openGame = null; draw(); })),
      gamesTable(d, shown)),
    planSection(d, choice, plan), rankingSection(d) || "", accuracySection(d), methodSection(d), timesSection(d, plan),
  ];
}

function draw() {
  for (const name of Object.keys(LEAGUES)) document.getElementById("tab-" + name).setAttribute("aria-selected", String(name === league));
  const d = data && data[league], y = window.scrollY;
  paper.replaceChildren(...(d ? page(d) : [
    h("header", null, h("h1", null, `${LEAGUES[league]} predictions`)),
    h("p", null, phone && !phone.canUpdate() ? "There is no data for this league in the app yet." : "There is no data yet. It loads by itself when the phone is online."),
    h("p.small", { id: "checked" }, checkedText())]));
  window.scrollTo({ top: y, behavior: "instant" });
  waitForKickoff(d);
}

/** Draw again when the next game starts, so it can't be picked any more. Uses no network. */
function waitForKickoff(d) {
  clearTimeout(waitForKickoff.timer);
  if (!d || d.replay) return;
  const next = Math.min(...d.games.filter(g => g.kickoff && !started(d, g)).map(g => Date.parse(g.kickoff)));
  // Looking again at least hourly also covers a phone clock that is changed.
  if (next < Infinity) waitForKickoff.timer = setTimeout(draw, Math.min(Math.max(next - Date.now(), 0) + 50, 3_600_000));
}

// ---------------------------------------------------------------- start

async function start() {
  for (const name of Object.keys(LEAGUES)) {
    document.getElementById("tab-" + name).addEventListener("click", () => {
      if (league === name) return window.scrollTo({ top: 0 });
      league = name; openGame = null; localStorage.setItem("league", name); draw(); window.scrollTo({ top: 0, behavior: "instant" });
    });
  }
  if (localStorage.getItem("league") === "college") league = "college";
  try {
    const read = async () => phone ? phone.savedData() : (await fetch("week.json")).text();
    await startEngine();
    for (const source of [read, async () => phone && phone.starterData()]) {
      try {
        adopt(JSON.parse(await source()));
        break;
      } catch (error) { console.warn(error); }
    }
    draw();
  } catch (error) {
    console.error(error);
    paper.replaceChildren(h("h1", null, "StockPig"), h("p", null, "The app couldn't start. Updating Android System WebView in the Play Store usually fixes this."), h("p.small", null, String(error.message || error)));
  }
  phone?.pageReady();
}
start();
