// Live scores and the Refresh button in the phone's model/brain.js (see brain.mjs). For tests/test_phone_live.py.
import fs from "node:fs";

import { assets, kept, open, pack, phone } from "./brain.mjs";

const answers = JSON.parse(fs.readFileSync(new URL("data/espn_live.json", import.meta.url))), live = await import(new URL("model/live.js", assets));
const college = await import(new URL("model/college.js", assets)), { layoutOf, extrasOf } = await import(new URL("model/files.js", assets));
const local = globalThis.fetch, shipped = key => JSON.parse(fs.readFileSync(new URL(key + ".json", pack)));
let asked = [], scoreboard = null, published = {};
globalThis.fetch = async path => {
  const name = String(path);
  if (!name.startsWith("/remote/")) return local(path);
  asked.push(name);
  if (name.includes("/live-")) return { status: scoreboard?.status ?? 200, json: async () => (scoreboard.text === undefined ? structuredClone(scoreboard.answer) : JSON.parse(scoreboard.text)) };
  const found = published[name.split("/")[2]];
  return { status: 503, json: async () => found || { state: "wait", checked: 5, problem: "", until: 0 } };
};
let clock = 0;
Date.now = () => clock;
const at = text => { clock = Date.parse(text); }, out = {};

// As the phone had them that afternoon: no result yet of the games in the recorded answers.
const bowls = shipped("college-games-2026"), nfl = shipped("nfl-games"), ROSE = 401874320, PEACH = 401874342;
for (const game of bowls.rows) if (game.start >= Date.parse("2027-01-01T12:00Z")) Object.assign(game, { score: [null, null], completed: false });
  else if (game.score[0] === null) Object.assign(game, { score: [20, 17], completed: true });
const night = nfl.rows.find(game => game.game_id === "2026_17_BAL_CIN");
// Only the night game is followed, whatever else the shipped schedule lists without a result.
for (const game of nfl.rows) delete game.espn;
Object.assign(night, { home_score: null, away_score: null, espn: "401873156" });
kept.files["college-games-2026"] = { version: layoutOf("college-games-2026"), etag: "x", rows: bowls.rows };
kept.files["nfl-games"] = { version: layoutOf("nfl-games"), extras: extrasOf("nfl-games"), etag: "x", rows: nfl.rows };

// Before any kickoff nobody is asked.
let ask = await open();
at("2027-01-01T16:59Z");
out.early = [await ask("liveScores", "college"), [...asked]];

// During a game: one question, about the right day, and a report that doesn't change.
at("2027-01-01T20:09Z");
const before = JSON.stringify(await ask("report", "college")), files = JSON.stringify(kept.files);
scoreboard = { answer: answers["college, 20:09"] };
out.during = await ask("liveScores", "college");
out.asked = [...asked];
out.apart = [JSON.stringify(await ask("report", "college")) === before, JSON.stringify(kept.files) === files, Object.keys(kept.settings)];
// Opened again within five minutes: the phone doesn't ask, and the scores are still there.
ask = await open();
scoreboard = { status: 503 };
out.again = (await ask("liveScores", "college")).games[ROSE]?.text;
// A feed that fails or changes shape hides what was live, and only that. Pressing says so to the phone.
asked = [];
out.broken = [];
for (const bad of [{ status: 502 }, { text: "<html>" }, { answer: { events: "none" } }, { answer: { events: [{ id: String(ROSE) }, null] } }, { answer: [] }]) {
  scoreboard = bad;
  const { games, failed } = await ask("liveScores", "college", true);
  out.broken.push([Object.keys(games).length, failed]);
}
out.pressed = asked[0];
out.still = JSON.stringify(await ask("report", "college")) === before;

// The NFL's night game: over, and our source doesn't have it yet. Then it does.
at("2027-01-01T12:00Z");
asked = [];
scoreboard = { answer: answers["nfl, 20:09"] };
out.nfl = await ask("liveScores", "nfl");
await ask("liveScores", "nfl");
out.nfl_asked = asked;
Object.assign(night, { home_score: 37, away_score: 30 });
kept.files["nfl-games"].rows = structuredClone(nfl.rows);
ask = await open();
out.nfl_known = await ask("liveScores", "nfl");

// Nothing is matched by guess: a game without ESPN's number, or another team under that number, is left out.
const games = college.followed(bowls.rows.filter(game => [ROSE, PEACH].includes(game.id))), answer = answers["college, 20:09"];
const change = act => { const copy = structuredClone(answer.events[0]); act(copy.competitions[0], copy); return live.readScores({ events: [copy] }, games, 1)[ROSE] ?? null; };
out.guess = [change(c => { c.competitors[0].team.id = "61"; }), change((c, event) => { event.id = "1"; }), change(c => { c.competitors.pop(); }), change(c => { c.competitors[0].score = "x"; }), change(c => { c.status.type.state = "odd"; })];
// Home and away can be the other way round at a neutral site: the scores go by team.
out.turned = change(c => { c.competitors.reverse().forEach(side => { side.homeAway = side.homeAway === "home" ? "away" : "home"; }); }).score;
const status = (name, state, period, displayClock, completed = false) => { const found = change(c => { Object.assign(c.status, { period, displayClock }); Object.assign(c.status.type, { name, state, completed }); }); return found && [found.text, found.score, found.live, found.over, found.stop]; };
out.words = [
  status("STATUS_SCHEDULED", "pre", 0, "0:00"), status("STATUS_IN_PROGRESS", "in", 1, "15:00"), status("STATUS_END_PERIOD", "in", 1, "0:00"), status("STATUS_HALFTIME", "in", 2, "0:00"),
  status("STATUS_END_PERIOD", "in", 4, "0:00"), status("STATUS_IN_PROGRESS", "in", 5, "3:10"), status("STATUS_IN_PROGRESS", "in", 6, "0:00"), status("STATUS_DELAYED", "in", 2, "4:00"), status("STATUS_DELAYED", "pre", 0, "0:00"),
  status("STATUS_SUSPENDED", "post", 3, "4:00"), status("STATUS_POSTPONED", "post", 0, "0:00"), status("STATUS_CANCELED", "post", 0, "0:00"), status("STATUS_FINAL", "post", 4, "0:00", true), status("STATUS_FINAL", "post", 6, "0:00", true),
  status("STATUS_NEW", "post", 4, "0:00"), status("STATUS_NEW", "in", 3, "2:00"),
];
// A moved game is followed afresh, and ESPN's result isn't kept for ever.
const entry = { at: 0, kickoff: games[0].kickoff, teams: games[0].teams, espn: games[0].espn };
out.good = [[entry, 1], [{ ...entry, kickoff: 5 }, 1], [{ ...entry, teams: [...entry.teams].reverse() }, 1], [{ ...entry, espn: "1" }, 1], [entry, 5 * 86400000]].map(([each, now]) => Object.keys(live.stillGood({ [games[0].id]: each }, games, now)).length);

// The button: every file under way is asked about at once, and what it brought is counted.
at("2027-01-01T20:30Z");
asked = [];
const wait = await ask("refresh", "college", true);
out.waited = [wait.asked, wait.results, wait.changed, [...new Set(asked.filter(name => name.includes("pressed")))].sort()];
const newer = structuredClone(bowls.rows);
Object.assign(newer.find(game => game.id === ROSE), { score: [34, 21], completed: true });
// Of a game the app doesn't show, a result isn't announced.
phone.grow = job => (job.key === "college-games-2026" ? newer : []);
published = { "college-games-2026": { state: "ok", etag: "newer", size: 9, checked: clock } };
const brought = await ask("refresh", "college", true);
out.brought = [brought.asked, brought.results, brought.changed, brought.problem];
published = { "college-games-2026": { state: "wait", until: clock + 60_000, checked: 5, problem: "the server is busy (429)" } };
const held = await ask("refresh", "college", true);
out.held = [held.asked, held.until - clock, held.changed, held.problem];
asked = [];
await ask("refresh", "college");
out.by_itself = asked.some(name => name.includes("pressed"));

// A schedule kept by an earlier version has no ESPN numbers or conferences. The shipped ones are filled in at once, without a connection,
// for the same teams only, and its own results stay. It is downloaded again once.
const old = structuredClone(nfl.rows).map(({ espn, ...game }) => game);
kept.files["nfl-games"] = { version: layoutOf("nfl-games"), etag: "same", rows: old };
ask = await open();
out.upgrade = [Object.keys((await ask("liveScores", "nfl")).games).length];

let reads = 0;
phone.grow = job => { if (job.key !== "nfl-games") return []; reads++; return nfl.rows; };
published = { "nfl-games": { state: "ok", etag: "same", size: 9, checked: clock } };
await ask("refresh", "nfl");
await ask("refresh", "nfl");
// The same for the conferences: every one can be chosen right after an update, offline. Each game keeps what the phone had.
published = {};
const all = (await ask("report", "college")).groups;
for (const year of [2024, 2025, 2026]) {
  const key = "college-games-" + year, rows = structuredClone(shipped(key).rows).map(({ conf, espn, ...game }) => game);
  if (year === 2026) changed(rows);
  kept.files[key] = { version: layoutOf(key), etag: "same", rows };
}
// A game whose home team has another number, though the same name: it isn't given the SEC's place.
function changed(rows) { rows.find(game => game.home === 333).home = 9999999; }
const plain = JSON.stringify(kept.files);
ask = await open();
const filled = (await ask("report", "college")).groups;
out.filled = [filled.length, Object.fromEntries(filled).SEC, filled[0][1] - all[0][1], JSON.stringify(filled.slice(1)) === JSON.stringify(all.slice(1)), JSON.stringify(kept.files) === plain];
out.upgrade.push(reads, kept.files["nfl-games"].extras, kept.files["nfl-games"].rows.length === old.length);
process.stdout.write(JSON.stringify(out));
process.exit(0);
