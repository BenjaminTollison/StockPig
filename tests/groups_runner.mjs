// The college rankings by group in the phone's model/brain.js (see brain.mjs), on the files shipped with
// the app, with small but real forests. For tests/test_phone_groups.py.
import fs from "node:fs";

import { assets, kept, open, pack, phone } from "./brain.mjs";

const engine = await import(new URL("model/engine.js", assets)), { layoutOf, extrasOf } = await import(new URL("model/files.js", assets));
const local = globalThis.fetch, real = Date.now, moment = Date.parse("2026-12-31T12:00Z") - real();
Date.now = () => real() + moment;
let grown = 0, published = {}, read = null;
phone.grow = job => { if (job.key) return read; grown++; return engine.grow({ ...job, rules: { ...job.rules, trees: 3 } }); };
globalThis.fetch = async path => { const name = String(path).split("/")[2]; return String(path).startsWith("/remote/") && published[name] ? { json: async () => published[name] } : local(path); };
// A poll from after the first top-division kickoff of the week, but before the Big Ten's own. Number 2 isn't in the top division.
const college = await import(new URL("model/college.js", assets)), schedule = JSON.parse(fs.readFileSync(new URL("college-games-2026.json", pack))).rows, tops = college.topTeams(schedule, 2026);
const members = Object.fromEntries(college.groups(tops)), week10 = name => college.firstKickoff(schedule, 2026, 10, members[name]);
const failure = promise => promise.then(() => null, error => error.message), out = {};

const ask = await open();
out.untrained = await failure(ask("groupRanking", "college", "Big Ten"));
await ask("train", "college");
out.kickoffs = ["all", "Mid-American", "SEC"].map(name => new Date(week10(name)).toISOString());
// Nobody of the group plays in the week: anyone's first game counts.
out.bye = college.firstKickoff(schedule, 2026, 10, ["1"]) === Math.min(...schedule.filter(game => game.week === 10 && game.start).map(game => game.start));
const report = await ask("report", "college"), before = grown, models = JSON.stringify(kept.models);
out.groups = report.groups;
const timed = async name => { const from = performance.now(), found = await ask("groupRanking", "college", name); return [found, performance.now() - from]; };
const [all, first] = await timed("all"), [, again] = await timed("all"), [ten] = await timed("Big Ten"), [sec] = await timed("SEC");
out.times = [first, again];
const brief = found => ({ rows: found.rows.length, yardsticks: found.yardsticks.map(({ name, places, shown, agreement }) => [name, Object.values(places).filter(place => place !== null).length, [...new Set(Object.values(shown))].length, agreement]), columns: Object.keys(found.columns), opponents: Object.keys(found.rows[0].against).length, notes: found.notes });
Object.assign(out, { all: brief(all), ten: brief(ten), names: Object.values(all.names).filter(({ name, conference }) => name && conference).length, errors: all.errors });
// The report's SEC ranking is the same one.
out.same = JSON.stringify([sec.rows, sec.yardsticks, sec.columns, sec.notes]) === JSON.stringify([report.rankings.rows, report.rankings.yardsticks, report.rankings.columns, report.rankings.notes]);
out.unknown = [await failure(ask("groupRanking", "college", "FBS Independents")), await failure(ask("groupRanking", "nfl", "all"))];
out.trained = [grown - before, JSON.stringify(kept.models) === models];

// Everyone is compared with the poll's own places, a conference with the order among its teams.
const [a, b, c] = members["Big Ten"], poll = { ap: { date: "2026-12-06T08:00Z", ranks: { [a]: 1, 999999: 2, [b]: 3, [c]: 4 } } };
kept.files[`polls-2026-${report.week}`] = { version: layoutOf("polls-"), rows: { polls: poll } };
const polled = await open(), places = async name => { const found = (await polled("groupRanking", "college", name)).yardsticks.find(each => each.name === "AP poll"); return [a, b, c].map(team => [found.places[team], found.shown[team]]); };
out.places = [await places("all"), await places("Big Ten")];
delete kept.files[`polls-2026-${report.week}`];

// A corrected result changes the ranking, which was kept until then.
const key = "college-games-2026", rows = JSON.parse(fs.readFileSync(new URL(key + ".json", pack))).rows, game = rows.find(each => each.week === 10 && each.conference && each.conf[0] === "Big Ten");
game.score = [...game.score].reverse();
read = rows;
published[key] = { state: "ok", etag: "newer", size: 9, checked: Date.now() };
await ask("refresh", "college");
const [fixed] = await timed("Big Ten");
out.corrected = JSON.stringify(fixed.columns) !== JSON.stringify(ten.columns);

// A schedule kept by an earlier version has no conferences: everyone and the SEC can be ranked until it is replaced.
kept.files[key] = { version: layoutOf(key), etag: "x", rows: rows.map(({ conf, ...each }) => each) };
const old = await open();
out.old = [(await old("report", "college")).groups, (await old("groupRanking", "college", "all")).rows.length];
published[key] = { state: "ok", etag: "x", size: 9, checked: Date.now() };
await old("refresh", "college");
out.replaced = [kept.files[key].extras === extrasOf(key), (await old("report", "college")).groups.length];
process.stdout.write(JSON.stringify(out));
process.exit(0);
