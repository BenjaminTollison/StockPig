// Trains with the most extreme settings the app allows, then draws every page from what came out, with
// the real model/brain.js and app.js. Forests are real but small. For tests/test_phone_settings.py.
// argv: the league and the moment: regular, postseason, later (two more seasons) or optimize.
import fs from "node:fs";
import { assets, kept, open as openBrain, pack, phone } from "./brain.mjs";
import { open as openPage } from "./page.mjs";

const [league, moment] = process.argv.slice(2), nfl = league === "nfl", DAY = 86_400_000;
const engine = await import(new URL("model/engine.js", assets)), { layoutOf } = await import(new URL("model/files.js", assets));
phone.grow = job => engine.grow({ ...job, rules: { ...job.rules, trees: 1 } });
const shipped = key => JSON.parse(fs.readFileSync(new URL(key + ".json", pack))).rows;
const keep = (key, rows) => { kept.files[key] = { version: layoutOf(key), etag: "x", rows }; };

// ---------------------------------------------------------------- seasons that aren't on this computer, copied from ones that are
const now = { regular: nfl ? "2026-12-31T12:00Z" : "2026-10-20T12:00Z", postseason: nfl ? "2026-01-13T12:00Z" : "2026-12-31T12:00Z", later: "2028-12-31T12:00Z", optimize: "2026-12-31T12:00Z" }[moment];
const season = Number(now.slice(0, 4)) - (now[5] === "0"), later = moment === "later";
const copied = { 2026: 2024, 2027: 2025, 2028: 2026 };
if (nfl) {
  const games = shipped("nfl-games"), plays = [2020, 2021, 2022, 2023, 2024, 2025, 2026].flatMap(year => shipped("nfl-plays-" + year));
  const as = (year, source) => games.filter(game => game.season === source).map(game => ({
    ...game, season: year, game_id: game.game_id.replace(/^\d+/, year), gameday: game.gameday.replace(/^\d+/, old => Number(old) + year - source) }));
  let rows = later ? [...games.filter(game => game.season < 2026), ...Object.entries(copied).flatMap(([year, source]) => as(Number(year), source))] : games;
  // After the 2025 season's Wild Card round.
  if (moment === "postseason") rows = games.filter(game => game.season < 2025 || (game.season === 2025 && game.week <= 20)).map(game => game.season === 2025 && game.week === 20 ? { ...game, home_score: null, away_score: null } : game);
  keep("nfl-games", rows);
  for (let year = 2016; year <= season; year++) {
    const played = rows.filter(game => game.season === year && game.home_score !== null);
    keep("nfl-plays-" + year, played.flatMap((game, i) => [game.home_team, game.away_team].map((team, side) => [game.game_id, team, ...plays[(97 * i + 31 * side + year) % plays.length].slice(2)])));
  }
} else {
  for (let year = 2017; year <= season; year++) {
    const source = later && copied[year] || (year < 2023 ? 2023 + (year - 2017) % 3 : year), id = old => old > 0 ? old * 100 + year - 2000 : old;
    let games = shipped("college-games-" + source).map(game => ({ ...game, id: id(game.id), season: year, start: game.start && game.start + (year - source) * 364 * DAY }));
    let plays = shipped("college-plays-" + source).map(([game, , ...rest]) => [id(game), year, ...rest]);
    if (moment === "regular" && year === season) {
      games = games.filter(game => game.bowl === undefined).map(game => game.start < Date.parse(now) ? game : { ...game, completed: false, score: [null, null] });
      const over = new Set(games.filter(game => game.completed).map(game => game.id));
      plays = plays.filter(([game]) => over.has(game));
    }
    // So that the predictions shipped with the app don't answer for the forests here.
    if (moment === "optimize" && year === 2024) { const game = plays.find(row => row[7]); game[5] += 1; games.find(each => each.id === game[0]).score[0] += 1; }
    keep("college-games-" + year, games);
    keep("college-plays-" + year, plays);
  }
}
const ahead = Date.parse(now) - Date.now(), Real = Date;
globalThis.Date = class extends Real { constructor(...when) { if (when.length) super(...when); else super(Real.now() + ahead); } static now() { return Real.now() + ahead; } };

// ---------------------------------------------------------------- every page
const ask = await openBrain(), other = nfl ? "college" : "nfl", wrong = /couldn't be|undefined|NaN|\[object|\b(false|null)\b/;
/** The page, asking the real worker about this league. */
const start = () => openPage(new Proxy({}, { get: (_, name) => async (who, tell, ...rest) => {
  if (who === other) throw new Error("Not in this test.");
  return name === "refresh" ? { changed: false, problem: null, checked: Date.now() } : ask(name, ...(who === undefined ? [] : [who]), ...rest);
} }), Date.parse(now));
const waited = async (page, done) => { for (let i = 0; i < 4000 && !done(page.text()); i++) await new Promise(next => setTimeout(next, 5)); return page.text(); };

async function drawn(page) {
  const problems = [], slow = {}, look = name => { const found = wrong.exec(page.text()); if (found) problems.push([name, page.text().slice(Math.max(found.index - 90, 0), found.index + 160)]); };
  const timed = async (name, act) => { const from = performance.now(); await act(); slow[name] = Math.max(slow[name] || 0, Math.round(performance.now() - from)); };
  const list = label => page.all(e => e.tag === "label" && e.children[0] === label)[0]?.children[1].children.map(option => [option.attributes.value, option.textContent]) || [];
  await timed("scores", () => page.tab(league));
  const first = page.text();
  look("scores");
  let weeks = 0;
  for (const [year] of list("Season")) {
    await timed("season", () => page.choose("Season", year));
    for (const [week, name] of list("Week")) { await timed("week", () => page.choose("Week", week)); weeks++; look(`${year} ${name}`); }
  }
  await timed("rankings", () => page.press("Team rankings"));
  look("rankings");
  await timed("survival", () => page.press("Survival report"));
  look("survival");
  const survival = page.text();
  look("settings " + (await page.gear() && ""));
  return { problems, slow, weeks, first: first.slice(0, 400), survival: survival.slice(0, 300) };
}

const out = [];
if (moment === "optimize") {
  // Here the fewer games a forest learned from, the further off it is, so the search ends at an early season.
  const plain = phone.grow;
  phone.grow = job => { const grown = plain(job); return { ...grown, predicted: grown.predicted.map(points => points + 60_000 / job.y.length) }; };
  await ask("saveSettings", league, { lookback_games: 3, first_season: 2025 });
  await ask("train", league);
  const page = await start();
  await page.tab(league);
  await page.gear();
  const within = (e, test) => e?.children ? [...(test(e) ? [e] : []), ...e.children.flatMap(each => within(each, test))] : [];
  const field = test => within(page.find(e => e.attributes.id === "settings-" + league), test)[0];
  const button = name => field(e => e.tag === "button" && e.textContent.trim() === name), press = name => button(name).events.click({ stopPropagation() {} });
  field(e => e.tag === "input" && e.attributes.max === "30").events.input({ target: { value: "8" } });
  field(e => e.tag === "label" && /earlier seasons\. Large/.test(e.textContent)).children[0].events.change({ target: { checked: true } });
  press("Optimize");
  await waited(page, text => /Searched in|couldn't/.test(text) || button("Start"));
  if (button("Start")) press("Start");
  const said = await waited(page, text => /Searched in|couldn't/.test(text)), best = await ask("best", league);
  press("Use these settings");
  press("Save");
  await waited(page, text => /Saved\. Press Train/.test(text));
  const used = structuredClone(kept.settings[league]);
  press("Train");
  await waited(page, text => button("Start") || /Trained in/.test(text));
  if (button("Start")) press("Start");
  await waited(page, text => /Trained in/.test(text));
  const report = await ask("report", league);
  out.push({ said: /Searched in/.test(said), tried: best.trials.map(trial => trial.settings.first_season), best: best.trials.reduce((a, b) => (b.error < a.error ? b : a)).settings, settings: used, used: report.used, errors: report.errors.length, ...(await drawn(await start())) });
} else {
  const ends = nfl ? [4, 40].flatMap(history_games => [1, 40].flatMap(half_life_games => [1, 6].map(train_seasons => ({ history_games, half_life_games, train_seasons }))))
    : [3, 15].flatMap(lookback_games => [2018, season].map(first_season => ({ lookback_games, first_season })));
  const defaults = nfl ? { history_games: 24, half_life_games: 6, train_seasons: 3 } : { lookback_games: 8, first_season: 2024 };
  for (const settings of later ? [defaults, ...(nfl ? [] : [{ lookback_games: 8, first_season: 2018 }])] : ends) {
    await ask("saveSettings", league, settings);
    await ask("train", league);
    const report = await ask("report", league);
    out.push({ settings, used: report.used, season: report.season, week: report.week, errors: report.errors.length, ...(await drawn(await start())) });
  }
}
process.stdout.write(JSON.stringify(out));
process.exit(0);
