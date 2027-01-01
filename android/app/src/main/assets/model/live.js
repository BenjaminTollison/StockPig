/* Scores of games under way, from ESPN's scoreboard. They are only shown: nothing here reaches the
   kept results, so training, tests, accuracy, rankings and plans never see them. ESPN doesn't document
   the feed, so whatever isn't exactly as expected is left out. */

const DAY = 86400000;
/** How long a game counts as due without a result, and how long ESPN's final score may stand in for ours. */
const DUE = DAY, KEEP = 4 * DAY;
const eastern = new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York", year: "numeric", month: "2-digit", day: "2-digit" });

/** A game to follow is {id, kickoff, final, teams, espn, sides, by}: our home and away team, ESPN's number for the game, and both teams as ESPN's `by` names them. */
const waiting = (games, kept, now) => games.filter(game => !game.final && game.kickoff <= now && now - game.kickoff < DUE && !kept[game.id]?.stop);

/** The day to ask ESPN about, as it writes it, or null when no game is due or under way. Days are Eastern. */
export function dayOf(games, kept, now) {
  const due = waiting(games, kept, now);
  return due.length ? eastern.format(Math.max(...due.map(game => game.kickoff))).replace(/\D/g, "") : null;
}

const ORDINALS = ["", "1st", "2nd", "3rd", "4th"];
const quarter = period => (period <= 4 ? `${ORDINALS[period]} quarter` : period === 5 ? "overtime" : `overtime ${period - 4}`);
const PAUSES = { STATUS_DELAYED: "delayed", STATUS_RAIN_DELAY: "delayed", STATUS_SUSPENDED: "suspended", STATUS_POSTPONED: "postponed", STATUS_CANCELED: "canceled", STATUS_FORFEIT: "forfeited" };

/** One game's status in words, or null when it can't be read. */
function read(event, game, at) {
  const [{ competitors, status }] = event.competitions, { name, state, completed } = status.type, { period } = status;
  const scores = game.sides.map(side => competitors.filter(each => String(each.team[game.by]) === side));
  // Both teams have to be the ones we list: a number alone could be reused or wrong.
  if (competitors.length !== 2 || scores.some(found => found.length !== 1)) return null;
  const score = scores.map(([{ score }]) => (/^\d{1,3}$/.test(score) ? Number(score) : NaN)), known = !score.some(Number.isNaN);
  const entry = { at, kickoff: game.kickoff, teams: game.teams, espn: game.espn, score: null, live: false, over: false, stop: false };
  if (!["pre", "in", "post"].includes(state) || !Number.isInteger(period) || period < 0) return null;
  if (name in PAUSES) {
    const begun = period > 0 && known && !/POSTPONED|CANCELED|FORFEIT/.test(name);
    return { ...entry, live: begun, score: begun ? score : null, text: PAUSES[name] + (begun ? `, ${quarter(period)}` : ""), stop: /POSTPONED|CANCELED|FORFEIT/.test(name) };
  }
  if (state === "pre") return { ...entry, text: "not started yet" };
  if (!known) return null;
  if (state === "post") return completed === true ? { ...entry, score, over: true, stop: true, text: period > 4 ? "final, after overtime" : "final" } : null;
  if (period < 1) return null;
  const clock = /^\d{1,2}:\d\d$/.test(status.displayClock) && !/^0?0:00$/.test(status.displayClock) ? `, ${status.displayClock} left` : "";
  return { ...entry, score, live: true, text: name === "STATUS_HALFTIME" ? "halftime" : name === "STATUS_END_PERIOD" ? `end of ${period <= 4 ? "the " : ""}${quarter(period)}` : quarter(period) + clock };
}

/** ESPN's answer as {game id: entry}. Throws when it isn't a scoreboard at all. */
export function readScores(answer, games, at) {
  if (!Array.isArray(answer?.events)) throw new Error("ESPN's scoreboard isn't usable.");
  const found = {}, events = new Map(answer.events.map(event => [String(event?.id), event]));
  for (const game of games) {
    if (game.final || !events.has(game.espn)) continue;
    try {
      const entry = read(events.get(game.espn), game, at);
      if (entry) found[game.id] = entry;
    } catch { /* This game's part isn't as expected. */ }
  }
  return found;
}

/** What is still worth showing: not once our own source has the result, or changed the day, the teams or which is at home. */
export function stillGood(kept, games, now) {
  const listed = new Map(games.map(game => [game.id, game]));
  return Object.fromEntries(Object.entries(kept).filter(([id, { at, kickoff, teams, espn }]) => {
    const game = listed.get(id);
    return game && !game.final && game.kickoff === kickoff && game.espn === espn && String(game.teams) === String(teams) && now - at < KEEP;
  }));
}
