/* The model's order of the teams beside the actual one. rankings.py and espn_polls.py are the reference. */

/** Places from 1; equal values share the lowest (`"min"`) or the average place. Unknown values get null. */
function places(values, higher, method = "min") {
  const known = values.filter(value => value !== null && !Number.isNaN(value));
  return values.map(value => {
    if (value === null || Number.isNaN(value)) return null;
    const ahead = known.filter(other => higher ? other > value : other < value).length;
    const equal = known.filter(other => other === value).length;
    return ahead + (method === "min" ? 1 : (equal + 1) / 2);
  });
}

const rounded = value => Math.round(value * 1e9) / 1e9;

/** The model's order from the predicted points of every pairing: rankings.order_teams(). */
export function orderTeams({ teams, sides }, predicted) {
  const at = new Map(teams.map((team, i) => [team, i])), n = teams.length, points = teams.map(() => new Array(n).fill(0));
  // Every pairing is played twice, once at each home.
  sides.forEach(([team, other], i) => { points[at.get(team)][at.get(other)] += Math.max(predicted[i], 0) / 2; });
  const others = i => teams.map((_, j) => j).filter(j => j !== i), mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
  const rows = teams.map((team, i) => {
    const scored = mean(others(i).map(j => points[i][j])), allowed = mean(others(i).map(j => points[j][i]));
    return {
      team, scored, allowed, margin: scored - allowed, beats: others(i).filter(j => rounded(points[i][j]) > rounded(points[j][i])).length,
      against: Object.fromEntries(others(i).map(j => [teams[j], [points[i][j], points[j][i]]])),
    };
  });
  for (const [place, column, higher] of [["offence_rank", "scored", true], ["defence_rank", "allowed", false], ["rank", "margin", true]]) {
    const found = places(rows.map(row => rounded(row[column])), higher);
    rows.forEach((row, i) => { row[place] = found[i]; });
  }
  return rows;
}

/** Each team's inputs with their rank and percentile. `counts` says whether higher (1) or lower (-1) is better. */
export function describe(stats, counts) {
  const teams = Object.keys(stats), out = Object.fromEntries(teams.map(team => [team, {}]));
  for (const [name, better] of [...Object.entries(counts.offence), ...Object.entries(counts.defence)]) {
    const values = teams.map(team => stats[team][name]), rank = places(values, better > 0), share = places(values, better < 0, "average");
    teams.forEach((team, i) => { out[team][name] = { value: values[i], rank: rank[i], percentile: 100 * share[i] / teams.length }; });
  }
  return out;
}

/** Records and places from finished games. A tie counts as half a win; equal records share a place. */
export function standings(games, teams) {
  const rows = teams.map(() => ({ wins: 0, losses: 0, ties: 0 })), at = new Map(teams.map((team, i) => [team, rows[i]]));
  for (const { home, away, score } of games) {
    for (const [team, margin] of [[home, score[0] - score[1]], [away, score[1] - score[0]]]) {
      const row = at.get(team);
      if (!row) continue;
      row[margin > 0 ? "wins" : margin < 0 ? "losses" : "ties"] += 1;
    }
  }
  const played = rows.map(row => row.wins + row.losses + row.ties);
  const place = places(rows.map((row, i) => played[i] ? (row.wins + row.ties / 2) / played[i] : null), true);
  return Object.fromEntries(teams.map((team, i) => [team, {
    record: `${rows[i].wins}-${rows[i].losses}${rows[i].ties ? "-" + rows[i].ties : ""}`,
    place: place[i],
  }]));
}

/** National ranks turned into the order among these teams; null is unranked. */
export const orderOf = (ranks, teams) => places(teams.map(team => ranks[team] ?? null), false);

/** Spearman's rank correlation over the teams with both ranks, or null if there is no order to compare. */
export function agreement(model, actual) {
  const both = model.map((rank, i) => [rank, actual[i]]).filter(pair => pair[0] !== null && pair[1] !== null);
  if (both.length < 3) return null;
  const [a, b] = [0, 1].map(k => places(both.map(pair => pair[k]), false, "average"));
  const middle = (both.length + 1) / 2, sum = (u, v) => u.reduce((total, value, i) => total + (value - middle) * (v[i] - middle), 0);
  return sum(a, a) && sum(b, b) ? sum(a, b) / Math.sqrt(sum(a, a) * sum(b, b)) : null;
}

export const POLLS = { cfp: "Playoff committee", ap: "AP Top 25" };

function poll(date, ranks) {
  const when = Date.parse(date);
  if (Number.isNaN(when) || !/(Z|[+-]\d\d:?\d\d)$/.test(date) || !Object.keys(ranks).length
    || !Object.entries(ranks).every(([team, rank]) => /^\d+$/.test(team) && Number.isInteger(rank) && rank > 0 && rank <= 200)) {
    throw new Error("ESPN's poll isn't usable.");
  }
  return { date, ranks };
}

/** ESPN's answer about a week: {polls}, or {same_as} for the bowls, which follow the last numbered week. */
export function readPolls(answer, season, week) {
  const polls = {};
  if (week <= 1) {
    if (answer.type === "ap") polls.ap = poll(answer.date, Object.fromEntries(answer.ranks.map(row => [row.team.$ref.split("/teams/")[1].split("?")[0], row.current])));
    return { polls };
  }
  for (const found of answer.rankings || []) {
    if (found.type in POLLS && found.season.year === season && found.occurrence.number === week) {
      polls[found.type] = poll(found.date, Object.fromEntries(found.ranks.map(row => [row.team.id, row.current])));
    }
  }
  const last = (answer.weekCounts || []).find(kind => String(kind.type) === "2")?.weekCount ?? week;
  return !Object.keys(polls).length && last > 1 && last < week ? { same_as: last } : { polls };
}

/** Only the polls published before the week's first kickoff. */
export const before = (polls, kickoff) => Object.fromEntries(Object.entries(polls).filter(([, found]) => kickoff !== null && Date.parse(found.date) < kickoff));
