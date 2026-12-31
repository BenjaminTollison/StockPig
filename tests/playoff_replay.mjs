// Replays the schedule of the 2025 playoffs round by round, for tests/test_phone_model.py:
// the week the app would open on, and what it says between rounds.
import fs from "node:fs";
import { readColumns } from "../android/app/src/main/assets/model/files.js";
import * as nfl from "../android/app/src/main/assets/model/nfl.js";

const bytes = fs.readFileSync(process.argv[2]);
const file = { byteLength: bytes.length, slice: (from, to) => bytes.buffer.slice(bytes.byteOffset + from, bytes.byteOffset + (to ?? bytes.length)) };
const season = nfl.readGames(await readColumns(file, nfl.GAME_COLUMNS)).filter(game => game.season === 2025), found = [];
const at = games => { const week = nfl.defaultWeek(games, 2025), { waiting, over } = nfl.nextRound(games, 2025, week); found.push([week, waiting, over]); };
for (let week = 18; week <= 22; week++) {
  const played = season.filter(game => game.week <= week);
  at(played);
  if (week < 22) at([...played, ...season.filter(game => game.week === week + 1).map(game => ({ ...game, home_score: null, away_score: null }))]);
}
process.stdout.write(JSON.stringify(found));
