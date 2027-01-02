// Runs the phone's quarterback rules for tests/test_quarterbacks.py: one answer per set of choices.
import fs from "node:fs";
import * as quarterbacks from "../android/app/src/main/assets/model/quarterbacks.js";

const asked = JSON.parse(fs.readFileSync(0)), rows = { passing: [], charts: [], injuries: [] };
for (const [key, columns] of Object.entries(asked.files)) rows[key.split("-")[1]].push(...await quarterbacks.readQuarterbacks(key, async () => columns));
const known = quarterbacks.known(rows.passing, rows.charts, rows.injuries);
console.log(JSON.stringify(asked.chosen.map(chosen => quarterbacks.addPoints(known, asked.games, asked.target, asked.settings, asked.from, chosen))));
