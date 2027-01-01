// Runs the phone's comparison of training settings on the trials given on stdin, for tests/test_backtest.py.
import fs from "node:fs";
import * as engine from "../android/app/src/main/assets/model/engine.js";
import { compare } from "../android/app/src/main/assets/model/backtest.js";

const { trials, base, tried = 0 } = JSON.parse(fs.readFileSync(0));
await engine.start(fs.readFileSync(new URL("../blood/stockpig.wasm", import.meta.url)));
process.stdout.write(JSON.stringify(compare(trials.map((games, id) => ({ id, settings: {}, games })), trial => trial.id === base, tried)));
