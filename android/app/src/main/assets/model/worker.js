/* One of several workers that grow forests or read a download, so the page stays responsive. */

import * as engine from "./engine.js";
import { readColumns } from "./files.js";
import * as nfl from "./nfl.js";
import * as college from "./college.js";
import { readQuarterbacks } from "./quarterbacks.js";

const ready = fetch("../stockpig.wasm").then(answer => answer.arrayBuffer()).then(engine.start);
const LEAGUES = { nfl, college };

/** A published file on the server, read a range at a time. A new version midway is refused by the server. */
const remote = (key, etag, size) => ({
  byteLength: size,
  async slice(from, to = size) {
    const answer = await fetch(`/remote/${key}/bytes?from=${from}&to=${to}&etag=${encodeURIComponent(etag)}`);
    if (!answer.ok) throw new Error(`The download stopped (${answer.status}).`);
    const bytes = await answer.arrayBuffer();
    if (bytes.byteLength !== to - from) throw new Error("The download was cut short.");
    return bytes;
  },
});

const WORK = {
  grow: job => engine.grow(job),
  async read({ league, plays, key, etag, size }) {
    const passers = await readQuarterbacks(key, (...names) => readColumns(remote(key, etag, size), ...names));
    if (passers) return passers;
    const model = LEAGUES[league], columns = await readColumns(remote(key, etag, size), ...(plays ? [model.PLAY_COLUMNS] : [model.GAME_COLUMNS, model.GAME_EXTRAS]));
    return plays ? model.addUp(columns) : model.readGames(columns);
  },
};

// The page sends one message: the line to model/brain.js, which sends the jobs.
onmessage = ({ data: { port } }) => {
  port.onmessage = async ({ data: { id, name, job } }) => {
    try {
      await ready;
      port.postMessage({ id, result: await WORK[name](job) });
    } catch (error) {
      port.postMessage({ id, error: error.message || String(error) });
    }
  };
};
