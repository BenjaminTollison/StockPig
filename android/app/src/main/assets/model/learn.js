/* Training, run only by the Train button: one forest to predict with, and one for every past week,
   grown from the games before it, whose misses are the errors behind the win chances. */

const VERSION = 1;

/** Names one refit by everything that decides its answers. The forest reads 32-bit inputs. */
async function fingerprint(rules, week) {
  const parts = [
    new TextEncoder().encode(JSON.stringify([VERSION, rules, week.x.length, week.y.length, week.asked.length])),
    new Uint8Array(Float32Array.from(week.x).buffer), new Uint8Array(week.y.buffer), new Uint8Array(Float32Array.from(week.asked).buffer),
  ];
  const all = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
  parts.reduce((at, part) => { all.set(part, at); return at + part.length; }, 0);
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", all));
  return Array.from(hash.subarray(0, 16), byte => byte.toString(16).padStart(2, "0")).join("");
}

/** What a training run would have to do now: known weeks cost nothing. */
export async function plan(lesson, known) {
  const names = await Promise.all(lesson.weeks.map(week => fingerprint(lesson.rules, week)));
  return { names, fresh: names.map((_, i) => i).filter(i => !known.has(names[i])) };
}

/**
 * Grows the forests. `grow` runs one job somewhere and `known` maps fingerprints to answers.
 * `keep(name, answers)` is awaited after every finished week, so a stopped run carries on where it
 * was. `progress(done, total)` hears about each finished forest. `final: false` only tests the past weeks.
 */
export async function train(lesson, known, { grow, keep, progress, workers = 2, final = true }) {
  const { names, fresh } = await plan(lesson, known);
  const total = fresh.length + final;
  let done = 0, forest = null;
  const jobs = [
    ...(final ? [async () => { forest = await grow({ ...lesson.final, asked: new Float64Array(0), rules: lesson.rules, keep: true }); }] : []),
    ...fresh.map(i => async () => {
      const { x, y, asked } = lesson.weeks[i], answers = (await grow({ x, y, asked, rules: lesson.rules })).predicted;
      known.set(names[i], answers);
      await keep(names[i], answers);
    }),
  ];
  progress(0, total);
  await Promise.all(Array.from({ length: workers }, async () => {
    for (let job; (job = jobs.shift());) {
      await job();
      progress(++done, total);
    }
  }));
  return { forest, answers: names.map(name => known.get(name)), names };
}

// ---------------------------------------------------------------- saved models: training.py

/** How each league's rows are made. A model made another way still predicts, but should be trained again. */
export const METHOD = { nfl: 2, college: 3 };

/** Whether a saved model knows no result from this week or later. */
export const mayPredict = (record, season, week, ahead) =>
  (record.season < season || (record.season === season && record.week <= week)) && !ahead.some(id => id in record.results);

export const describe = {
  nfl: s => `${s.history_games} games back, half weight after ${s.half_life_games} games, ${s.train_seasons} earlier season${s.train_seasons > 1 ? "s" : ""}`,
  college: s => `${s.lookback_games} games back, from ${s.first_season}`,
};

const count = (n, what) => `${what}: ${n} game${n > 1 ? "s" : ""}.`;
const seasonOf = value => value.split(" ")[0];

/** What has changed since a model was trained, in plain sentences. Empty when nothing has. */
export function outOfDate(league, record, settings, results) {
  const least = values => values.reduce((low, value) => !low || seasonOf(value) < low ? seasonOf(value) : low, "");
  const first = least(Object.values(record.results)), loaded = least(Object.values(results)), said = [];
  const current = Object.entries(results).filter(([, value]) => seasonOf(value) >= first);
  const fresh = current.filter(([id]) => !(id in record.results)).length;
  const corrected = current.filter(([id, value]) => id in record.results && record.results[id] !== value).length;
  const withdrawn = Object.entries(record.results).filter(([id, value]) => !(id in results) && seasonOf(value) >= loaded).length;
  if (fresh) said.push(count(fresh, "New results since you trained"));
  if (corrected) said.push(count(corrected, "Corrected scores since you trained"));
  if (withdrawn) said.push(count(withdrawn, "Results withdrawn since you trained").slice(0, -1) + " the model learned from.");
  if (!sameSettings(record.settings, settings)) said.push(`Settings changed since you trained: the predictions still use ${describe[league](record.settings)}.`);
  return said;
}

export const sameSettings = (a, b) => Object.keys(a).every(key => a[key] === b[key]);
