/* What the phone keeps: downloaded games, tested weeks, trained models and settings. A write either
   happens whole or not at all, so closing the app midway leaves the last good copy. If the phone
   loses power just after one, that piece can come back unreadable. Reading it then fails, which is
   not the same as nothing being kept: each caller decides what to do without it. */

const KINDS = ["files", "held", "models", "settings"];
let database = null;

const finished = request => new Promise((resolve, reject) => {
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(request.error);
});

export async function open() {
  const request = indexedDB.open("stockpig", 1);
  request.onupgradeneeded = () => KINDS.forEach(kind => request.result.createObjectStore(kind));
  database = await finished(request);
}

export const keys = kind => finished(database.transaction(kind).objectStore(kind).getAllKeys());
export class Unreadable extends Error {}

/** Undefined when nothing is kept. A read can fail for a moment, so it is tried three times. */
export async function get(kind, key) {
  for (let tries = 1; ; tries++) {
    try {
      return await finished(database.transaction(kind).objectStore(kind).get(key));
    } catch (problem) {
      if (tries === 3) throw new Unreadable(`${kind} ${key}: ${problem}`);
      await new Promise(done => setTimeout(done, 50 * tries));
    }
  }
}
/** What `get` finds, or `instead` when it can't be read. */
export const getOr = (kind, key, instead) => get(kind, key).catch(problem => {
  if (!(problem instanceof Unreadable)) throw problem;
  console.warn("unreadable", problem.message);
  return instead;
});
/** All that can be read, one at a time, so that one unreadable piece doesn't hide the others. */
export async function all(kind) {
  const found = [];
  for (const key of await keys(kind)) {
    const value = await getOr(kind, key);
    if (value !== undefined) found.push(value);
  }
  return found;
}

function write(kind, work) {
  return new Promise((resolve, reject) => {
    const change = database.transaction(kind, "readwrite", { durability: "strict" });
    change.oncomplete = () => resolve();
    change.onerror = change.onabort = () => reject(change.error || new Error("The phone couldn't save this."));
    work(change.objectStore(kind));
  });
}
export const put = (kind, key, value) => write(kind, store => store.put(value, key));
export const remove = (kind, gone) => write(kind, store => gone.forEach(key => store.delete(key)));
