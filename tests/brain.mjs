// The phone's model/brain.js with a made-up phone around it: storage in memory, the files shipped with
// the app and no network. `phone.grow` stands in for the forests' workers.
import fs from "node:fs";

export const assets = new URL("../android/app/src/main/assets/", import.meta.url), pack = new URL("../android/pack/", import.meta.url);
export const kept = { files: {}, held: {}, models: {}, settings: {} }, broken = new Set(), phone = { onWrite() {}, grow: null };
let asked = 0;
const later = answer => { const request = {}; setImmediate(() => answer(request)); return request; };
const good = (request, value) => { request.result = value; request.onsuccess(); };
const kinds = kind => ({
  getAllKeys: () => later(request => good(request, Object.keys(kept[kind]))),
  put: (value, key) => { kept[kind][key] = structuredClone(value); phone.onWrite(key, value); },
  delete: key => { delete kept[kind][key]; },
  get: key => later(request => broken.has(key) ? (request.error = new Error("Failed to read"), request.onerror()) : good(request, kept[kind][key])),
});
globalThis.indexedDB = { open: () => later(request => good(request, {
  transaction() { const change = { objectStore: kinds }; setImmediate(() => change.oncomplete?.()); return change; },
})) };
globalThis.fetch = async path => {
  const name = String(path);
  if (name.startsWith("/remote/")) return { json: async () => ({ state: "failed", problem: "no connection", checked: 0 }) };
  const file = name.endsWith("stockpig.wasm") ? new URL("../blood/stockpig.wasm", import.meta.url) : new URL(name.replace("../pack/", ""), pack);
  return { arrayBuffer: async () => fs.readFileSync(file), json: async () => JSON.parse(fs.readFileSync(file)) };
};
console.warn = () => {};

globalThis.onmessage = null;
const waiting = new Map();
globalThis.postMessage = message => {
  if (message.hire) {
    message.port.onmessage = ({ data: { id, job } }) => message.port.postMessage({ id, result: phone.grow(job) });
    return;
  }
  if (message.fire || message.progress) return;
  const { resolve, reject } = waiting.get(message.id);
  if (message.error) reject(new Error(message.error)); else resolve(message.result);
};
/** The brain as after the app was opened again: it reads everything kept anew. */
export async function open() {
  await import(new URL(`model/brain.js?${++asked}`, assets));
  const hear = globalThis.onmessage;
  return (name, ...args) => new Promise((resolve, reject) => { const id = ++asked; waiting.set(id, { resolve, reject }); hear({ data: { id, name, args } }); });
}
