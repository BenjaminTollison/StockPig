// The phone app's page without a browser: a tiny stand-in for the document and for the model's worker,
// with the real planner.
import fs from "node:fs";
import vm from "node:vm";

const root = new URL("../", import.meta.url);

export class Element {
  constructor(tag) { this.tag = tag; this.attributes = {}; this.children = []; this.events = {}; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  addEventListener(name, act) { this.events[name] = act; }
  scrollIntoView() {}
  getBoundingClientRect() { return { left: 0, top: 0, width: 360, height: 190 }; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  get textContent() { return this.children.map(c => c instanceof Element ? c.textContent : String(c)).join(" "); }
  set textContent(value) { this.children = [value]; }
}
const find = (e, test) => !(e instanceof Element) ? null : test(e) ? e : e.children.map(c => find(c, test)).find(Boolean) || null;
export const settled = async () => { for (let i = 0; i < 20; i++) await new Promise(setImmediate); };

/** `answers` maps a question to its answer, an Error, or a function of the league and a progress reporter. */
export async function open(answers, now) {
  const body = new Element("body"), store = new Map(), timers = new Map(), questions = [], busy = [], look = { now: "phone" };
  for (const id of ["paper", "tab-nfl", "tab-college", "gear"]) { const e = new Element("div"); e.setAttribute("id", id); body.append(e); }
  let clock = now, ids = 0;
  class Clock extends Date { static now() { return clock; } }
  class Worker {
    async postMessage({ id, name, args }) {
      questions.push([name, ...args]);
      try {
        const answer = answers[name], reply = typeof answer === "function" ? await answer(args[0], (...progress) => this.onmessage({ data: { id, progress } }), ...args.slice(1)) : answer;
        if (reply instanceof Error) throw reply;
        this.onmessage({ data: { id, result: structuredClone(reply) } });
      } catch (error) { this.onmessage({ data: { id, error: error.message } }); }
    }
  }
  const page = {
    Element, Worker, Date: Clock, Intl, JSON, Math, Map, Set, WeakMap, WebAssembly, TextEncoder, TextDecoder, Uint8Array, performance, URL,
    console: { warn() {}, error() {} }, scrollY: 0, scrollTo() {},
    document: { visibilityState: "visible", getElementById: id => find(body, e => e.attributes.id === id), createElement: t => new Element(t), createElementNS: (_, t) => new Element(t) },
    localStorage: { getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) },
    katex: { render(tex, e) { e.append(tex); } },
    fetch: async path => ({ text: async () => fs.readFileSync(new URL("android/app/src/main/assets/" + path, root), "utf8"), arrayBuffer: async () => fs.readFileSync(new URL("blood/stockpig.wasm", root)) }),
    setTimeout: (act, wait) => { timers.set(++ids, { act, at: clock + wait }); return ids; }, clearTimeout: id => timers.delete(id),
    Phone: { busy: on => busy.push(on), appearance: () => look.now, setAppearance: value => { look.now = value; } },
  };
  page.window = page;
  vm.runInNewContext(fs.readFileSync(new URL("android/app/src/main/assets/app.js", root), "utf8"), page);
  const text = () => page.document.getElementById("paper").textContent.replace(/(win chances) [\d.]+ ms/g, "$1").replace(/ +/g, " ");
  const press = async name => {
    const button = find(page.document.getElementById("paper"), e => e.tag === "button" && e.textContent.trim() === name);
    if (!button) return false;
    button.events.click({ stopPropagation() {} });
    await settled();
    return true;
  };
  await new Promise(done => setTimeout(done, 50));
  await settled();
  const all = (e, test) => e instanceof Element ? [...(test(e) ? [e] : []), ...e.children.flatMap(c => all(c, test))] : [];
  return {
    all: test => all(page.document.getElementById("paper"), test),
    async choose(label, value) {
      all(page.document.getElementById("paper"), e => e.tag === "label" && e.children[0] === label)[0].children[1].events.change({ target: { value: String(value) } });
      await settled();
    },
    text, press, questions, busy, look, find: test => find(body, test), back: () => page.goBack(),
    async gear() { page.document.getElementById("gear").events.click(); await settled(); return text(); },
    bar: () => ["tab-nfl", "tab-college", "gear"].map(id => page.document.getElementById(id).attributes).map(a => a["aria-current"] ?? a["aria-pressed"]),
    async tab(name) { page.document.getElementById("tab-" + name).events.click(); await settled(); return text(); },
    async pass(ms) { clock += ms; for (const [id, t] of [...timers]) if (t.at <= clock) { timers.delete(id); t.act(); } await settled(); },
  };
}
