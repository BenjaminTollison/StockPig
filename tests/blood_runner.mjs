// Runs the Blood planner the way the phone app does.
// stdin: a JSON list of [export name, request, repeats]. stdout: a list of {reply, ms}, where ms
// is the median time of the repeats, JSON reading and writing included.
import fs from "node:fs";

const wasm = fs.readFileSync(process.argv[2] ?? new URL("../blood/stockpig.wasm", import.meta.url));
const engine = (await WebAssembly.instantiate(wasm, {})).instance.exports;
engine.__wasm_call_ctors?.();

function run(name, text) {
  const input = new TextEncoder().encode(text);
  const at = engine.blood_alloc(Math.max(input.length, 1), 16) >>> 0;
  if (!at) throw new Error("out of memory");
  new Uint8Array(engine.memory.buffer, at, input.length).set(input);
  for (let room = 1 << 20; ; ) {
    const out = engine.blood_alloc(room, 16) >>> 0;
    if (!out) throw new Error("out of memory");
    const n = Number(engine[name](at, input.length, out, room));
    // Look at memory again: the call may have grown it, which detaches older views.
    const reply = n <= room && new TextDecoder().decode(new Uint8Array(engine.memory.buffer, out, n));
    engine.blood_free(out, room);
    if (n > room) { room = n; continue; }
    engine.blood_free(at, Math.max(input.length, 1));
    return reply;
  }
}

const answers = [];
for (const [name, request, repeats = 1] of JSON.parse(fs.readFileSync(0, "utf8"))) {
  const text = typeof request === "string" ? request : JSON.stringify(request);
  const times = [];
  let reply;
  for (let i = 0; i < repeats; i++) {
    const start = performance.now();
    reply = run(name, text);
    times.push(performance.now() - start);
  }
  times.sort((a, b) => a - b);
  answers.push({ reply: JSON.parse(reply), ms: times[repeats >> 1] });
}
process.stdout.write(JSON.stringify(answers));
