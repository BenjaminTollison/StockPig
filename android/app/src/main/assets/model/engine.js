/* The Blood module: the forest, team form, ratings, win chances and season plans. */

let blood = null;

export async function start(bytes) {
  blood = (await WebAssembly.instantiate(bytes, {})).instance.exports;
  blood.__wasm_call_ctors?.();
}

/** Lends typed arrays to a call and copies back what it wrote into the `written` ones. */
function call(name, args, written = []) {
  const lent = args.map(arg => {
    if (!ArrayBuffer.isView(arg)) return null;
    const at = blood.blood_alloc(Math.max(arg.byteLength, 1), 16) >>> 0;
    if (!at) throw new Error("The phone doesn't have enough free memory for this.");
    new Uint8Array(blood.memory.buffer, at, arg.byteLength).set(new Uint8Array(arg.buffer, arg.byteOffset, arg.byteLength));
    return at;
  });
  try {
    const result = blood[name](...args.flatMap((arg, i) => lent[i] === null ? [arg] : [lent[i], arg.length]));
    for (const arg of written) {
      const at = lent[args.indexOf(arg)];
      new Uint8Array(arg.buffer, arg.byteOffset, arg.byteLength).set(new Uint8Array(blood.memory.buffer, at, arg.byteLength));
    }
    return result;
  } finally {
    args.forEach((arg, i) => lent[i] === null || blood.blood_free(lent[i], Math.max(arg.byteLength, 1)));
  }
}

/** A planner call: JSON in, JSON out. */
export function plan(name, request) {
  const input = new TextEncoder().encode(JSON.stringify(request));
  let room = 1 << 16;
  for (;;) {
    const out = new Uint8Array(room);
    const length = Number(call("stockpig_" + name, [input, out], [out]));
    if (length <= room) {
      const reply = JSON.parse(new TextDecoder().decode(out.subarray(0, length)));
      if (!reply.ok) throw new Error(reply.data.error);
      return reply.data;
    }
    room = length;
  }
}

export function form(team, known, played, weights, teams, minimum) {
  const out = new Float64Array(played.length).fill(NaN);
  call("stockpig_form", [team, known, played, weights, BigInt(teams), BigInt(minimum), out], [out]);
  return out;
}

export function ratings(order, home, team, opponent, points, teams, target, penalty, halfLife) {
  const out = new Float64Array(order.length).fill(NaN), solution = new Float64Array(2 + 2 * teams);
  call("stockpig_ratings",
    [BigInt64Array.from(order, BigInt), home, team, opponent, points, BigInt(target), penalty, halfLife, out, solution],
    [out, solution]);
  return { ratings: out, solution };
}

/** Six numbers per game: home and away chances, then each side's 80% range. */
export function chances(home, away, errorHome, errorAway, past) {
  const out = new Float64Array(6 * home.length);
  if (home.length) call("stockpig_chances", [home, away, errorHome, errorAway, past, out], [out]);
  return out;
}

/** Grows a forest and answers `asked`. With `keep`, also returns the trees for predict(). */
export function grow({ x, y, asked, rules, keep }) {
  const inputs = x.length / y.length, count = rules.trees;
  const out = new Float64Array(asked.length / inputs), importance = new Float64Array(inputs);
  // A tree has at most one leaf per min_leaf rows, and one node fewer inside it.
  const room = keep ? count * 2 * Math.ceil(y.length / rules.minLeaf) : 0;
  const number = new Float64Array(room), link = new Uint32Array(2 * room), sizes = new Uint32Array(keep ? count : 0);
  const nodes = Number(call("stockpig_grow",
    [x, y, asked, BigInt(rules.seed), 0n, BigInt(count), BigInt(rules.minLeaf), BigInt(rules.looksAt), out, importance, number, link, sizes],
    [out, importance, number, link, sizes]));
  return {
    predicted: out.map(total => total / count), importance: importance.map(total => total / count),
    trees: keep ? { number: number.slice(0, nodes), link: link.slice(0, 2 * nodes), sizes } : null,
  };
}

export function predict(trees, asked, inputs) {
  const out = new Float64Array(asked.length / inputs);
  if (out.length) call("stockpig_predict", [trees.number, trees.link, trees.sizes, asked, out], [out]);
  return out;
}
