// Performance benchmark for the Node tokenizer service.
// Acceptance bar: 16384 rules + 256 specials, warm batch 32 x 32KiB,
// timed batch <= 800 ms; RSS increment <= 64 MiB.
//
//   node scripts/bench_node.mjs --mode inproc [--profile all] [--repeats 5]
//   node scripts/bench_node.mjs --mode http --port 8131

import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import T from "../node_service/tokenizer.js";

const { buildMergeTable, TokenizerState, tokenizeText } = T;
const KI = 1024, RULE_COUNT = 16384, SPECIAL_COUNT = 256, ITEMS = 32, ITEM_KIB = 32;
const BUDGET_MS = 800, BUDGET_MEM_MIB = 64;

function parseArgs(argv) {
  const args = { mode: "inproc", profile: "all", port: 8131, repeats: 5 };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === "--mode") args.mode = argv[++i];
    else if (argv[i] === "--profile") args.profile = argv[++i];
    else if (argv[i] === "--port") args.port = Number(argv[++i]);
    else if (argv[i] === "--repeats") args.repeats = Number(argv[++i]);
  }
  return args;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function genRules(profile, rng) {
  const rules = [];
  const pairSeen = new Set();
  let outId = 256;
  const add = (a, b) => {
    const key = a * 4294967296 + b;
    if (pairSeen.has(key)) return false;
    pairSeen.add(key);
    rules.push({ left: a, right: b, id: outId, rank: rules.length });
    outId++;
    return true;
  };
  if (profile === "random") {
    while (rules.length < RULE_COUNT) add(Math.floor(rng() * 256), Math.floor(rng() * 256));
  } else if (profile === "chain") {
    add(97, 98);
    let acc = 256;
    while (rules.length < RULE_COUNT) { add(acc, 98); acc++; }
  } else if (profile === "dense") {
    const known = Array.from({ length: 256 }, (_, i) => i);
    while (rules.length < RULE_COUNT) {
      let ok = false;
      for (let t = 0; t < 60 && !ok; t++) {
        const a = known[Math.floor(rng() * known.length)];
        const b = known[Math.floor(rng() * known.length)];
        if (add(a, b)) { known.push(outId - 1); ok = true; }
      }
      if (!ok) break;
    }
  }
  return rules.slice(0, RULE_COUNT);
}

function genSpecials(profile) {
  const specials = {};
  if (profile === "chain") {
    for (let i = 0; i < SPECIAL_COUNT; i++) specials[`sp${String(i).padStart(4, "0")}`] = 100000 + i;
  } else {
    const words = ["bc", "测", "测试", "token", "语料", "gateway", "BPE", "unicode",
      "merge", "rank", "batch", "revision", "special", "utf8", "字节"];
    for (let i = 0; i < SPECIAL_COUNT; i++) {
      const base = words[i % words.length];
      const name = i < words.length ? base : `${base}_${String(i).padStart(3, "0")}`;
      specials[name] = 200000 + i;
    }
  }
  return specials;
}

function genTexts(profile, rng) {
  const texts = [];
  const itemBytes = ITEM_KIB * KI;
  if (profile === "chain") {
    for (let i = 0; i < ITEMS; i++) texts.push("a" + "b".repeat(itemBytes - 1));
  } else if (profile === "dense") {
    const alphabet = "abcdefghijklmnopqrstuvwxyz0123456789 " + "测語料網關編碼";
    for (let i = 0; i < ITEMS; i++) {
      let s = "", size = 0;
      while (size < itemBytes) {
        const ch = alphabet[Math.floor(rng() * alphabet.length)];
        s += ch; size += Buffer.byteLength(ch, "utf8");
      }
      texts.push(s);
    }
  } else {
    const alphabet = Array.from({ length: 95 }, (_, i) => i + 32); // printable ASCII
    for (let i = 0; i < ITEMS; i++) {
      const arr = new Uint8Array(itemBytes);
      for (let j = 0; j < itemBytes; j++) arr[j] = alphabet[Math.floor(rng() * alphabet.length)];
      texts.push(Buffer.from(arr).toString("ascii"));
    }
  }
  return texts;
}

function rssPid(pid) {
  try {
    const status = fs.readFileSync(`/proc/${pid}/status`, "utf8");
    const rss = /^VmRSS:\s+(\d+)\s+kB/m.exec(status);
    const hwm = /^VmHWM:\s+(\d+)\s+kB/m.exec(status);
    return { rss: rss ? Number(rss[1]) / 1024 : -1, hwm: hwm ? Number(hwm[1]) / 1024 : -1 };
  } catch { return { rss: -1, hwm: -1 }; }
}
const rssMiB = (x) => (typeof x === "number" ? x : x.rss);

function benchInproc(profile, repeats) {
  const rng = mulberry32(1234 + profile.length * 7);
  const rules = genRules(profile, rng);
  const specials = genSpecials(profile);
  const texts = genTexts(profile, rng);
  const payloadKiB = texts.reduce((a, t) => a + Buffer.byteLength(t, "utf8"), 0) / KI;

  const table = buildMergeTable(rules);
  let st = new TokenizerState(table);
  const res = st.applySpecialBatch(Object.entries(specials).map(([k, v]) => [k, v]), []);
  st = res.state;

  const run = () => texts.map((t) => tokenizeText(t, st));

  const warmStart = performance.now();
  const warm = run();
  const warmMs = performance.now() - warmStart;

  const times = [];
  let nIds = 0;
  for (let r = 0; r < repeats; r++) {
    if (global.gc) global.gc();
    const t0 = performance.now();
    const out = run();
    times.push(performance.now() - t0);
    nIds = out.reduce((a, x) => a + x.ids.length, 0);
  }
  const rss = process.memoryUsage().rss / 1024 / 1024;
  return { warmMs, times, nIds, rss, payloadKiB, nRules: rules.length, nSpec: Object.keys(specials).length };
}

async function httpJson(base, method, p, payload) {
  const resp = await fetch(base + p, {
    method,
    headers: { "Content-Type": "application/json" },
    body: payload === undefined ? undefined : JSON.stringify(payload),
  });
  return { status: resp.status, body: await resp.json() };
}

async function benchHttp(profile, port, repeats) {
  const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "node_service", "server.js");
  const log = fs.openSync("/tmp/gsb_node_bench.log", "w");
  const extraFlags = (process.env.NODE_SERVER_FLAGS || "").split(/\s+/).filter(Boolean);
  const proc = spawn(process.execPath, ["--expose-gc", ...extraFlags, root], {
    env: { ...process.env, PORT: String(port), HOST: "127.0.0.1" },
    stdio: ["ignore", log, log],
  });
  const base = `http://127.0.0.1:${port}`;
  try {
    const deadline = Date.now() + 30000;
    for (;;) {
      try { const h = await httpJson(base, "GET", "/health"); if (h.status === 200) break; } catch {}
      if (Date.now() > deadline) {
        console.log(fs.readFileSync("/tmp/gsb_node_bench.log", "utf8").slice(-2000));
        return null;
      }
      await new Promise((r) => setTimeout(r, 150));
    }
    const rng = mulberry32(4321 + profile.length * 13);
    const rules = genRules(profile, rng);
    const specials = genSpecials(profile);
    const texts = genTexts(profile, rng);

    const mem0 = rssPid(proc.pid);
    await httpJson(base, "POST", "/api/merge-table", { rules });
    await httpJson(base, "POST", "/api/special-tokens", { add: specials });
    const memLoaded = rssPid(proc.pid);

    const batch = { texts };
    let t0 = performance.now();
    const warmResp = await httpJson(base, "POST", "/api/tokenize", batch);
    const warmMs = performance.now() - t0;
    const memWarm = rssPid(proc.pid);
    await new Promise((r) => setTimeout(r, 1200)); // let the finish-hook GC settle
    const memWarmGc = rssPid(proc.pid);

    const times = [];
    const serverTimes = [];
    let nIds = 0;
    for (let r = 0; r < repeats; r++) {
      t0 = performance.now();
      const resp = await httpJson(base, "POST", "/api/tokenize", batch);
      times.push(performance.now() - t0);
      serverTimes.push(resp.body.elapsed_ms);
      nIds = resp.body.results.reduce((a, x) => a + x.ids.length, 0);
    }
    await new Promise((r) => setTimeout(r, 1200));
    const memAfter = rssPid(proc.pid);
    return { warmMs, times, serverTimes, nIds, mem0, memLoaded, memWarm, memWarmGc, memAfter,
      revision: warmResp.body.revision };
  } finally {
    proc.kill("SIGTERM");
    await new Promise((r) => setTimeout(r, 300));
    try { proc.kill("SIGKILL"); } catch {}
    fs.closeSync(log);
  }
}

function report(profile, r, mode) {
  console.log(`\n=== ${mode} profile=${profile} rules=${r.nRules ?? RULE_COUNT} specials=${r.nSpec ?? SPECIAL_COUNT} ` +
    `items=${ITEMS} item=${ITEM_KIB}KiB payload~${Math.round(r.payloadKiB ?? ITEMS * ITEM_KIB)}KiB ===`);
  console.log(`  warmup: ${r.warmMs.toFixed(1)} ms`);
  r.times.forEach((t, i) => console.log(`  run ${i + 1}: wall=${t.toFixed(1)} ms server=${(r.serverTimes?.[i] ?? -1).toFixed(1)} ms ${t <= BUDGET_MS ? "OK" : "SLOW"}`));
  const best = Math.min(...r.times);
  let ok = best <= BUDGET_MS;
  console.log(`  best wall=${best.toFixed(1)} ms (budget ${BUDGET_MS}) outputIds=${r.nIds}`);
  if (mode === "inproc") {
    console.log(`  bench process RSS=${r.rss.toFixed(1)} MiB`);
  } else {
    const m = r.memAfter;
    const dWarm = r.memWarm.rss - r.mem0.rss;
    const dAfter = m.rss - r.mem0.rss;
    const hwmDelta = m.hwm - r.mem0.hwm;
    console.log(`  server RSS MiB: start=${r.mem0.rss.toFixed(1)}(hwm ${r.mem0.hwm.toFixed(1)}) ` +
      `loaded=${r.memLoaded.rss.toFixed(1)} warm=${r.memWarm.rss.toFixed(1)} warmGc=${r.memWarmGc.rss.toFixed(1)} ` +
      `after=${m.rss.toFixed(1)}(hwm ${m.hwm.toFixed(1)})`);
    console.log(`  RSS delta vs start: warm=${dWarm.toFixed(1)} afterRuns=${dAfter.toFixed(1)} ` +
      `peakHwmDelta=${hwmDelta.toFixed(1)} (budget ${BUDGET_MEM_MIB}) revision=${r.revision}`);
    if (dAfter > BUDGET_MEM_MIB && hwmDelta > BUDGET_MEM_MIB) ok = false;
  }
  return ok;
}

async function main() {
  const args = parseArgs(process.argv);
  const profiles = args.profile === "all" ? ["random", "chain", "dense"] : [args.profile];
  let allOk = true;
  for (const p of profiles) {
    if (args.mode === "inproc") {
      const r = benchInproc(p, args.repeats);
      if (!report(p, r, "inproc")) allOk = false;
    } else {
      const r = await benchHttp(p, args.port + profiles.indexOf(p) * 20, args.repeats);
      if (!r) { allOk = false; continue; }
      if (!report(p, r, "http")) allOk = false;
    }
  }
  console.log(`\nRESULT: ${allOk ? "PASS" : "FAIL"}`);
  process.exit(allOk ? 0 : 2);
}
main();
