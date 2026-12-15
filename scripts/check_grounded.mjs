#!/usr/bin/env node
// Run the aulvero agent's own answer checker on every chosen / rejected answer of
// scripts/build_grounded_data.py --stage candidates, the way Agent.grounded() does
// (aulvero-agent src/agent.ts):
//   abstains(text)                 -> "abstained"
//   copiesSource(text, context)    -> "copied"   (the agent quotes the sources instead)
//   verify(text, documents, known) -> "verified" when nothing is unsupported, something is kept
//                                     and the opening sentence was not dropped; else "unsupported"
// It also fails if the prompt strings in agent_strings.json are not, word for word, in the
// agent's compiled dist/agent.js.
//
//   node scripts/check_grounded.mjs --agent ~/aulvero-agent data/grounded/v1
import { createReadStream, readFileSync, writeFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const ai = args.indexOf("--agent");
if (ai < 0 || args.length < 3) {
  console.error("usage: check_grounded.mjs --agent <aulvero-agent dir> <data dir>");
  process.exit(2);
}
const agentDir = resolve(args[ai + 1]);
const dataDir = resolve(args.filter((_, i) => i !== ai && i !== ai + 1)[0]);
const g = await import(pathToFileURL(join(agentDir, "dist/grounding.js")));
const { splitSentences } = await import(pathToFileURL(join(agentDir, "dist/text.js")));

// 1. the prompt wording must be the agent's
const agentJs = readFileSync(join(agentDir, "dist/agent.js"), "utf8");
const strings = JSON.parse(readFileSync(join(dataDir, "agent_strings.json"), "utf8"));
let drift = 0;
for (const [lang, t] of Object.entries(strings)) {
  for (const key of ["system", "instruction", "stricter"]) {
    const s = t[key].replace("{date}", "${date}");
    if (!agentJs.includes(s)) {
      console.error(`DRIFT ${lang}.${key}: not found in dist/agent.js:\n  ${s}`);
      drift++;
    }
  }
  if (!g.abstains(t.abstain)) {
    console.error(`DRIFT ${lang}.abstain "${t.abstain}" is not recognised by abstains()`);
    drift++;
  }
}
if (drift) process.exit(1);

// 2. every answer through the checker
function judge(text, ex) {
  if (!text) return "empty";
  if (g.abstains(text)) return "abstained";
  const documents = ex.sources.map((s) => ({ kind: s.kind, title: s.title, text: s.text, url: "" }));
  const context = { text: "", sources: documents, passages: ex.sources.map((s) => ({ text: s.text })), documents };
  if (g.copiesSource(text, context)) return "copied";
  const v = g.verify(text, documents, ex.question);
  const lead = splitSentences(text.replace(/^\s*\d+[.)]\s/gm, " "))[0];
  const leadDropped = v.dropped.length > 0 && v.dropped[0] === lead;
  return !v.unsupported.length && v.kept && !leadDropped ? "verified" : "unsupported";
}

const out = [];
const tally = {};
const rl = createInterface({ input: createReadStream(join(dataDir, "candidates.jsonl")), crlfDelay: Infinity });
for await (const line of rl) {
  if (!line.trim()) continue;
  const ex = JSON.parse(line);
  const r = { id: ex.id, chosen: judge(ex.chosen, ex), rejected: ex.rejected ? judge(ex.rejected, ex) : null };
  out.push(JSON.stringify(r));
  const key = `${ex.split} ${ex.answerable ? "answerable" : "unanswerable"} chosen=${r.chosen}`;
  tally[key] = (tally[key] ?? 0) + 1;
}
writeFileSync(join(dataDir, "checked.jsonl"), out.join("\n") + "\n");
console.log(`checked ${out.length} examples; prompt strings match dist/agent.js`);
for (const k of Object.keys(tally).sort()) console.log(`  ${k}: ${tally[k]}`);
