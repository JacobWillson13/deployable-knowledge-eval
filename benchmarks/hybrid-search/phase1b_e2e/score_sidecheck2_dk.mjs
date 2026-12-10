#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
const DK_APP_DIR = process.env.DK_APP_DIR || path.resolve('Deployable-Knowledge');
const { t: getActiveCrossEncoder } = await import(pathToFileURL(path.join(DK_APP_DIR, 'build/server/chunks/registry.js')).href);

const [inPath, outPath] = process.argv.slice(2);
const payload = JSON.parse(fs.readFileSync(inPath, 'utf8'));
const ce = getActiveCrossEncoder();
const out = {};
for (const item of payload.items) {
	const passages = item.union_cids.map((cid) => payload.chunk_texts[cid] ?? '');
	const scores = await ce.predict(item.question, passages);
	const order = item.union_cids.map((_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b);
	out[item.qid] = order.slice(0, 15).map((i) => item.union_cids[i]);
}
fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + '\n');
console.log(`Wrote ${outPath} (${Object.keys(out).length} NL questions)`);
