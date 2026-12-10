#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
const DK_APP_DIR = process.env.DK_APP_DIR || path.resolve('Deployable-Knowledge');
const { t: getActiveCrossEncoder } = await import(pathToFileURL(path.join(DK_APP_DIR, 'build/server/chunks/registry.js')).href);

const [inPath, outPath] = process.argv.slice(2);
const payload = JSON.parse(fs.readFileSync(inPath, 'utf8'));
const ce = getActiveCrossEncoder();
console.log(`DK full-union scorer: ${ce.id}, queries=${payload.diag_queries.length}`);

const out = {};
let done = 0;
const t0 = Date.now();
for (const q of payload.diag_queries) {
	const allCids = [...q.union_cids, ...q.extra_gold_cids];
	const passages = allCids.map((cid) => payload.chunk_texts[cid] ?? '');
	const scores = await ce.predict(q.query, passages);
	out[q.query_id] = {
		union_cids: q.union_cids,
		extra_gold_cids: q.extra_gold_cids,
		union_scores: scores.slice(0, q.union_cids.length),
		extra_gold_scores: scores.slice(q.union_cids.length)
	};
	done += 1;
	if (done % 50 === 0 || done === payload.diag_queries.length) {
		console.log(`[dk-ettin] ${done}/${payload.diag_queries.length} (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
	}
}
fs.writeFileSync(outPath, JSON.stringify(out));
console.log(`Wrote ${outPath}`);
