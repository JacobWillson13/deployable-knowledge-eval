#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
const DK_APP_DIR = process.env.DK_APP_DIR || path.resolve('Deployable-Knowledge');
const { t: getActiveCrossEncoder } = await import(pathToFileURL(path.join(DK_APP_DIR, 'build/server/chunks/registry.js')).href);

const [inPath, outPath] = process.argv.slice(2);
const payload = JSON.parse(fs.readFileSync(inPath, 'utf8'));
const ce = getActiveCrossEncoder();
console.log(`Loaded cross-encoder: ${ce.id} (${ce.name}), queries=${payload.diag_queries.length}`);

const out = {};
let done = 0;
const t0 = Date.now();
for (const q of payload.diag_queries) {
	const unionCids = q.union_cids;
	const extraCids = q.extra_gold_cids;
	const allCids = [...unionCids, ...extraCids];
	const passages = allCids.map((cid) => payload.chunk_texts[cid] ?? '');
	const scores = await ce.predict(q.query, passages);

	// Rank ONLY unionCids (matching exact current hybrid candidate pool!)
	const unionScored = unionCids
		.map((cid, idx) => ({ cid, score: scores[idx], origIdx: idx }))
		.sort((a, b) => b.score - a.score || a.origIdx - b.origIdx);
	const rankByCid = new Map();
	unionScored.forEach((item, r) => rankByCid.set(item.cid, r + 1));

	const scoreByCid = {};
	allCids.forEach((cid, idx) => {
		scoreByCid[cid] = scores[idx];
	});

	const goldResults = {};
	for (const gc of Object.keys(q.sem_ranks)) {
		goldResults[gc] = {
			score: scoreByCid[gc] ?? null,
			rank: rankByCid.get(gc) ?? null,
			in_union: rankByCid.has(gc),
			top1_score: unionScored[0]?.score ?? null,
			top5_score: unionScored[4]?.score ?? null,
			union_size: unionScored.length
		};
	}
	out[q.query_id] = goldResults;
	done += 1;
	if (done % 50 === 0 || done === payload.diag_queries.length) {
		const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
		console.log(`[${ce.id}] ${done}/${payload.diag_queries.length} (${elapsed}s)`);
	}
}

fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + '\n');
console.log(`Wrote ${outPath}`);
