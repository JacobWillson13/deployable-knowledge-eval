#!/usr/bin/env node
/**
 * Part D.4 Step 4: One-change-at-a-time ablation on the 287 D.3 queries.
 * Modes:
 *   a_fp32_onnx    : swap model_quint8_avx2 -> fp32 onnx/model.onnx (keep CLS + max_length=512)
 *   b_mean_pooling : swap CLS pooling -> masked mean pooling (keep quint8_avx2 + max_length=512)
 *   c_trunc_7999   : swap max_length=512 -> 7999 (keep quint8_avx2 + CLS)
 */
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
const DK_APP_DIR = process.env.DK_APP_DIR || path.resolve('Deployable-Knowledge');
const DK_CACHE_DIR = process.env.DK_CACHE_DIR || path.resolve('cache');
const { AutoModel, AutoTokenizer } = await import(pathToFileURL(path.join(DK_APP_DIR, 'node_modules/@huggingface/transformers/dist/transformers.node.mjs')).href);

const [mode, inPath, outPath] = process.argv.slice(2);
const payload = JSON.parse(fs.readFileSync(inPath, 'utf8'));

const QUINT8_DIR = process.env.DK_ETTIN_QUINT8_DIR || path.join(DK_CACHE_DIR, 'transformersjs/cross-encoder/ettin-reranker-32m-v1');
const FP32_DIR = process.env.DK_ETTIN_FP32_DIR || path.join(DK_CACHE_DIR, 'hf_parity/ettin_fp32_model');
const HEAD_DIR = process.env.DK_ETTIN_HEAD_DIR || path.join(DK_CACHE_DIR, 'transformersjs/ettin-reranker-32m-v1/head');

const HIDDEN_SIZE = 384;
const LAYER_NORM_EPSILON = 1e-5;
const BATCH_SIZE = 8;

function readFloatTensor(filePath, name, expectedShape) {
	const bytes = fs.readFileSync(filePath);
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const headerLen = Number(view.getBigUint64(0, true));
	const dataStart = 8 + headerLen;
	const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, dataStart)));
	const desc = header[name];
	const [start, end] = desc.data_offsets;
	const n = expectedShape.reduce((a, b) => a * b, 1);
	const tv = new DataView(bytes.buffer, bytes.byteOffset + dataStart + start, end - start);
	const out = new Float32Array(n);
	for (let i = 0; i < n; i++) out[i] = tv.getFloat32(i * 4, true);
	return out;
}

const weights = {
	denseWeight: readFloatTensor(path.join(HEAD_DIR, 'dense.safetensors'), 'linear.weight', [HIDDEN_SIZE, HIDDEN_SIZE]),
	layerNormWeight: readFloatTensor(path.join(HEAD_DIR, 'layer-norm.safetensors'), 'norm.weight', [HIDDEN_SIZE]),
	layerNormBias: readFloatTensor(path.join(HEAD_DIR, 'layer-norm.safetensors'), 'norm.bias', [HIDDEN_SIZE]),
	outputWeight: readFloatTensor(path.join(HEAD_DIR, 'output.safetensors'), 'linear.weight', [1, HIDDEN_SIZE]),
	outputBias: readFloatTensor(path.join(HEAD_DIR, 'output.safetensors'), 'linear.bias', [1])[0]
};

function erf(value) {
	const sign = value < 0 ? -1 : 1;
	const abs = Math.abs(value);
	const scale = 1 / (1 + 0.3275911 * abs);
	const poly = ((((1.061405429 * scale - 1.453152027) * scale + 1.421413741) * scale - 0.284496736) * scale + 0.254829592) * scale;
	return sign * (1 - poly * Math.exp(-abs * abs));
}
const gelu = (v) => 0.5 * v * (1 + erf(v / Math.SQRT2));

function scoreHead(hiddenData, dims, attnMaskData, useMean) {
	const [batchSize, seqLen] = dims;
	const scores = [];
	for (let b = 0; b < batchSize; b++) {
		const pooled = new Float32Array(HIDDEN_SIZE);
		if (useMean) {
			let count = 0;
			for (let t = 0; t < seqLen; t++) {
				const m = Number(attnMaskData[b * seqLen + t]);
				if (m > 0) {
					count += 1;
					const base = (b * seqLen + t) * HIDDEN_SIZE;
					for (let i = 0; i < HIDDEN_SIZE; i++) pooled[i] += hiddenData[base + i];
				}
			}
			const denom = count > 0 ? count : 1;
			for (let i = 0; i < HIDDEN_SIZE; i++) pooled[i] /= denom;
		} else {
			const base = b * seqLen * HIDDEN_SIZE;
			for (let i = 0; i < HIDDEN_SIZE; i++) pooled[i] = hiddenData[base + i];
		}
		const dense = new Float32Array(HIDDEN_SIZE);
		for (let o = 0; o < HIDDEN_SIZE; o++) {
			const wo = o * HIDDEN_SIZE;
			let val = 0;
			for (let i = 0; i < HIDDEN_SIZE; i++) val += pooled[i] * weights.denseWeight[wo + i];
			dense[o] = gelu(val);
		}
		let mean = 0;
		for (let i = 0; i < HIDDEN_SIZE; i++) mean += dense[i];
		mean /= HIDDEN_SIZE;
		let variance = 0;
		for (let i = 0; i < HIDDEN_SIZE; i++) {
			const d = dense[i] - mean;
			variance += d * d;
		}
		variance /= HIDDEN_SIZE;
		const denom = Math.sqrt(variance + LAYER_NORM_EPSILON);
		let score = weights.outputBias;
		for (let i = 0; i < HIDDEN_SIZE; i++) {
			const norm = ((dense[i] - mean) / denom) * weights.layerNormWeight[i] + weights.layerNormBias[i];
			score += norm * weights.outputWeight[i];
		}
		scores.push(score);
	}
	return scores;
}

const modelDir = mode === 'a_fp32_onnx' ? FP32_DIR : QUINT8_DIR;
const modelFile = mode === 'a_fp32_onnx' ? 'model' : 'model_quint8_avx2';
const useMean = mode === 'b_mean_pooling';
const maxLength = mode === 'c_trunc_7999' ? 7999 : 512;

console.log(`Running ablation mode=${mode} modelDir=${modelDir} modelFile=${modelFile} useMean=${useMean} maxLength=${maxLength}`);

const tokenizer = await AutoTokenizer.from_pretrained(modelDir, { local_files_only: true });
const encoder = await AutoModel.from_pretrained(modelDir, {
	local_files_only: true,
	model_file_name: modelFile,
	dtype: 'fp32',
	device: 'cpu',
	session_options: { intraOpNumThreads: 6, interOpNumThreads: 1 }
});

const out = {};
let done = 0;
const t0 = Date.now();
for (const q of payload.diag_queries) {
	const passages = q.union_cids.map((cid) => payload.chunk_texts[cid] ?? '');
	const logits = [];
	for (let offset = 0; offset < passages.length; offset += BATCH_SIZE) {
		const batch = passages.slice(offset, offset + BATCH_SIZE);
		const queries = new Array(batch.length).fill(q.query);
		const inputs = await tokenizer(queries, {
			text_pair: batch,
			padding: true,
			truncation: true,
			max_length: maxLength
		});
		const output = await encoder(inputs);
		const hs = output.last_hidden_state;
		logits.push(...scoreHead(hs.data, hs.dims, inputs.attention_mask.data, useMean));
		hs.dispose();
		for (const t of Object.values(inputs)) t.dispose();
	}
	out[q.query_id] = { union_logits: logits };
	done += 1;
	if (done % 50 === 0 || done === payload.diag_queries.length) {
		console.log(`[${mode}] ${done}/${payload.diag_queries.length} (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
	}
}
fs.writeFileSync(outPath, JSON.stringify(out));
console.log(`Wrote ${outPath}`);
