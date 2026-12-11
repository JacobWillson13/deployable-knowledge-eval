# Upstream Issue Notes

---

## Issue 1: `withcatai/node-llama-cpp`

**Title:** `Gemma4ChatWrapper` formats multi-turn tool calls and tool responses incompatibly with Gemma 4's embedded GGUF `tokenizer.chat_template`

### Environment
- `node-llama-cpp`: `3.22.2` (also verified unchanged in `3.22.3` and `3.22.4`)
- Node.js: `v22.23.5` (`linux-arm64`, CUDA `13.0` on NVIDIA GB10)
- Model: `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (embedded `tokenizer.chat_template` using Gemma 4 `<|turn>`, `<|channel>thought`, `<|tool>`, `<|tool_call>`, and `<|tool_response>` control tokens)

### Minimal Reproduction
```js
import { Gemma4ChatWrapper, readGgufFileInfo, JinjaTemplateChatWrapper } from "node-llama-cpp";

const info = await readGgufFileInfo("./models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf");
const ggufTemplate = info.metadata.tokenizer.chat_template;

const history = [
  { type: "system", text: "You are a helpful assistant." },
  { type: "user", text: "Find the distributed consensus benchmark." },
  {
    type: "model",
    response: [
      { type: "segment", segmentType: "thought", text: "Let me search.", ended: true },
      {
        type: "functionCall",
        name: "search",
        params: { query: "distributed consensus benchmark" },
        result: '{"hits":1}',
        startsNewChunk: true
      }
    ]
  }
];
const functions = {
  search: {
    description: "Search corpus",
    params: { type: "object", properties: { query: { type: "string" } }, required: ["query"] }
  }
};

const wrapper = new Gemma4ChatWrapper();
console.log(wrapper.generateContextState({ chatHistory: history, availableFunctions: functions }).contextText);
```

### Expected vs. Actual
**Expected (rendered by the GGUF's embedded `tokenizer.chat_template` with `enable_thinking=true`, `preserve_thinking=true`, `add_generation_prompt=true`):**
```text
<bos><|turn>system
<|think|>
You are a helpful assistant.<|tool>declaration:search{description:<|"|>Search corpus<|"|>,parameters:{properties:{query:{type:<|"|>STRING<|"|>}},required:[<|"|>query<|"|>],type:<|"|>OBJECT<|"|>}}<tool|><turn|>
<|turn>user
Find the distributed consensus benchmark.<turn|>
<|turn>model
<|channel>thought
Let me search.
<channel|><|tool_call>call:search{query:<|"|>distributed consensus benchmark<|"|>}<tool_call|><|tool_response>response:search{value:<|"|>{"hits":1}<|"|>}<tool_response|><|channel>thought
```

**Actual (`Gemma4ChatWrapper` in `3.22.2` to `3.22.4`):**
1. **Double braces on tool-call arguments:** `settings.functions.call` sets `prefix: "<|tool_call>call:"` and `paramsPrefix: "{"` while `jsonDumps(params)` already emits `{...}`, producing `<|tool_call>call:search{{"query":"distributed consensus benchmark"}}<tool_call|>`.
2. **Plain XML `<tool_response>` tags instead of Gemma 4 special tokens:** `Gemma4ChatWrapper` inherits `ChatWrapper`'s default `functions.result` template (`\n<tool_response>\n...\n</tool_response>\n`), omitting `<|tool_response>response:search{value:<|"|>...<|"|>}<tool_response|>`.
3. **Missing Turn-2 `<|channel>thought\n` continuation and `reopenAfterFunctionCalls`:** After `<tool_response|>`, `Gemma4ChatWrapper` does not emit `<|channel>thought\n` when `isLastItem && this.reasoning` and does not set `settings.segments.thought.reopenAfterFunctionCalls = true`. On Turn 2+, Gemma 4 either generates unsegmented thought text directly into the user-visible output channel (bypassing `budgets.thoughtTokens`) or enters degenerate repetition loops.
4. **`JinjaTemplateChatWrapper` fallback also fails on Gemma 4's GGUF template:** `extractFunctionCallSettingsFromJinjaTemplate` tests `wipeFunctionCallIds: true` first (where `tc.get('id') == follow.get('tool_call_id')` evaluates `None == None` in Jinja and aliases tool responses) and misparses Gemma 4's `<|"|>` string delimiters, falling back to `functionCallMessageTemplate: "noJinja"` (`||call:`).

### Proposed Fix
1. In `Gemma4ChatWrapper`:
   - Fix `settings.functions.call` (`paramsPrefix: ""`, `suffix: LlamaText(new SpecialTokensText("<tool_call|>"))`) and serialize arguments/declarations with Gemma 4's `<|"|>` string delimiters (or delegate to the GGUF Jinja macro logic).
   - Override `settings.functions.result` to `prefix: LlamaText(new SpecialTokensText("<|tool_response>response:"), "{{functionName}}{value:")` and `suffix: LlamaText(new SpecialTokensText("}<tool_response|>"))` with `<|"|>`-wrapped values.
   - Set `settings.segments.thought.reopenAfterFunctionCalls = true` and emit `<|channel>thought\n` after trailing function results when `isLastItem && this.reasoning` (while keeping mid-turn budget-cutoff state reloads inside the open `<|turn>model\n` turn without closing `<turn|>\n`).
2. In `extractFunctionCallSettingsFromJinjaTemplate`: test `wipeFunctionCallIds: false` before `true` so templates matching `tc.get('id') == follow.get('tool_call_id')` do not collapse `None == None` across multiple tool calls.

---

## Issue 2: Deployable Knowledge

**Title:** Local Gemma 4 (`llamacpp`) degenerates or leaks raw `<|tool_call>` syntax when agent tools are enabled

### Environment
- Deployable Knowledge: `1.1.1` (SvelteKit + `node-llama-cpp@3.22.2`, CUDA backend on Linux `arm64`)
- Local chat model: `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`reasoning_budget: 8192`, `max_tokens: 4096`, `agent_max_turns: 6`)
- Related upstream issue: **[Issue 1: `node-llama-cpp` `Gemma4ChatWrapper` tool-call formatting](#issue-1--withcatainode-llama-cpp)**

### Minimal Reproduction
1. Load a multi-document PDF corpus in Deployable Knowledge and select local `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` with **Tools** enabled (`search`, `read_chunks`, `corpus_details`), `reasoning_budget = 8192`, `max_tokens = 4096`, `agent_max_turns = 6`.
2. Send a false-premise, unanswerable, or broad synthesis question (e.g., asking for a numeric threshold not reported in the target paper, or asking about a topic absent from the corpus so all 6 tool turns are used).
3. Observe Turn 2+ generation in `POST /sessions/[id]/messages`.

### Expected vs. Actual
- **Expected:** Clean multi-turn tool calls within the `8,192`-token per-turn thinking budget, followed by a grounded prose answer (or clean abstention/premise correction) once evidence is gathered or `agent_max_turns` is reached.
- **Actual:** In an 18-question pre-final pilot evaluation, `4/18` (`22%`) runs degenerated:
  - Runs hit `maxTokens = max_tokens + reasoning_budget = 12,288` output tokens in repetitive loops (`thinkingTokens = 0`, `outputTokens = 12,288`) because Turn 2+ lost `<|channel>thought` segmentation.
  - When all `6` tool turns were used and `runner.ts` set `options.tools = undefined` on Turn 7, Gemma 4 emitted raw `<|tool_call>call:search{...}<tool_call|>` / `call:search{...}` into the final assistant message.

### Root Causes
1. **Upstream wrapper mismatch (see Issue 1):** `node-llama-cpp`'s `Gemma4ChatWrapper` emits `<tool_response>` XML tags, double braces `{{...}}`, and omits `<|channel>thought\n` after tool results.
2. **`toChatHistory` in `src/lib/server/providers/llamacpp/llamacpp.ts`:**
   - Drops `message.reasoning_content` on prior assistant tool-call messages instead of restoring `{ type: 'segment', segmentType: 'thought', text: message.reasoning_content, ended: true }`.
   - Emits a separate `{ type: 'model', ... }` item per assistant message instead of consolidating consecutive tool-calling steps into one Gemma 4 `<|turn>model\n` turn.
3. **Cumulative vs. per-turn `thoughtTokens` budget:** `llamacpp.ts` passes `budgets: { thoughtTokens }` without `includeCurrentResponse: false`, causing `LlamaChat` to count prior turns' thought tokens against the current turn's budget when consolidated; combined with `effectiveMaxTokens = maxTokens + reasoningBudget`, untracked thoughts allow `12,288` output tokens of runaway generation.
4. **Tool-withdrawal boundary on Turn `maxTurns + 1`:** When `runner.ts` withdraws tools (`options.tools = undefined`), `turnBudgetNote` is appended to `system` (often `15K to 40K` tokens above the cursor, right below `TOOL-USE POLICY` which still instructs the model to call `search`), `llamacpp.ts` leaves the 6-shot `<|turn>model\n` tool chain open without masking `<|tool_call>` / `<tool_call|>`, and `runner.ts` `EMPTY_TURN_PROMPTS[0]` still says `"Use tools if you still need information"` even when `!toolsAvailable`.

### Proposed Fix
1. **Wrapper:** Until upstream Issue 1 is fixed in `node-llama-cpp`, select a `JinjaTemplateChatWrapper` subclass (`Gemma4GgufJinjaChatWrapper`) in `src/lib/server/providers/llamacpp/runtime.ts` for Gemma 4 GGUFs using `model.fileInfo.metadata.tokenizer.chat_template`, with `reopenAfterFunctionCalls: true` and mid-turn reload handling (`add_generation_prompt: !isMidAssistantTurn`).
2. **`llamacpp.ts`:**
   - Preserve `message.reasoning_content` as ended `thought` segments and merge consecutive `model` items in `toChatHistory`.
   - Pass `budgets: { thoughtTokens, includeCurrentResponse: false }` so each agent turn gets its configured `reasoningBudget`.
   - When `!functions` after prior `tool` messages (tools withdrawn at `agent_max_turns`), close the tool-gathering `model` turn with a concise user-turn instruction (`"All allocated tool turns have been used and tools are no longer available..."`) and mask `<|tool_call>` and `<tool_call|>` via `TokenBias.for(chat.model).set(..., 'never')`.
3. **`runner.ts`:** When `!toolsAvailable`, use `EMPTY_TURN_PROMPTS[1]` (`"Do not call any more tools"`) rather than `EMPTY_TURN_PROMPTS[0]`.

*(Pre-final pilot result on that 18-question suite: degenerate/leaked runs dropped from `4/18` to `0/18` while preserving `tools_off` behavior.)*

---

## Issue 3: Deployable Knowledge

**Title:** `GET /search` returns `HTTP 431 Request Header Fields Too Large` when ~205+ `documentIds` are selected

### Environment
- Deployable Knowledge: `1.1.1` (`@sveltejs/adapter-node` build running on Node.js `v22.23.5`, Linux `arm64`)
- Node.js default HTTP header limit: `http.maxHeaderSize = 16,384` bytes (`16 KiB`)

### Minimal Reproduction
```bash
# Generate 520 64-char hex document IDs (matching DK's SHA-256 documents.id format)
QUERY_IDS=$(python3 -c 'print("&".join(f"documentIds={i:064x}" for i in range(520)))')
curl -i "http://127.0.0.1:5173/search?query=benchmark&topK=5&${QUERY_IDS}"
```
Or in the UI / `SearchService.search(query, topK, documentIds)` (`src/lib/services/search.service.ts:6-10`), run a search scoped to a tag or selection containing `>= 210` documents (`520` documents produces a `40,040`-byte query string).

### Expected vs. Actual
- **Expected:** `HTTP/1.1 200 OK` with `{ "bm25": [...], "semantic": [...], "hybrid": [...] }`.
- **Actual:** `HTTP/1.1 431 Request Header Fields Too Large` rejected directly by Node's `node:http` parser (`HPE_HEADER_OVERFLOW`) before SvelteKit's `src/routes/(app)/search/+server.ts` handler executes, because each `&documentIds=<64-hex>` appends `77` bytes to the request target (`210 × 77 = 16,170` bytes + headers > `16,384` bytes; `520 × 77 = 40,040` bytes). By contrast, `POST /sessions/[id]/messages` sends `document_ids` in the JSON body and succeeds for arbitrarily large selections.

### Proposed Fix
1. In `src/routes/(app)/search/+server.ts`, extract shared search execution into a helper and export a `POST: RequestHandler` that reads `{ query, topK, documentIds }` from `await request.json()` (retaining `GET` for small or unfiltered requests).
2. In `src/lib/services/search.service.ts`, change `SearchService.search(query, topK, documentIds)` to send `POST /search` with `JSON.stringify({ query, topK, documentIds })` via `apiFetch`:
   ```ts
   export class SearchService {
   	static search(query: string, topK: number, documentIds: readonly string[] = []) {
   		return apiFetch<ApiSearchResults>(API_SEARCH, {
   			method: 'POST',
   			body: JSON.stringify({ query, topK, documentIds })
   		});
   	}
   }
   ```
