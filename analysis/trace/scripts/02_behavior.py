import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from load import *
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
r = load_runs(); t = load_traces()
A = MAIN_AGENT + ["L6","L40"]
ta = t[t.setup.isin(A)]
ra = r[r.setup.isin(A)]

print("== per-run tool use (agent setups, means) ==")
x = ra.groupby("setup").agg(runs=("run_id","size"), turns=("turns","mean"), calls=("total_tool_calls","mean"),
    search=("n_search","mean"), read=("n_read_chunks","mean"), corpus=("n_corpus_details","mean"),
    med_calls=("total_tool_calls","median"))
x["calls_per_turn"] = ra.groupby("setup").apply(lambda d: (d.total_tool_calls/(d.turns-1).clip(lower=1)).mean())
print(x.round(2).to_string())

print("\n== search_type share of search calls ==")
s = ta[ta.tool_name=="search"]
print(pd.crosstab(s.setup, s.search_type.fillna("default(None)"), normalize="index").mul(100).round(1).to_string())
print("\n== confidence usage ==")
print(pd.crosstab(s.setup, s.confidence.fillna("none"), normalize="index").mul(100).round(1).to_string())
print("\n== top_k requested ==")
print(s.groupby("setup").top_k.describe()[["mean","50%","min","max"]].to_string())
print(pd.crosstab(s.setup, s.top_k.fillna(-1).astype(int)).to_string())

print("\n== parallel calls per turn (max and mean of calls in a turn) ==")
pt = ta.groupby(["setup","run_id","turn"]).size().rename("k").reset_index()
print(pt.groupby("setup").k.agg(["mean","median","max"]).round(2).to_string())
print("share of turns with >=2 calls:", pt.assign(par=pt.k>=2).groupby("setup").par.mean().round(2).to_dict())

print("\n== query length (words) ==")
s = s.assign(qwords=s["query"].fillna("").str.split().str.len())
print(s.groupby("setup").qwords.describe()[["mean","50%","max"]].round(1).to_string())

print("\n== exact duplicate searches within a run (query+type) ==")
d = s.assign(key=s["query"].str.lower().str.strip()+"|"+s.search_type.fillna("")).groupby(["setup","run_id"]).key.agg(lambda k: len(k)-k.nunique())
print(d.groupby("setup").agg(["sum","mean", lambda v:(v>=2).sum()]).to_string())

print("\n== read_chunks window and position ==")
rc = ta[ta.tool_name=="read_chunks"].copy()
rc["win"] = rc.read_chunks_end - rc.read_chunks_start + 1
rc["first_chunk"] = rc.read_chunks_start==1
print(rc.groupby("setup").agg(n=("win","size"), win_mean=("win","mean"), win_med=("win","median"),
      starts_at_1=("first_chunk","mean"), tok_mean=("result_token_count","mean")).round(2).to_string())

print("\n== corpus_details ==")
cd = ta[ta.tool_name=="corpus_details"]
print(cd.groupby("setup").agg(n=("run_id","size"), per_run=("run_id", lambda v: len(v)/v.nunique()), tok=("result_token_count","mean"), docs=("n_docs","mean")).round(1).to_string())

print("\n== tool-result tokens by tool (share of all tool output tokens) ==")
tok = ta.groupby(["setup","tool_name"]).result_token_count.sum().unstack(fill_value=0)
print(tok.div(tok.sum(axis=1), axis=0).mul(100).round(1).to_string())
print("mean tool-output tokens per run:", (tok.sum(axis=1)/ra.groupby("setup").size()).round(0).to_dict())

print("\n== errors ==")
e = t[t.is_error]
print(e.groupby(["setup","tool_name"]).size().to_string())
print(e[["run_id","tool_name","search_type","top_k","query","read_chunks_start","read_chunks_end","result_token_count"]].to_string())
