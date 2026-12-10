import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from load import *
pd.set_option("display.width", 230); pd.set_option("display.max_rows", 200)
r = load_runs(); t = load_traces()
A = ["G1","G2","G3","G4","G5","L6","L40"]  # Vertex agent setups

print("== cache fraction and cost (Vertex agent) ==")
v = r[r.setup.isin(A)]
print(v.groupby("setup").agg(cache=("cache_frac","mean"), cost=("cost","mean"), cost_med=("cost","median"), cost_p90=("cost",lambda x:x.quantile(.9)),
     in_tok=("input_tokens","mean"), uncached=("uncached_input","mean"), think=("thinking_tokens","mean"), out=("output_tokens","mean")).round(3).to_string())
print("runs with cache_frac<0.3:", v[v.cache_frac<0.3][["run_id","turns","input_tokens","cached_tokens","cost"]].to_string())

print("\n== re-read attribution: tool results x number of later model calls ==")
# model calls = turns; tool results from turn j are in the prompt of calls j+1..T  => (T - j) re-reads
tt = t.merge(r[["run_id","turns","input_tokens"]], on="run_id")
tt["rereads"] = (tt.turns - tt.turn).clip(lower=0)
tt["attrib"] = tt.result_token_count * tt.rereads
att = tt[tt.setup.isin(A)].groupby(["setup","tool_name"]).attrib.sum().unstack(fill_value=0)
tot_in = r[r.setup.isin(A)].groupby("setup").input_tokens.sum()
share = att.div(tot_in, axis=0).mul(100).round(1)
share["residual(system+prompt+model text)"] = (100 - share.sum(axis=1)).round(1)
print(share.to_string())

print("\n== corpus_details cost: share of input tokens due to the title listing ==")
cd = tt[(tt.tool_name=="corpus_details") & tt.setup.isin(A)]
print("runs calling corpus_details:", cd.run_id.nunique(), "of", r[r.setup.isin(A)].shape[0])
print("by group, share of Vertex agent runs that list the corpus:")
x = r[r.setup.isin(A)].assign(cd=lambda d: d.n_corpus_details>0).groupby("group").cd.mean().round(2)
print(x.to_string())

print("\n== front-matter census pattern: runs with >=50 read_chunks, share starting at chunk 1 ==")
rc = t[t.tool_name=="read_chunks"].copy(); rc["s1"]=rc.read_chunks_start==1
k = rc.groupby("run_id").agg(n=("s1","size"), s1=("s1","mean"), docs=("read_chunks_doc_id","nunique")).reset_index().merge(r[["run_id","setup","question_id","score","cost","wall_time","stop_reason","turns"]], on="run_id")
big = k[k.n>=100].sort_values("n", ascending=False)
print(big.round(2).to_string(index=False))

print("\n== expensive / slow runs (Vertex agent, top 15 by cost) ==")
print(v.sort_values("cost",ascending=False)[["run_id","group","turns","total_tool_calls","n_search","n_read_chunks","cost","wall_time","score","stop_reason"]].head(15).to_string(index=False))
print("\ncost by question group (Vertex agent mean $):")
print(v.groupby(["group","setup"]).cost.mean().unstack().round(2).to_string())

print("\n== turn-cap runs ==")
tc = r[r.stop_reason=="turn_cap"]
print(tc[["run_id","turns","total_tool_calls","score","cost","wall_time"]].to_string(index=False))
