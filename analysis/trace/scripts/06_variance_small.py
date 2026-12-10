import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from load import *
pd.set_option("display.width", 230); pd.set_option("display.max_rows", 200)
r = load_runs(); t = load_traces()
r["score_c"]=r.score
r.loc[r.run_id.isin(["G1:p2:v2_33","G2:p2:v2_33","G5:p1:v2_33"]),"score_c"]=1.0

print("== pass-to-pass variance (two-pass setups) ==")
seen = t.groupby("run_id").returned_chunk_ids.apply(lambda s: set(x for l in s for x in l))
docs = t.groupby("run_id").returned_doc_ids.apply(lambda s: set(x for l in s for x in l))
rows=[]
for st in ["D1","D4","D5","G1","G2","G6"]:
    for q in sorted(r.question_id.unique()):
        a=f"{st}:p1:{q}"; b=f"{st}:p2:{q}"
        ra=r.set_index("run_id"); 
        if a not in ra.index or b not in ra.index: continue
        A=seen.get(a,set()); B=seen.get(b,set())
        jac=len(A&B)/len(A|B) if A|B else np.nan
        rows.append(dict(setup=st,q=q,dscore=abs(ra.loc[a,"score_c"]-ra.loc[b,"score_c"]), jac=jac,
                         dcalls=abs(ra.loc[a,"total_tool_calls"]-ra.loc[b,"total_tool_calls"]),
                         dturns=abs(ra.loc[a,"turns"]-ra.loc[b,"turns"])))
V=pd.DataFrame(rows)
print(V.groupby("setup").agg(mean_dscore=("dscore","mean"), share_gt_025=("dscore",lambda x:(x>0.25).mean()),
     chunk_jaccard=("jac","mean"), mean_dcalls=("dcalls","mean"), mean_dturns=("dturns","mean")).round(3).to_string())
print("corr(chunk jaccard, dscore) agent setups:", V[V.setup.isin(["G1","G2","G6"])][["jac","dscore"]].corr().iloc[0,1].round(3))

print("\n== where G6 passes diverge (first differing call) ==")
def sig(run):
    d=t[t.run_id==run].sort_values(["turn","call_index_in_turn"])
    return [(c.tool_name, (c.query or "").lower().strip() if c.tool_name=="search" else (c.read_chunks_doc_id or ""), c.search_type) for _,c in d.iterrows()]
div=[]
for q in sorted(r.question_id.unique()):
    a,b=sig(f"G6:p1:{q}"),sig(f"G6:p2:{q}")
    k=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b)))
    div.append(dict(q=q,first_diff_call=k, len1=len(a), len2=len(b), same_first=(a[:1]==b[:1])))
D=pd.DataFrame(div); print(D.first_diff_call.value_counts().sort_index().to_dict(), "| identical first call:", D.same_first.mean().round(2))
# same for G1
div=[]
for q in sorted(r.question_id.unique()):
    a,b=sig(f"G1:p1:{q}"),sig(f"G1:p2:{q}")
    k=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b)))
    div.append(k)
print("G1 first differing call index:", pd.Series(div).value_counts().sort_index().to_dict())

print("\n== Gemma argument hygiene ==")
s=t[t.tool_name=="search"]
s=s.assign(absurd_topk=s.top_k>100)
print("search calls with top_k > 100:", s.groupby("setup").absurd_topk.mean().round(2)[lambda x:x>0].to_dict())
rc=t[t.tool_name=="read_chunks"]; 
print("read_chunks error rate:", rc.groupby("setup").is_error.mean().round(3)[lambda x:x>0].to_dict())

print("\n== small models: how agent runs end ==")
for st in ["G7","G8","G6","G9","G1"]:
    d=r[r.setup==st]
    print(st, "calls dist:", d.total_tool_calls.clip(upper=6).value_counts().sort_index().to_dict(),
          "| runs with exactly 1 search & nothing else:", int(((d.total_tool_calls==1)&(d.n_search==1)).sum()), "/", len(d))
# first call of each run
fc=t.sort_values(["turn","call_index_in_turn"]).groupby("run_id").head(1)
print("\nfirst call tool by setup:")
print(pd.crosstab(fc.setup, fc.tool_name, normalize="index").mul(100).round(0).to_string())

print("\n== does seeing more chunks track score within agent setups (Spearman) ==")
r2=r.merge(seen.apply(len).rename("n_seen"), left_on="run_id", right_index=True, how="left")
from scipy.stats import spearmanr
for st in ["G1","G2","G4","G5","G6","G9","G7"]:
    d=r2[r2.setup==st]; rho=spearmanr(d.n_seen, d.score_c).statistic
    print(st, round(rho,2))

print("\n== G6 harmful-loop style runs: duplicate searches, score vs other pass ==")
s2=s.assign(key=s["query"].str.lower().str.strip()+"|"+s.search_type.fillna(""))
dup=s2.groupby("run_id").key.agg(lambda k:len(k)-k.nunique()).rename("dups")
x=r.merge(dup,left_on="run_id",right_index=True)
print(x[x.dups>=2][["run_id","dups","turns","total_tool_calls","score","wall_time","stop_reason"]].to_string(index=False))
V.to_csv("out/pass_variance.csv",index=False)
