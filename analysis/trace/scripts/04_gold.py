import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from load import *
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
r = load_runs(); t = load_traces(); g = load_gold()
# corrected score
r["score_c"] = r.score
r.loc[r.run_id.isin(["G1:p2:v2_33","G2:p2:v2_33","G5:p1:v2_33"]),"score_c"] = 1.0
r = r[r.run_id!="G3:p1:v2_05"]

facts = g.groupby(["question_id","key_fact"]).gold_chunk_id.apply(set).reset_index()
facts["fid"] = facts.groupby("question_id").cumcount()
GQ = sorted(facts.question_id.unique())
print("gold questions:", len(GQ), "facts with chunk evidence:", len(facts))

tg = t[t.question_id.isin(GQ)].copy()
# per run: set of chunks seen (any tool), seen via search, first turn seen
rows=[]
for run_id, d in tg.groupby("run_id"):
    qid = d.question_id.iloc[0]
    seen_any=set(); seen_s=set(); first={}
    for _,c in d.sort_values(["turn","call_index_in_turn"]).iterrows():
        ids=set(c.returned_chunk_ids)
        if c.tool_name=="search": seen_s|=ids
        for i in ids:
            first.setdefault(i,(c.turn,c.tool_name,c.search_type))
        seen_any|=ids
    for _,f in facts[facts.question_id==qid].iterrows():
        hit_any = bool(f.gold_chunk_id & seen_any)
        hit_s = bool(f.gold_chunk_id & seen_s)
        ft = min([first[i] for i in f.gold_chunk_id if i in first], default=None, key=lambda x:x[0])
        rows.append(dict(run_id=run_id, question_id=qid, fid=f.fid, hit_any=hit_any, hit_search=hit_s,
                         first_turn=ft[0] if ft else None, first_tool=ft[1] if ft else None, first_type=ft[2] if ft else None,
                         n_seen=len(seen_any)))
F = pd.DataFrame(rows).merge(r[["run_id","setup","score_c","mode"]], on="run_id")
F.to_csv("out/fact_retrieval.csv", index=False)

print("\n== gold-fact retrieval rate (fact's evidence chunk appeared in any tool result) ==")
S = F.groupby("setup").agg(fact_seen=("hit_any","mean"), via_search=("hit_search","mean"), chunks_seen=("n_seen","mean")).round(3)
runlvl = F.groupby(["setup","run_id"]).agg(all_seen=("hit_any","all"), score=("score_c","first")).reset_index()
S["runs_all_facts_seen"] = runlvl.groupby("setup").all_seen.mean().round(3)
S["score_on_gold_qs"] = runlvl.groupby("setup").score.mean().round(3)
print(S.to_string())

print("\n== miss attribution on gold questions (run level) ==")
runlvl["cls"] = np.select([runlvl.score>=0.999, ~runlvl.all_seen, runlvl.all_seen],
                          ["full_score","short+evidence_missing","short+evidence_seen"], default="")
print(pd.crosstab(runlvl.setup, runlvl.cls).to_string())

print("\n== where first seen (agent setups): tool / search type ==")
Fa = F[(F["mode"]=="agent") & F.hit_any]
print(pd.crosstab(Fa.setup, Fa.first_tool.fillna("")+":"+Fa.first_type.fillna(""), normalize="index").mul(100).round(1).to_string())
print("\nfirst turn seen (median/mean):")
print(Fa.groupby("setup").first_turn.agg(["median","mean"]).round(2).to_string())

print("\n== per-question fact-seen rate: default (D4,D5) vs agent (G1,G5) vs Gemma default (D1) vs G9 ==")
q = F.groupby(["question_id","setup"]).hit_any.mean().unstack()[["D1","D4","D5","G1","G2","G5","G6","G9"]].round(2)
print(q.to_string())

# per-search-call hit analysis on gold questions
print("\n== per search call: did it return any gold chunk for its question; gold rank ==")
gold_by_q = g.groupby("question_id").gold_chunk_id.apply(set).to_dict()
sc = tg[tg.tool_name=="search"].copy()
def rank(row):
    gs = gold_by_q[row.question_id]
    for i,c in enumerate(row.returned_chunk_ids):
        if c in gs: return i+1
    return np.nan
sc["gold_rank"] = sc.apply(rank, axis=1)
sc["hit"] = sc.gold_rank.notna()
sc["n_gold_in"] = sc.apply(lambda r_: len(set(r_.returned_chunk_ids)&gold_by_q[r_.question_id]), axis=1)
sc["stype"] = sc.search_type.fillna("cfg_default")
out = sc.groupby(["setup","stype"]).agg(n=("hit","size"), hit_rate=("hit","mean"), gold_per_call=("n_gold_in","mean"), med_rank=("gold_rank","median")).round(2)
print(out[out.n>=5].to_string())
sc.to_pickle("out/search_calls_gold.pkl")
