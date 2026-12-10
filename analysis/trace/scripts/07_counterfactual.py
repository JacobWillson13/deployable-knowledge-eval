import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from load import *
pd.set_option("display.width", 230)
r = load_runs(); t = load_traces()
F = pd.read_csv("out/fact_retrieval.csv")
A = ["G1","G2","G3","G4","G5"]

print("== turn-cap simulation: share of gold-evidenced facts first seen by turn k ==")
Fa = F[F.setup.isin(A+["G6","G9"])]
rows={}
for k in [1,2,3,4,6,8,10,20]:
    rows[k] = Fa.groupby("setup").apply(lambda d: ((d.hit_any)&(d.first_turn<=k)).mean()).round(3)
print(pd.DataFrame(rows).to_string())

print("\n== share of final chunk set already seen by turn k (all questions) ==")
ta=t[t.setup.isin(A)]
def frac_by(d,k):
    allc=set(x for l in d.returned_chunk_ids for x in l)
    early=set(x for l in d[d.turn<=k].returned_chunk_ids for x in l)
    return len(early)/len(allc) if allc else np.nan
out={}
for k in [3,6,10]:
    out[k]=ta.groupby(["setup","run_id"]).apply(lambda d: frac_by(d,k)).groupby("setup").mean().round(3)
print(pd.DataFrame(out).to_string())

print("\n== metadata-lookup reads: read_chunks starting at chunk 1 (Vertex agents) ==")
rc=t[(t.tool_name=="read_chunks")&t.setup.isin(A)]
s1=rc.read_chunks_start==1
print("calls:",len(rc)," chunk-1 reads:",int(s1.sum()), f"({s1.mean():.0%})", " chunk-1 window==1:", int((s1&(rc.read_chunks_end==1)).sum()))
print("tokens returned by chunk-1 reads:", int(rc[s1].result_token_count.sum()), "of", int(rc.result_token_count.sum()))
print("by group, chunk-1 read share:", rc.assign(s1=s1).groupby("group").s1.mean().round(2).to_dict())

print("\n== BM25 phrase/boolean intent vs gold hit (gold questions, Vertex agents) ==")
sc=pd.read_pickle("out/search_calls_gold.pkl")
b=sc[(sc.stype=="bm25")&sc.setup.isin(A)].copy()
b["intent"]=b["query"].str.contains('"')|b["query"].str.contains(r"\b(?:OR|AND)\b")
print(b.groupby("intent").agg(n=("hit","size"),hit=("hit","mean"),rank=("gold_rank","median")).round(2).to_string())

print("\n== discovery curves: distinct documents touched by turn (list questions) ==")
for q in ["v2_04","v2_05","v2_02"]:
    print(f"\n{q}")
    for run in [f"G1:p1:{q}",f"G5:p1:{q}",f"G2:p1:{q}",f"G9:p1:{q}",f"G6:p1:{q}",f"D4:p1:{q}"]:
        d=t[t.run_id==run]
        # docs touched via search results or read_chunks; exclude corpus_details listing
        d=d[d.tool_name!="corpus_details"]
        cum=[]; seen=set()
        for k in range(1,int(d.turn.max() if len(d) else 1)+1):
            for l in d[d.turn==k].returned_doc_ids: seen|=set(l)
            cum.append(len(seen))
        lr=r.set_index("run_id").loc[run,"list_recall"]
        print(f"  {run:14s} recall={lr:.2f}  docs by turn: {cum}")
