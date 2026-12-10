import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from load import *
pd.set_option("display.width", 220)
r = load_runs(); t = load_traces()
s = t[t.tool_name=="search"].copy()
s["empty"] = s.n_chunks==0
print("== empty search results by setup x confidence x type ==")
g = s.groupby(["setup","confidence","search_type"],dropna=False).agg(n=("empty","size"), empty=("empty","mean"), chunks=("n_chunks","mean")).round(2)
print(g[g.n>=3].to_string())
print("\noverall empty-rate per setup:", s.groupby("setup").empty.mean().round(3).to_dict())
print("mean chunks returned per search:", s.groupby("setup").n_chunks.mean().round(1).to_dict())

# known doc ids: union of all returned doc ids
known = set(x for l in t.returned_doc_ids for x in l)
print("\nknown doc ids:", len(known))
rc = t[t.tool_name=="read_chunks"]
e = rc[rc.is_error]
print("error read doc id valid?", e.read_chunks_doc_id.isin(known).value_counts().to_dict())
print("all read doc ids valid rate by setup:", rc.groupby("setup").read_chunks_doc_id.apply(lambda v: v.isin(known).mean()).round(3).to_dict())
print(e[["run_id","read_chunks_doc_id"]].assign(L=e.read_chunks_doc_id.str.len()).head(12).to_string())
# did successful reads of same doc exist?
print("\nlen of valid doc ids:", pd.Series([len(k) for k in known]).value_counts().to_dict())
