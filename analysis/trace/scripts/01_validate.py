"""Step 2: integrity checks and reconciliation against reported figures."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
from load import *

r = load_runs()
t = load_traces()
g = load_gold()

print("== runs ==")
print("rows", len(r), "unique run_id", r.run_id.nunique())
print(r.groupby("setup").size().to_string())
print("stop_reason:", r.stop_reason.value_counts().to_dict())
print("passes per setup:", r.groupby("setup").pass_.nunique().to_dict() if "pass_" in r else r.groupby("setup")["pass"].nunique().to_dict())

print("\n== traces ==")
print("rows", len(t), "runs with traces", t.run_id.nunique())
print("tool_name:", t.tool_name.value_counts().to_dict())
print("errors:", int(t.is_error.sum()))
missing = set(r.run_id) - set(t.run_id)
print("runs without any trace rows:", len(missing))
# which runs have zero tool calls in runs.csv
zero = r[r.total_tool_calls == 0].run_id.tolist()
print("runs with 0 tool calls per runs.csv:", zero)
print("missing minus zero-call runs:", sorted(missing - set(zero)))

# reconcile per-run tool counts
tc = t.groupby(["run_id", "tool_name"]).size().unstack(fill_value=0)
m = r.set_index("run_id")[["n_search", "n_read_chunks", "n_corpus_details", "n_other"]].join(tc, how="left").fillna(0)
m["trace_total"] = tc.sum(axis=1).reindex(m.index).fillna(0)
m["csv_total"] = r.set_index("run_id")["total_tool_calls"]
bad = m[(m.trace_total != m.csv_total)]
print("runs where trace tool-call count != runs.csv total:", len(bad))
print(bad[["csv_total", "trace_total"]].head(20).to_string())

print("\n== reconcile headline scores (raw runs.csv, uncorrected) ==")
s = r.groupby("setup").score.mean().mul(100).round(1)
print(s.to_string())
print("\nmean list-price cost per run:", round(r.cost.mean(), 4))
print("mean list-price cost by setup:", r.groupby("setup").cost.mean().round(4).to_dict())

print("\n== gold ==")
print("rows", len(g), "questions", g.question_id.nunique(), g.question_id.unique().tolist())
print("unique gold chunk ids", g.gold_chunk_id.nunique())
