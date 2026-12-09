"""Writes the resolved SWE-smith trajectories (Claude 3.7 Sonnet fixing real repo bugs with bash/str_replace_editor)
as JSONL {instance_id, messages} for scripts/datagen/convert-swe.ts.

    venv/Scripts/python.exe -I scripts/datagen/dump-swe-smith.py <out.jsonl>
"""
import json
import pathlib
import sys

import pyarrow.parquet as pq

RAW = pathlib.Path.home() / ".localclaude" / "training" / "hf-raw" / "SWE-bench__SWE-smith-trajectories"
out = pathlib.Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
n = 0
with out.open("w", encoding="utf-8") as fh:
    for f in sorted(RAW.glob("*.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=500, columns=["instance_id", "resolved", "model", "messages"]):
            for r in batch.to_pylist():
                if not r["resolved"] or "claude" not in str(r["model"]).lower():
                    continue
                msgs = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
                fh.write(json.dumps({"instance_id": r["instance_id"], "messages": msgs}, ensure_ascii=False) + "\n")
                n += 1
print(n, "resolved Claude trajectories ->", out)
