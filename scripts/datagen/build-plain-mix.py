"""Builds the plain (question → answer) part of a specialist set from the downloaded Hugging Face parquet files.

    venv/Scripts/python.exe -I scripts/datagen/build-plain-mix.py coder <out.jsonl>

Per language quota, sources in quality order: each source fills what the earlier ones left, sampled at random
(reservoir) while streaming, so the multi-GB files never sit in memory. Answers must contain code; duplicates
(same instruction start) and very long rows are dropped.
"""
import json
import pathlib
import random
import re
import sys

import pyarrow.parquet as pq

RAW = pathlib.Path.home() / ".localclaude" / "training" / "hf-raw"
MAX_Q, MAX_A = 3000, 6000

PLANS = {
    "coder": {
        "quota": {"python": 50000, "js": 40000, "csharp": 30000, "cpp": 30000, "rust": 25000},
        "sources": [
            "OpenCoder-LLM__opc-sft-stage2",
            "ise-uiuc__Magicoder-OSS-Instruct-75K",
            "m-a-p__CodeFeedback-Filtered-Instruction",
            "cfahlgren1__react-code-instructions",
            "Neloy262__rust_instruction_dataset",
            "ysr__rust-self-instruct",
            "glaiveai__glaive-code-assistant-v3",
            "ise-uiuc__Magicoder-Evol-Instruct-110K",
            "bigcode__self-oss-instruct-sc2-exec-filter-50k",
            "nvidia__OpenCodeInstruct",
            "OpenCoder-LLM__opc-sft-stage1",
        ],
    },
}

LANG = {
    "python": "python", "py": "python", "python3": "python",
    "javascript": "js", "js": "js", "jsx": "js", "typescript": "js", "ts": "js", "tsx": "js", "react": "js",
    "rust": "rust", "rs": "rust",
    "csharp": "csharp", "cs": "csharp", "c#": "csharp",
    "cpp": "cpp", "c++": "cpp", "cc": "cpp", "cxx": "cpp", "hpp": "cpp",
}
FENCE = re.compile(r"```([A-Za-z#+]*)")
Q_COLS = ["instruction", "problem", "query", "question", "input", "prompt"]
A_COLS = ["output", "solution", "response", "answer"]
REACT_SYSTEM = "You are an expert React, TypeScript and Tailwind CSS developer. Answer with one complete App.tsx."


def lang_of(row, answer):
    hint = str(row.get("lang") or "").lower()
    if hint in LANG:
        return LANG[hint]
    for m in FENCE.finditer(answer):
        tag = m.group(1).lower()
        if tag in LANG:
            return LANG[tag]
    return None


def pair(row, source):
    if source.startswith("cfahlgren1__react"):
        msgs = row.get("messages") or []
        q = next((m["content"] for m in msgs if m.get("role") == "user"), None)
        a = next((m["content"] for m in msgs if m.get("role") == "assistant"), None)
        return (f"Build this as a single React + TypeScript + Tailwind component (App.tsx):\n\n{q}" if q else None), a, REACT_SYSTEM
    q = next((row[c] for c in Q_COLS if isinstance(row.get(c), str) and row[c].strip()), None)
    a = next((row[c] for c in A_COLS if isinstance(row.get(c), str) and row[c].strip()), None)
    return q, a, None


def stream(source):
    for f in sorted((RAW / source).glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=2000):
            yield from batch.to_pylist()


def main():
    plan_name, out = sys.argv[1], pathlib.Path(sys.argv[2])
    plan = PLANS[plan_name]
    rng = random.Random(20261102)
    remaining = dict(plan["quota"])
    seen = set()
    chosen = []
    report = {}
    for source in plan["sources"]:
        if not (RAW / source).exists():
            report[source] = "missing"
            continue
        pools = {lang: [] for lang in remaining}
        counts = {lang: 0 for lang in remaining}
        for row in stream(source):
            q, a, system = pair(row, source)
            if not q or not a or len(q) > MAX_Q or len(a) > MAX_A or "```" not in a:
                continue
            lang = lang_of(row, a)
            if lang not in remaining or remaining[lang] <= 0:
                continue
            key = re.sub(r"\s+", " ", q[:200].lower())
            if key in seen:
                continue
            counts[lang] += 1
            pool, cap = pools[lang], remaining[lang]
            item = (key, q.strip(), a.strip(), system)
            if len(pool) < cap:
                pool.append(item)
            else:
                j = rng.randrange(counts[lang])
                if j < cap:
                    pool[j] = item
        taken = {}
        for lang, pool in pools.items():
            for key, q, a, system in pool:
                if key in seen:
                    continue
                seen.add(key)
                msgs = ([{"role": "system", "content": system}] if system else []) + [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
                chosen.append({"messages": msgs})
                remaining[lang] -= 1
                taken[lang] = taken.get(lang, 0) + 1
        report[source] = taken
        print(source, taken, "still needed:", {k: v for k, v in remaining.items() if v > 0}, flush=True)
    rng.shuffle(chosen)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for e in chosen:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(json.dumps({"out": str(out), "examples": len(chosen), "unfilled": remaining, "bySource": report}))


if __name__ == "__main__":
    main()
