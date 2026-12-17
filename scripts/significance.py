"""Confidence intervals and significance tests for the chatbot evaluation.

For each system: hallucination and statistics-correct rates with 95% Wilson intervals.
For pairs of systems: an exact McNemar test on the questions both answered (paired design).
Usage:  python scripts/significance.py eval/v2_results_gemini.json
Writes eval/significance.json and prints a markdown table.
"""
import json
import sys
from math import comb, sqrt
from pathlib import Path

NAMES = {
    "plain_rag": "Plain RAG",
    "lesscrowd": "LessCrowd fast path (in the app)",
    "lesscrowd_no_verifier": "LessCrowd without verifier",
    "lesscrowd_full_loop": "LessCrowd full agent loop",
    "lesscrowd_no_sql": "LessCrowd without SQL tool",
}
PAIRS = [("plain_rag", "lesscrowd"), ("plain_rag", "lesscrowd_full_loop"),
         ("lesscrowd", "lesscrowd_full_loop"), ("lesscrowd", "lesscrowd_no_sql"),
         ("lesscrowd", "lesscrowd_no_verifier")]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def main(path):
    data = json.loads(Path(path).read_text())
    rows = [r for r in data["rows"] if "error" not in r]
    by = {}
    for r in rows:
        by.setdefault(r["mode"], {})[r["id"]] = r
    out = {"source": Path(path).name, "systems": {}, "pairs": []}
    print("| System | Hallucination (95% CI) | n | Statistics correct (95% CI) | n |")
    print("|---|---|---|---|---|")
    for mode, name in NAMES.items():
        rs = by.get(mode, {})
        scored = [r for r in rs.values() if r["type"] != "out_of_scope"]
        k = sum(r["hallucinated"] for r in scored)
        lo, hi = wilson(k, len(scored))
        st = [r for r in rs.values() if r["type"] == "stats"]
        ks = sum(bool(r.get("correct")) for r in st)
        slo, shi = wilson(ks, len(st))
        out["systems"][mode] = {"name": name, "halluc_k": k, "halluc_n": len(scored),
                                "halluc_pct": round(100 * k / max(1, len(scored)), 1),
                                "halluc_ci": [round(100 * lo, 1), round(100 * hi, 1)],
                                "stats_k": ks, "stats_n": len(st),
                                "stats_pct": round(100 * ks / max(1, len(st)), 1),
                                "stats_ci": [round(100 * slo, 1), round(100 * shi, 1)]}
        s = out["systems"][mode]
        print(f"| {name} | {s['halluc_pct']}% ({s['halluc_ci'][0]}–{s['halluc_ci'][1]}) | {len(scored)} "
              f"| {s['stats_pct']}% ({s['stats_ci'][0]}–{s['stats_ci'][1]}) | {len(st)} |")
    print()
    print("| Comparison (hallucination, paired) | Questions | Only A hallucinated | Only B hallucinated | Exact McNemar p |")
    print("|---|---|---|---|---|")
    for a, b in PAIRS:
        A, B = by.get(a, {}), by.get(b, {})
        ids = [i for i in A if i in B and A[i]["type"] != "out_of_scope"]
        only_a = sum(A[i]["hallucinated"] and not B[i]["hallucinated"] for i in ids)
        only_b = sum(B[i]["hallucinated"] and not A[i]["hallucinated"] for i in ids)
        p = mcnemar_exact(only_a, only_b)
        out["pairs"].append({"a": a, "b": b, "n": len(ids), "only_a": only_a, "only_b": only_b, "p": p})
        print(f"| {NAMES[a]} vs {NAMES[b]} | {len(ids)} | {only_a} | {only_b} | {p:.2g} |")
    dest = Path(path).with_name("significance.json")
    dest.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "eval/v2_results_gemini.json")
