"""Collect every experiment result into report-ready tables (eval/RESULTS.md) and charts (eval/figures/*.png).

Reads, when present:
  eval/baseline_results.json          competition model baselines (run_baselines.py)
  models/competition/meta.json        transformer models from Colab
  eval/results_<llm>_<time>.json      chatbot evaluation (evaluate.py); the newest non-stub file is used
Usage:  python scripts/make_results.py            (or --eval eval/results_gemini_XXXX.json)
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lesscrowd import config as C  # noqa: E402

FIG = C.EVAL_DIR / "figures"
TEAL, GOLD, RED, GREY = "#0E4F57", "#E0A53A", "#C2483D", "#9AA9AC"
MODE_NAMES = {"plain_rag": "Plain RAG (baseline)", "lesscrowd": "LessCrowd (hybrid router)",
              "lesscrowd_no_verifier": "LessCrowd without verifier", "lesscrowd_full_loop": "LessCrowd, full agent loop",
              "lesscrowd_fast_all": "LessCrowd, fast path for everything (v2)",
              "lesscrowd_no_sql": "LessCrowd without SQL tool"}


PRETTY = {"B_hgb": "B. Boosted trees (text + attributes + history)", "A_tfidf_lr": "A. TF-IDF + Logistic Regression",
          "distilbert": "DistilBERT (fine-tuned)", "deberta-v3": "DeBERTa-v3 (fine-tuned)"}


SHORT = {"A_tfidf_lr": "A", "B_hgb": "B", "distilbert": "DistilBERT", "deberta-v3": "DeBERTa-v3"}


def pretty(name):
    if name in PRETTY:
        return PRETTY[name]
    for k, v in SHORT.items():
        name = name.replace(k, v)
    return re.sub(r"\s*\+\s*", " + ", name).replace("Stacker over", "Stacker:")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join("–" if v is None else (f"{v:.3g}" if isinstance(v, float) else str(v)) for v in r) + " |"
            for r in rows]
    return "\n".join(out)


def bar(path, labels, values, title, ylabel, colors, ref=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping charts (pip install matplotlib)")
        return False
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(labels) + 1.6), dpi=150)
    b = ax.barh(labels[::-1], values[::-1], color=colors[::-1])
    ax.bar_label(b, fmt="%.3g", padding=3, fontsize=9,
                 bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    if ref is not None:
        ax.axvline(ref, color=RED, ls="--", lw=1)
        ylabel += f"   (red dashed line: {ref} target)"
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, max(values + [ref or 0]) * 1.18 or 1)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=None)
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    md = ["# LessCrowd experiment results", ""]

    # ---------------------------------------------------------------- 1. competition model
    models = []
    bpath = C.EVAL_DIR / "baseline_results.json"
    if bpath.exists():
        for r in json.loads(bpath.read_text()):
            models.append((r["model"], r["binary_macro_f1"], r.get("binary_accuracy"), r.get("level3_macro_f1_all_test"),
                           "classical ML", None, None))
    # transformer results from Colab: eval/transformer_meta.json (results only) or models/competition/meta.json
    cands = [C.EVAL_DIR / "transformer_meta.json", ROOT / "models/competition/meta.json"]
    mpath = next((p for p in cands if p.exists()), None)
    meta = json.loads(mpath.read_text()) if mpath else None
    if meta:
        for k, v in meta.get("all_models", {}).items():
            arch = (f"{int(v['transformer_layers'])} layers, {int(v['hidden_size'])} hidden, "
                    f"{int(v['attention_heads'])} heads, {v['params_millions']:.0f}M params, {int(v['max_len'])} tokens"
                    if "transformer_layers" in v else "")
            models.append((f"{k} (text only)", v["transformer_only"], None, None, arch, v.get("minutes"), None))
            models.append((f"{k} + attributes (late fusion)", v["fused"], None,
                           meta["test_level3_macro_f1"] if k == meta.get("backbone") else None, arch, v.get("minutes"), None))
    md += ["## 1. Competition model (test set, binary: less crowded vs crowded)", ""]
    if models:
        md.append(table(["Model", "Macro-F1", "Accuracy", "3-level macro-F1", "Architecture", "Train min"],
                        [m[:6] for m in models]))
        best = max(models, key=lambda m: m[1])
        md += ["", f"Best: **{best[0]}** with macro-F1 **{best[1]:.3f}** "
                   f"({'meets' if best[1] >= 0.75 else 'below'} the 0.75 target)."]
        bar(FIG / "competition_models.png", [m[0] for m in models], [m[1] for m in models],
            "Competition model (test macro-F1)", "macro-F1",
            [GOLD if m is best else TEAL for m in models], ref=0.75)
        md += ["", "![](figures/competition_models.png)"]
    else:
        md.append("_No model results yet: run scripts/run_baselines.py and the Colab notebook._")
    if not meta:
        md += ["", "_Transformer results missing: run the Colab notebook and copy models/competition back._"]
    epath = C.EVAL_DIR / "ensemble_results.json"
    if epath.exists():
        ens = json.loads(epath.read_text())
        md += ["", "### Ensembles (weights, thresholds and stacker chosen on validation only)", "",
               table(["Model", "Kind", "Val macro-F1", "Test macro-F1", "Test accuracy"],
                     [[pretty(r["model"]), r["kind"], r["val_macro_f1"], r["test_macro_f1"], r["test_accuracy"]] for r in ens])]
        top = ens[0]
        md += ["", f"Best overall: **{top['model']}**, test macro-F1 **{top['test_macro_f1']:.3f}**."]
        bar(FIG / "ensembles.png", [pretty(r["model"]) for r in ens], [r["test_macro_f1"] for r in ens],
            "Single models vs ensembles (test macro-F1)", "macro-F1",
            [GOLD if r is top else TEAL if r["kind"] == "ensemble" else GREY for r in ens], ref=0.75)
        md += ["", "![](figures/ensembles.png)"]

    # ---------------------------------------------------------------- 2. chatbot evaluation
    files = sorted(C.EVAL_DIR.glob("results_*.json"), key=lambda p: p.stat().st_mtime)
    files = [Path(a.eval)] if a.eval else ([f for f in files if "_stub_" not in f.name] or files)[-1:]
    md += ["", "## 2. Chatbot evaluation", ""]
    if not files:
        md.append("_No chatbot results yet: run scripts/evaluate.py --llm gemini._")
    else:
        res = json.loads(files[-1].read_text())
        s = res["summary"]
        if s["llm"] == "stub":
            md += ["> **Warning:** these come from the rule-based stub, not a real LLM. Do not report them.", ""]
        md += [f"Source: `{files[-1].name}` · LLM: **{s['llm']}** · {s['n_questions']} questions", ""]
        modes = s.get("modes", ["plain_rag", "lesscrowd"])
        # runs before the hybrid router (no 'lesscrowd_fast_all' mode) used the fast path for every question
        MODE_NAMES["lesscrowd"] = "LessCrowd (hybrid router, v3)" if "lesscrowd_fast_all" in modes \
            else "LessCrowd (fast path)"
        rows = []
        for m in modes:
            v = s[m]
            rows.append([MODE_NAMES.get(m, m), v["hallucination_rate_pct"], v["stats_correct_pct"], v["precision_at_5"],
                         v["out_of_scope_rejection_pct"], v.get("tool_routing_accuracy_pct"), v["avg_seconds"],
                         v.get("avg_llm_calls")])
        md.append(table(["System", "Hallucination %", "Statistics correct %", "Precision@5", "Out-of-scope rejected %",
                         "Tool routing %", "Avg seconds", "Avg LLM calls"], rows))
        md += ["", "Hallucination % = share of answers containing a number, job or competition level that does not "
                   "match the database. Lower is better.", ""]
        names = [MODE_NAMES.get(m, m) for m in modes]
        cols = [RED if m == "plain_rag" else GOLD if m == "lesscrowd" else GREY for m in modes]
        if bar(FIG / "hallucination.png", names, [s[m]["hallucination_rate_pct"] for m in modes],
               "Hallucination rate (lower is better)", "% of answers", cols):
            md.append("![](figures/hallucination.png)")
        if bar(FIG / "efficiency.png", names, [s[m].get("avg_llm_calls") or 0 for m in modes],
               "Efficiency: Gemini calls per question (lower is cheaper and faster)", "LLM calls per question", cols):
            md.append("![](figures/efficiency.png)")
        md += ["", "Response time in seconds is reported in the table but not charted: network drops during the run "
                   "added long retry waits, so LLM calls per question is the more reliable efficiency measure."]
        if "lesscrowd_no_verifier" in modes:
            d = s["lesscrowd_no_verifier"]["hallucination_rate_pct"] - s["lesscrowd"]["hallucination_rate_pct"]
            md += ["", f"Ablation: the verifier removes **{d:.1f} percentage points** of hallucination."]

    out = C.EVAL_DIR / "RESULTS.md"
    out.write_text("\n".join(md) + "\n")
    print(f"wrote {out} and charts in {FIG}")


if __name__ == "__main__":
    main()
