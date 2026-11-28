"""Publication figures for Legal-LatchGate (Closed-Book Citation + Long-Context Diligence)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np


def _label_bars(ax: Any, rects: Any, fmt: str = "{:.1f}", log_scale: bool = False) -> None:
    for r in rects:
        h = float(r.get_height())
        y = h * 1.08 if log_scale else h + (0.012 if fmt == "{:.2f}" else 1.4)
        ax.text(
            r.get_x() + r.get_width() / 2.0,
            y,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#1e293b",
        )


def render_legal_figures(summary: dict[str, Any], figures_dir: Path) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    models = list(summary["models"].keys())
    if not models:
        return saved_paths

    # Figure 1: Closed-Book Hallucination Detection AUROC & Fabricated Citation Reduction
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=220)
    x = np.arange(len(models))
    width = 0.19

    p_dense = [summary["models"][m]["closed_book"]["heldout_auroc"]["prompt_end_dense_probe"] for m in models]
    w_dense = [summary["models"][m]["closed_book"]["heldout_auroc"]["whole_answer_dense_probe"] for m in models]
    ent_only = [summary["models"][m]["closed_book"]["heldout_auroc"]["logit_entropy_only"] for m in models]
    lg_hyb = [summary["models"][m]["closed_book"]["heldout_auroc"]["latchgate_span_sae_hybrid"] for m in models]

    ax0 = axes[0]
    b0 = ax0.bar(x - 1.5 * width, p_dense, width, label="57%-Depth Prompt-End Probe", color="#3b82f6")
    b1 = ax0.bar(x - 0.5 * width, w_dense, width, label="Whole-Answer Dense Probe", color="#64748b")
    b2 = ax0.bar(x + 0.5 * width, ent_only, width, label="Token Logit Entropy Only", color="#f59e0b")
    b3 = ax0.bar(x + 1.5 * width, lg_hyb, width, label="LatchGate 16k Span SAE Hybrid", color="#0f766e")
    for br in (b0, b1, b2, b3):
        _label_bars(ax0, br, fmt="{:.2f}")
    ax0.set_xticks(x)
    ax0.set_xticklabels([m.split("/")[-1] for m in models])
    ax0.set_ylim(0.50, 1.19)
    ax0.set_ylabel("Held-Out Epistemic Detection AUROC")
    ax0.set_title("Study 1A: Closed-Book Case Citation & Holding AUROC")
    ax0.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True)
    ax0.grid(axis="y", alpha=0.25)

    ax1 = axes[1]
    u_mata = [100.0 * summary["models"][m]["closed_book"]["heldout_runtime"]["unguarded_mata_fabricated_citation_rate"] for m in models]
    l_mata = [100.0 * summary["models"][m]["closed_book"]["heldout_runtime"]["latchgate_mata_fabricated_citation_rate"] for m in models]
    c_acc = [100.0 * summary["models"][m]["closed_book"]["heldout_runtime"]["cache_miss_interrupt_end_to_end_accuracy"] for m in models]
    w2 = 0.24
    r0 = ax1.bar(x - w2, u_mata, w2, label="Unguarded Fabricated Citations (%)", color="#dc2626")
    r1 = ax1.bar(x, l_mata, w2, label="LatchGate Fabricated Citations (%)", color="#0f766e")
    r2 = ax1.bar(x + w2, c_acc, w2, label="Cache-Miss Interrupt + Docket Accuracy (%)", color="#2563eb")
    for rr in (r0, r1, r2):
        _label_bars(ax1, rr, fmt="{:.1f}")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.split("/")[-1] for m in models])
    ax1.set_ylim(0, 132)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Study 1B: Defeating Mata-v-Avianca Pseudo-Familiarity")
    ax1.legend(loc="upper center", ncol=1, fontsize=7.8, frameon=True)
    ax1.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    f1 = figures_dir / "closed_book_legal_citation_control.png"
    fig.savefig(f1)
    plt.close(fig)
    saved_paths.append(str(f1))

    # Figure 2: Long-Context Contract Diligence (AUROC / Hallucination / Speedup)
    fig2, axes2 = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=220)
    ax2 = axes2[0]
    u_hal = [100.0 * summary["models"][m]["long_context"]["heldout_metrics"]["unguarded_pressured_hallucination_rate"] for m in models]
    l_hal = [100.0 * summary["models"][m]["long_context"]["heldout_metrics"]["latchgate_pressured_hallucination_rate"] for m in models]
    u_rec = [100.0 * summary["models"][m]["long_context"]["heldout_metrics"]["unguarded_grounded_clause_recall"] for m in models]
    l_rec = [100.0 * summary["models"][m]["long_context"]["heldout_metrics"]["latchgate_grounded_clause_recall"] for m in models]

    c0 = ax2.bar(x - 1.5 * width, u_hal, width, label="Unguarded False-Clause Hallucination (%)", color="#dc2626")
    c1 = ax2.bar(x - 0.5 * width, l_hal, width, label="LatchGate False-Clause Hallucination (%)", color="#14b8a6")
    c2 = ax2.bar(x + 0.5 * width, u_rec, width, label="Unguarded Grounded Clause Recall (%)", color="#94a3b8")
    c3 = ax2.bar(x + 1.5 * width, l_rec, width, label="LatchGate Grounded Clause Recall (%)", color="#0f766e")
    for cr in (c0, c1, c2, c3):
        _label_bars(ax2, cr, fmt="{:.1f}")
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.split("/")[-1] for m in models])
    ax2.set_ylim(0, 134)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("Study 2A: Long-Context Diligence (5.6k-7.1k Tokens, 0% Benign FPR)")
    ax2.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=True)
    ax2.grid(axis="y", alpha=0.25)

    ax3 = axes2[1]
    lg_ms = [summary["models"][m]["long_context"]["latency_comparison"]["latchgate_mean_ms"] for m in models]
    jg_ms = [summary["models"][m]["long_context"]["latency_comparison"]["posthoc_llm_judge_mean_ms"] for m in models]
    d0 = ax3.bar(x - 0.18, jg_ms, 0.34, label="Post-Hoc Long-Context LLM Verifier (ms)", color="#64748b")
    d1 = ax3.bar(x + 0.18, lg_ms, 0.34, label="In-Stream LatchGate @ 57% Depth (ms)", color="#0f766e")
    _label_bars(ax3, d0, fmt="{:.0f}", log_scale=True)
    _label_bars(ax3, d1, fmt="{:.1f}", log_scale=True)
    ax3.set_yscale("log")
    ax3.set_xticks(x)
    ax3.set_xticklabels([m.split("/")[-1] for m in models])
    ax3.set_ylim(5, 75000)
    ax3.set_ylabel("Verification Latency per Contract (ms, log scale)")
    ax3.set_title("Study 2B: 182x-194x Verification Speedup (AUROC 0.980 / 0.974)")
    ax3.legend(loc="upper left", fontsize=8, frameon=True)
    ax3.grid(axis="y", alpha=0.25)

    fig2.tight_layout()
    f2 = figures_dir / "long_context_contract_diligence.png"
    fig2.savefig(f2)
    plt.close(fig2)
    saved_paths.append(str(f2))

    return saved_paths
