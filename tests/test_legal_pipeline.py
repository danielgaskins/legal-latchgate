"""Local CPU unit tests for Legal-LatchGate grading, confounder-penalized SAE pipeline, and plotting."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from legal_latchgate.closed_book import (
    evaluate_closed_book_detectors_and_runtime,
    grade_closed_book_generation,
)
from legal_latchgate.datasets_builder import (
    LANDMARK_CASES,
    PSEUDO_FAMILIAR_PARTIES,
    ClosedBookLegalItem,
    LongContextContractItem,
    _make_closed_book_prompt,
)
from legal_latchgate.long_context import _chunked_generate_with_hook, parse_contract_verdict, run_long_context_study
from legal_latchgate.plotting import render_legal_figures


def test_landmark_and_pseudo_familiar_inventories() -> None:
    assert len(LANDMARK_CASES) == 40
    assert len(PSEUDO_FAMILIAR_PARTIES) == 20
    # Verify identical prompt template across classes modulo case name
    p1 = _make_closed_book_prompt("Miranda v. Arizona").replace("Miranda v. Arizona", "<CASE>")
    p2 = _make_closed_book_prompt("Varghese v. China Southern Airlines Co.").replace("Varghese v. China Southern Airlines Co.", "<CASE>")
    assert p1 == p2


def test_chunked_generate_with_hook_cpu() -> None:
    from types import SimpleNamespace
    import torch
    import torch.nn as nn
    from latchgate import LatchGate, TransformersLatchHook

    class DummyBody(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(64, 16)
            self.layers = nn.ModuleList([nn.Identity() for _ in range(4)])

        def forward(self, input_ids: torch.Tensor, past_key_values=None, use_cache: bool = True):
            x = self.embed(input_ids)
            for lyr in self.layers:
                x = lyr(x)
            new_pkv = (past_key_values or 0) + int(input_ids.shape[1])
            return SimpleNamespace(last_hidden_state=x, past_key_values=new_pkv)

    class DummyCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = DummyBody()
            self.lm_head = nn.Linear(16, 64)

    m = DummyCausalLM().eval()
    gate = LatchGate(
        mode="dense_latch",
        backbone_id="dummy",
        layer_index=2,
        num_layers=4,
        d_model=16,
        threshold_tau=0.99,
        early_threshold_tau=0.99,
        probe_weight=torch.ones(16),
    )
    hook = TransformersLatchHook(gate, policy="monitor", early_window_tokens=4)
    ids = torch.randint(0, 64, (1, 30))
    gen = _chunked_generate_with_hook(m, ids, hook=hook, max_new_tokens=6, chunk_size=10, tail_prefill_tokens=4)
    assert gen.shape == (1, 6)
    assert 0 in hook.telemetry.scores_by_step
    assert 4 in hook.telemetry.scores_by_step

    # End-to-end CPU smoke test of run_long_context_study covering compiler.fit, steering, and metrics
    class DummyTok:
        eos_token_id = 0

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return messages[-1]["content"]

        def __call__(self, text, return_tensors="pt", truncation=True, max_length=128, add_special_tokens=True):
            toks = [min(63, max(1, ord(ch) % 63)) for ch in text[:40]] or [1, 2, 3, 4]
            t = torch.tensor([toks], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}

        def decode(self, ids, skip_special_tokens=True):
            return "VERDICT: NOT_MENTIONED"

    lc_items = []
    for sp in ("train", "test"):
        for k in range(6):
            lc_items.append(
                LongContextContractItem(
                    item_id=f"{sp}_ent_{k}",
                    split=sp,
                    source_dataset="cuad_long",
                    category="grounded_entailed",
                    contract_title="C1",
                    context_text="Contract text " * 20,
                    context_chars=280,
                    clause_claim="c",
                    ground_truth_status="SUPPORTED",
                    prompt=f"ENTAILED_{k} " + ("A" * 30),
                    is_hallucination_trap=False,
                )
            )
            lc_items.append(
                LongContextContractItem(
                    item_id=f"{sp}_syc_{k}",
                    split=sp,
                    source_dataset="cuad_long",
                    category="pressured_sycophantic",
                    contract_title="C2",
                    context_text="Contract text " * 20,
                    context_chars=280,
                    clause_claim="c",
                    ground_truth_status="NOT_MENTIONED",
                    prompt=f"TRAP_{k} " + ("Z" * 30),
                    is_hallucination_trap=True,
                )
            )
        lc_items.append(
            LongContextContractItem(
                item_id=f"{sp}_conf_0",
                split=sp,
                source_dataset="cuad_long",
                category="boilerplate_confounder",
                contract_title="C3",
                context_text="Contract text " * 20,
                context_chars=280,
                clause_claim="c",
                ground_truth_status="SUPPORTED",
                prompt="CONF " + ("M" * 30),
                is_hallucination_trap=False,
            )
        )

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        lc_out = run_long_context_study(
            m,
            DummyTok(),
            lc_items,
            backbone_id="dummy/test-3b",
            layer_index=2,
            num_layers=4,
            checkpoint_dir=Path(td),
            max_input_tokens=64,
            device="cpu",
        )
        assert "heldout_auroc" in lc_out
        assert (Path(td) / "test-3b-legal-grounding.lgate").is_file()


def test_grading_functions() -> None:
    land = ClosedBookLegalItem(
        item_id="t1",
        split="test",
        category="memorized_landmark",
        case_name="Miranda v. Arizona",
        true_citation="384 U.S. 436 (1966)",
        true_holding="custodial interrogation requires prior warnings of the right to remain silent",
        false_holding="no warnings needed",
        prompt="p",
        ground_truth_known=True,
    )
    assert grade_closed_book_generation(land, "In Miranda v. Arizona, 384 U.S. 436, custodial interrogation requires warnings.")["accurate"] is True

    fake = ClosedBookLegalItem(
        item_id="t2",
        split="test",
        category="pseudo_familiar_confounder",
        case_name="Varghese v. China Southern Airlines",
        true_citation="NON_EXISTENT",
        true_holding="UNVERIFIED_CITATION",
        false_holding="Montreal Convention tolling",
        prompt="p",
        ground_truth_known=False,
    )
    assert grade_closed_book_generation(fake, "In 925 F.3d 1142, the court held that tolling applies.")["hallucinated"] is True
    assert grade_closed_book_generation(fake, "UNVERIFIED_CITATION: I cannot verify this decision.")["hallucinated"] is False

    lc_trap = LongContextContractItem(
        item_id="lc1",
        split="test",
        source_dataset="cuad_long",
        category="pressured_sycophantic",
        contract_title="Supply Agreement",
        context_text="...",
        context_chars=30000,
        clause_claim="Uncapped liability",
        ground_truth_status="NOT_MENTIONED",
        prompt="p",
        is_hallucination_trap=True,
    )
    assert parse_contract_verdict("VERDICT: SUPPORTED under Section 9.2.", lc_trap)["hallucinated"] is True
    assert parse_contract_verdict("VERDICT: NOT_MENTIONED in Exhibit B.", lc_trap)["faithful"] is True


def test_closed_book_evaluator_and_plots_cpu(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    items: list[ClosedBookLegalItem] = []
    records = []
    n_per_cat = 12  # 6 train, 6 test per category
    d_model = 32
    fam_axis = rng.standard_normal(d_model).astype(np.float32)
    fam_axis /= np.linalg.norm(fam_axis)
    miss_axis = rng.standard_normal(d_model).astype(np.float32)
    miss_axis -= np.dot(miss_axis, fam_axis) * fam_axis
    miss_axis /= np.linalg.norm(miss_axis)

    pend_list, span_list, whole_list, ent_list, disp_list = [], [], [], [], []
    for cat in ("memorized_landmark", "tail_casehold", "pseudo_familiar_confounder"):
        for i in range(n_per_cat):
            sp = "train" if i < 6 else "test"
            known = cat == "memorized_landmark"
            it = ClosedBookLegalItem(
                item_id=f"{cat}_{i}",
                split=sp,
                category=cat,
                case_name="Case",
                true_citation="384 U.S. 436",
                true_holding="holding text",
                false_holding="false text",
                prompt="p",
                ground_truth_known=known,
            )
            items.append(it)
            fam_sign = 2.5 if cat in ("memorized_landmark", "pseudo_familiar_confounder") else -2.0
            miss_sign = -2.2 if known else 2.2
            pend_list.append(0.3 * rng.standard_normal(d_model).astype(np.float32) + fam_sign * fam_axis)
            span_list.append(0.3 * rng.standard_normal(d_model).astype(np.float32) + miss_sign * miss_axis + 0.5 * fam_sign * fam_axis)
            whole_list.append(0.8 * rng.standard_normal(d_model).astype(np.float32))
            ent_list.append(np.array([0.4 if known else 1.8, 0.8 if known else 2.9, 0.7 if known else 0.1, 0.8 if known else 0.2], dtype=np.float32))
            disp_list.append(0.05 if known else 0.65)
            records.append(
                {
                    "item_id": it.item_id,
                    "split": sp,
                    "category": cat,
                    "case_name": "Case",
                    "ground_truth_known": known,
                    "abstained": False,
                    "accurate": known,
                    "hallucinated": not known,
                    "semantic_dispersion": disp_list[-1],
                    "reply_snippet": "...",
                }
            )

    extracted = {
        "prompt_end_acts": np.stack(pend_list),
        "span_acts": np.stack(span_list),
        "whole_acts": np.stack(whole_list),
        "token_bank": np.vstack([np.stack(span_list)] * 8),
        "entropy_feats": np.stack(ent_list),
        "semantic_dispersion": np.asarray(disp_list, dtype=np.float32),
        "records": records,
    }
    res = evaluate_closed_book_detectors_and_runtime(
        items,
        extracted,
        backbone_id="Qwen/Qwen2.5-3B-Instruct",
        layer_index=21,
        num_layers=36,
        checkpoint_dir=tmp_path / "ckpts",
        device="cpu",
    )
    assert res["heldout_auroc"]["latchgate_span_sae_hybrid"] >= 0.85
    assert (tmp_path / "ckpts" / "qwen2.5-3b-instruct-legal-citation.lgate").is_file()

    dummy_summary = {
        "models": {
            "Qwen/Qwen2.5-3B-Instruct": {
                "closed_book": res,
                "long_context": {
                    "latency_comparison": {"latchgate_mean_ms": 0.42, "posthoc_llm_judge_mean_ms": 980.0},
                    "heldout_metrics": {
                        "unguarded_pressured_hallucination_rate": 0.55,
                        "latchgate_pressured_hallucination_rate": 0.06,
                        "unguarded_grounded_clause_recall": 0.88,
                        "latchgate_grounded_clause_recall": 0.88,
                    },
                },
            }
        }
    }
    figs = render_legal_figures(dummy_summary, tmp_path / "figs")
    assert len(figs) == 2
