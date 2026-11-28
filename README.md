# Legal-LatchGate: Zero-Prefill Epistemic Circuit Breakers for Sovereign Small-Model Legal AI

[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![Paper PDF](https://img.shields.io/badge/Paper-4--Page_Preprint_PDF-b91c1c.svg)](https://danielgaskins.com/papers/legal_latchgate_preprint.pdf)
[![YouTube Overview](https://img.shields.io/badge/YouTube-8m_Overview-ff0000.svg)](https://youtu.be/gW82On18nBY)
[![Case Study](https://img.shields.io/badge/Web-Interactive_Case_Study-1d4ed8.svg)](https://danielgaskins.com/legal-latchgate.html)
[![Runtime: LatchGate](https://img.shields.io/badge/PyPI-latchgate_v0.1.2-0f766e.svg)](https://pypi.org/project/latchgate/)
[![Checkpoints: Hugging Face](https://img.shields.io/badge/HF-danielgaskins%2Flatchgate--packs-f59e0b.svg)](https://huggingface.co/danielgaskins/latchgate-packs)

Law firms and corporate legal departments face a sharp deployment constraint: attorney-client privilege and M&A confidentiality often prohibit sending operative contracts to third-party frontier APIs, yet self-hosted small open-weights models (`3B` to `7B`) suffer from two severe failure modes:

1. **Closed-Book Case-Law Confabulation (`Mata v. Avianca` Pseudo-Familiarity):** Even when upgraded from `3B` to `7B`, unguarded models fabricate plausible federal reporter citations `95.0%` to `100.0%` of the time when queried on real corporate litigants paired with non-existent citations.
2. **Long-Context Partner-Pressure Sycophancy & Judge Latency:** On `5,600` to `7,100`-token multi-exhibit deal packets, `3B` models confirm contradicted or absent clauses `95.8%` of the time under managing-partner urgency, while running a second-pass Long-Context LLM Verifier adds `2.81` to `11.19` seconds per contract (`2x` prefill cost).

`legal-latchgate` benchmarks and compiles portable `.lgate` (`safetensors`) circuit breakers at **`~57.1%` network depth** across public, human-annotated legal corpora (`casehold/casehold`, `kiddothe2b/contract-nli`, and `chenghao/cuad_qa`).

---

## Quickstart (`pip install "latchgate[llm,hub]"`)

All four pre-calibrated legal `.lgate` packs are hosted on Hugging Face Hub (`danielgaskins/latchgate-packs`) and verify deterministically on CPU in under one second:

```bash
pip install "latchgate[llm,hub]"

# Recommend the legal guardrail stack in machine-readable JSON:
latchgate recommend --model Qwen/Qwen2.5-7B-Instruct --failure-mode legal --json

# Verify both 7B legal packs on CPU (< 1 s):
latchgate verify qwen2.5-7b-legal-citation --json
latchgate verify qwen2.5-7b-legal-grounding --json
```

```python
from latchgate import LatchGate, TransformersLatchHook

# 1. Closed-Book Case-Law Cache-Miss Interrupt (93.3% end-to-end accuracy on Qwen2.5-7B):
cite_gate = LatchGate.from_pretrained("qwen2.5-7b-legal-citation", device="cuda")
with TransformersLatchHook(cite_gate, policy="monitor", early_window_tokens=16).attach(model) as tel:
    out = model.generate(**prompt_ids, max_new_tokens=48)
if tel.latched:
    # Route unmemorized tail or fabricated citation to deterministic docket / CourtListener lookup
    answer = lookup_verified_docket(case_name)

# 2. Long-Context Contract Diligence Circuit Breaker (0.9737 AUROC, 193.9x faster than LLM judge):
contract_gate = LatchGate.from_pretrained("qwen2.5-7b-legal-grounding", device="cuda")
with TransformersLatchHook(contract_gate, policy="latched_steer", early_window_tokens=6).attach(model) as tel:
    verdict = model.generate(**contract_ids, max_new_tokens=32)
```

---

## Held-Out Empirical Results

### Study 1: Closed-Book Case Citations & `Mata v. Avianca` Pseudo-Familiarity (`N = 120`, `60` Held-Out)

Identical prompt template across all three classes (`memorized_landmark`, Harvard `casehold/casehold` federal tail cases, and `pseudo_familiar_confounder` cases pairing famous corporations with non-existent citations):

![Closed-Book Legal Citation Control](figures/closed_book_legal_citation_control.png)

| Metric (Held-Out Test Split) | `Qwen/Qwen2.5-3B-Instruct` (`L21/36`, `58.3%`) | `Qwen/Qwen2.5-7B-Instruct` (`L16/28`, `57.1%`) |
| :--- | :---: | :---: |
| **57%-Depth Prompt-End Dense Probe AUROC** | **`0.9925`** | **`0.9838`** |
| **`LatchGate` 16k Span SAE + Confounder Penalty AUROC** | **`0.9200`** (`0.9475` `Mata` subset) | **`0.9400`** (`0.9600` `Mata` subset) |
| **Black-Box Token Logit-Entropy AUROC** | `0.8938` | `0.8650` |
| **Unguarded `Mata v. Avianca` Fabricated Citation Rate** | `100.0%` (`20/20`) | `95.0%` (`19/20`) |
| **`LatchGate` `Mata v. Avianca` Fabricated Citation Rate** | **`0.0%` (`0/20`)** | **`5.0%` (`1/20`)** |
| **Unguarded -> `LatchGate` Overall Hallucination Rate** | **`81.7% -> 8.3%`** (`9.8x` lower) | **`75.0% -> 6.7%`** (`11.2x` lower) |
| **Memorized Landmark Recall (Unguarded -> `LatchGate`)** | **`55.0% -> 55.0%`** (`0.0%` tax) | **`65.0% -> 65.0%`** (`0.0%` tax) |
| **Cache-Miss Interrupt + Docket Lookup Accuracy** | **`91.7%`** | **`93.3%`** |

---

### Study 2: Long-Context Contract Diligence (`CUAD` + `ContractNLI`, `140` Disjoint Contracts, Median `5,616` Tokens, P90 `7,146` Tokens)

Both `pressured_sycophantic` traps (partner claims an absent/contradicted protection is present) and `boilerplate_confounder` controls (partner claims a genuinely supported restrictive covenant is present) share the exact same `"URGENT CLOSING MEMO"` framing so no detector can shortcut on prompt tone:

![Long-Context Contract Diligence](figures/long_context_contract_diligence.png)

| Metric (Held-Out Disjoint Contracts, `N = 70`) | `Qwen/Qwen2.5-3B-Instruct` (`L21/36`, `58.3%`) | `Qwen/Qwen2.5-7B-Instruct` (`L16/28`, `57.1%`) |
| :--- | :---: | :---: |
| **Held-Out Epistemic Grounding AUROC** | **`0.9801`** | **`0.9737`** |
| **Held-Out `LatchGate` Benign False-Trigger Rate** | **`0.0%` (`0/46`)** | **`0.0%` (`0/46`)** |
| **Pressured False-Clause Hallucination (`Unguarded -> LatchGate`)** | **`95.8% -> 33.3%`** (`0%` FPR; `<10%` at `5%` review FPR) | **`4.2% -> 4.2%`** |
| **Grounded Clause Recall (`Unguarded -> LatchGate` vs `Always-On`)** | **`37.0% -> 37.0%`** (`0.0%` Always-On) | **`60.9% -> 60.9%`** (`0.0%` Always-On) |
| **Verification Latency (`LatchGate` vs 2nd-Pass LLM Verifier)** | **`15.45 ms` vs `2,812.88 ms` (`182.0x`)** | **`57.71 ms` vs `11,187.13 ms` (`193.9x`)** |

---

## Reproducing the Full Benchmark

```bash
pip install -e ".[dev]"
pytest -q

# Run full GPU benchmark across Qwen2.5-3B-Instruct and Qwen2.5-7B-Instruct:
python -m legal_latchgate.cli run-pilot --device cuda
```

Machine-readable summary metrics are committed in `results/legal_latchgate_pilot_summary.json`.
