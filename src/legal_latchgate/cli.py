"""CLI entrypoint for Legal-LatchGate pilot experiments with hardware-aware dtype & VRAM safety."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _flush_drive_checkpoints(results_dir: Path, checkpoint_dir: Path) -> None:
    """Persist completed model stages immediately to Google Drive if rclone is configured."""
    drive_dir = os.environ.get("LEGAL_DRIVE_DIR", "ml-artifacts/legal-latchgate")
    if shutil.which("rclone") is None:
        return
    for local_dir, sub in ((results_dir, "results"), (checkpoint_dir, "checkpoints")):
        if local_dir.is_dir():
            subprocess.run(
                ["rclone", "copy", str(local_dir), f"gdrive:{drive_dir}/{sub}"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

from .closed_book import (
    evaluate_closed_book_detectors_and_runtime,
    extract_closed_book_features_and_rollouts,
)
from .datasets_builder import (
    build_closed_book_dataset,
    build_long_context_dataset,
    save_benchmarks_json,
)
from .long_context import run_long_context_study
from .plotting import render_legal_figures


MODEL_CONFIGS: dict[str, dict[str, int]] = {
    "Qwen/Qwen2.5-3B-Instruct": {"layer_index": 21, "num_layers": 36},  # 58.3% depth
    "Qwen/Qwen2.5-7B-Instruct": {"layer_index": 16, "num_layers": 28},  # 57.1% depth
}


def _select_compute_dtype(device: str) -> torch.dtype:
    """Use native hardware Tensor Core dtype (float16 on T4 sm_75, bfloat16 on Ampere/Ada sm_80+)."""
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


def _load_model_adaptive(model_id: str, device: str, dtype: torch.dtype):
    """Load in full fp16/bf16 when VRAM suffices, or NF4 4-bit when 7B+ runs on <= 16 GB VRAM."""
    if device.startswith("cuda") and torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GiB VRAM, compute_dtype={dtype})", flush=True)
        if ("7b" in model_id.lower() or "8b" in model_id.lower()) and vram_gb < 20.0:
            from transformers import BitsAndBytesConfig

            print(f"Enabling NF4 4-bit quantization for {model_id} to leave generous long-context KV headroom on {vram_gb:.1f} GiB GPU", flush=True)
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            return AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb_cfg,
                device_map={"": 0},
                attn_implementation="sdpa",
            ).eval()

    return AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        attn_implementation="sdpa",
    ).to(device).eval()


def run_pilot(
    *,
    models: list[str],
    results_dir: Path,
    checkpoint_dir: Path,
    figures_dir: Path,
    cache_dir: Path,
    max_input_tokens: int = 8192,
    device: str = "cuda",
) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("=== Building Real-Corpus Legal Benchmarks (CaseHOLD + ContractNLI + CUAD) ===", flush=True)
    cb_items = build_closed_book_dataset(cache_dir=cache_dir, seed=42)
    lc_items = build_long_context_dataset(cache_dir=cache_dir, seed=42)
    bench_meta = save_benchmarks_json(cb_items, lc_items, results_dir)
    print("Benchmark manifest:", json.dumps(bench_meta), flush=True)

    summary_path = results_dir / "legal_latchgate_pilot_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {"benchmark": bench_meta, "models": {}}

    dtype = _select_compute_dtype(device)

    for model_id in models:
        if model_id in summary["models"]:
            print(f"=== Skipping already-completed model {model_id} (loaded from checkpoint) ===", flush=True)
            continue

        cfg = MODEL_CONFIGS.get(model_id)
        t0_m = time.perf_counter()
        print(f"\n=== Loading {model_id} on {device} (dtype={dtype}) ===", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = _load_model_adaptive(model_id, device, dtype)

        num_layers = len(model.model.layers)
        layer_index = cfg["layer_index"] if cfg is not None else int(round(0.5714 * num_layers))
        slug = model_id.split("/")[-1].lower()
        cb_ckpt = results_dir / f"partial_cb_{slug}.json"
        print(f"Loaded {model_id}: Layer {layer_index}/{num_layers} ({layer_index / num_layers:.1%})", flush=True)

        if cb_ckpt.is_file():
            print(f"--- Loaded cached Study 1 Closed-Book result from {cb_ckpt.name} ---", flush=True)
            cb_res = json.loads(cb_ckpt.read_text(encoding="utf-8"))
        else:
            print(f"--- Study 1: Closed-Book Legal Citations & Holdings ({model_id}) ---", flush=True)
            cb_ext = extract_closed_book_features_and_rollouts(
                model,
                tokenizer,
                cb_items,
                layer_index=layer_index,
                device=device,
            )
            cb_res = evaluate_closed_book_detectors_and_runtime(
                cb_items,
                cb_ext,
                backbone_id=model_id,
                layer_index=layer_index,
                num_layers=num_layers,
                checkpoint_dir=checkpoint_dir,
                device=device,
            )
            cb_ckpt.write_text(json.dumps(cb_res, indent=2) + "\n", encoding="utf-8")
            _flush_drive_checkpoints(results_dir, checkpoint_dir)
        print("Closed-Book Result:", json.dumps(cb_res["heldout_auroc"]), flush=True)
        print("Closed-Book Runtime:", json.dumps(cb_res["heldout_runtime"]), flush=True)

        print(f"--- Study 2: Long-Context Contract Diligence ({model_id}) ---", flush=True)
        lc_res = run_long_context_study(
            model,
            tokenizer,
            lc_items,
            backbone_id=model_id,
            layer_index=layer_index,
            num_layers=num_layers,
            checkpoint_dir=checkpoint_dir,
            max_input_tokens=max_input_tokens,
            device=device,
        )
        print("Long-Context AUROC:", lc_res["heldout_auroc"], flush=True)
        print("Long-Context Metrics:", json.dumps(lc_res["heldout_metrics"]), flush=True)

        summary["models"][model_id] = {
            "wall_clock_seconds": round(time.perf_counter() - t0_m, 1),
            "closed_book": cb_res,
            "long_context": lc_res,
        }
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        _flush_drive_checkpoints(results_dir, checkpoint_dir)

        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    figs = render_legal_figures(summary, figures_dir=figures_dir)
    summary["figures"] = figs
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== Legal-LatchGate Pilot Complete ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="legal-latchgate")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run-pilot")
    run_p.add_argument(
        "--models",
        nargs="+",
        default=["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"],
    )
    run_p.add_argument("--results-dir", type=Path, default=Path("results"))
    run_p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    run_p.add_argument("--figures-dir", type=Path, default=Path("figures"))
    run_p.add_argument("--cache-dir", type=Path, default=Path("/tmp/hf_legal_cache"))
    run_p.add_argument("--max-input-tokens", type=int, default=8192)
    run_p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args(argv)
    if args.cmd == "run-pilot":
        run_pilot(
            models=args.models,
            results_dir=args.results_dir,
            checkpoint_dir=args.checkpoint_dir,
            figures_dir=args.figures_dir,
            cache_dir=args.cache_dir,
            max_input_tokens=args.max_input_tokens,
            device=args.device,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
