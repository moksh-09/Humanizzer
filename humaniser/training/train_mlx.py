"""Section 2 — Reproducible Apple MLX QLoRA Training & Held-Out Test Evaluator.

Fine-tunes `mlx-community/Qwen2.5-3B-Instruct-4bit` on the curated V6.1 human editorial &
2-3 sentence contextual reconstruction dataset (`data/v6_training/mlx_sft/`) using real
Apple Metal QLoRA parameter updates (`mlx_lm lora`), saves actual adapter weights
(`models/v6_mlx_adapter/adapters.safetensors` + `adapter_config.json`), and evaluates
Base vs Fine-Tuned performance on the strictly held-out `test.jsonl`.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from humaniser.linguistic.diagnostics_v6 import compute_linguistic_diagnostics
from humaniser.llm.mlx_provider import DEFAULT_MLX_ADAPTER_PATH, DEFAULT_MLX_MODEL, LocalMLXProvider
from humaniser.training.dataset_pipeline import pair_preserves_numbers

DEFAULT_DATA_DIR = "data/v6_training/mlx_sft"
DEFAULT_CONFIG_PATH = "models/v6_mlx_adapter/mlx_v6_train_config.yaml"


def write_training_yaml(
    config_path: Path,
    *,
    model: str = DEFAULT_MLX_MODEL,
    data_dir: str = DEFAULT_DATA_DIR,
    adapter_path: str = DEFAULT_MLX_ADAPTER_PATH,
    iters: int = 240,
    batch_size: int = 1,
    grad_accumulation_steps: int = 4,
    num_layers: int = 12,
    lora_rank: int = 16,
    lora_scale: float = 32.0,
    lora_dropout: float = 0.05,
    learning_rate: float = 2.0e-5,
    max_seq_length: int = 1024,
    seed: int = 42,
) -> Path:
    """Write reproducible Apple M4 16GB MLX QLoRA YAML config (verified against mlx-lm==0.32.2)."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model": model,
        "train": True,
        "test": True,
        "data": data_dir,
        "fine_tune_type": "lora",
        "optimizer": "adamw",
        "mask_prompt": True,
        "num_layers": num_layers,
        "batch_size": batch_size,
        "grad_accumulation_steps": grad_accumulation_steps,
        "iters": iters,
        "val_batches": 25,
        "test_batches": 40,
        "learning_rate": learning_rate,
        "lr_schedule": {
            "name": "cosine_decay",
            "warmup": 20,
            "warmup_init": 1.0e-6,
            "arguments": [learning_rate, iters, 2.0e-6],
        },
        "steps_per_report": 20,
        "steps_per_eval": 60,
        "save_every": 120,
        "adapter_path": adapter_path,
        "max_seq_length": max_seq_length,
        "grad_checkpoint": True,
        "seed": seed,
        "lora_parameters": {
            "rank": lora_rank,
            "scale": lora_scale,
            "dropout": lora_dropout,
        },
    }
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return config_path


def _parse_mlx_log_metrics(log_text: str) -> dict[str, Any]:
    clean = re.sub(r"\x1b\[[0-9;]*m", "", log_text)
    train_losses = [
        {"iter": int(m.group(1)), "train_loss": float(m.group(2))}
        for m in re.finditer(r"^\s*(\d+)\s+([0-9]+\.[0-9]+)\s*[▼▲]", clean, re.MULTILINE)
    ]
    if not train_losses:
        train_losses = [
            {"iter": int(m.group(1)), "train_loss": float(m.group(2))}
            for m in re.finditer(r"Iter\s+(\d+):\s+Train loss\s+([0-9]+(?:\.[0-9]+)?)", clean)
        ]
    val_losses = [
        {"iter": int(m.group(1)), "val_loss": float(m.group(2))}
        for m in re.finditer(r"^\s*(\d+)\s+val\s+([0-9]+\.[0-9]+)", clean, re.MULTILINE)
    ]
    if not val_losses:
        val_losses = [
            {"iter": int(m.group(1)), "val_loss": float(m.group(2))}
            for m in re.finditer(r"Iter\s+(\d+):\s+Val loss\s+([0-9]+(?:\.[0-9]+)?)", clean)
        ]
    test_m = re.search(r"Test loss\s+([0-9]+(?:\.[0-9]+)?),\s+Test ppl\s+([0-9]+(?:\.[0-9]+)?)", clean)
    peak_m = re.findall(r"Peak mem\s+([0-9]+(?:\.[0-9]+)?)\s+GB", clean)
    return {
        "train_curve": train_losses,
        "val_curve": val_losses,
        "initial_val_loss": val_losses[0]["val_loss"] if val_losses else None,
        "final_val_loss": val_losses[-1]["val_loss"] if val_losses else None,
        "test_loss": float(test_m.group(1)) if test_m else None,
        "test_ppl": float(test_m.group(2)) if test_m else None,
        "peak_gpu_mem_gb": max((float(x) for x in peak_m), default=None),
    }


def evaluate_base_vs_finetuned_on_test(
    test_jsonl: Path,
    *,
    model: str = DEFAULT_MLX_MODEL,
    adapter_path: str = DEFAULT_MLX_ADAPTER_PATH,
    sample_n: int = 12,
) -> dict[str, Any]:
    """Compare Base Qwen2.5-3B vs Fine-Tuned MLX QLoRA Adapter on held-out test.jsonl."""
    rows = [json.loads(line) for line in test_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Prefer multi-sentence contextual rows first for meaningful structural comparison
    sample = rows[:sample_n]

    base_prov = LocalMLXProvider(model=model, adapter_path=None)
    ft_prov = LocalMLXProvider(model=model, adapter_path=adapter_path)

    results: list[dict[str, Any]] = []
    base_num_ok = 0
    ft_num_ok = 0
    base_cvs: list[float] = []
    ft_cvs: list[float] = []
    base_openers: list[float] = []
    ft_openers: list[float] = []
    base_ppls: list[float] = []
    ft_ppls: list[float] = []

    for idx, row in enumerate(sample):
        msgs = row["messages"]
        sys_p, usr_p, ref_tgt = msgs[0]["content"], msgs[1]["content"], msgs[2]["content"]
        src_txt = usr_p.split("SOURCE TEXT:\n", 1)[-1].strip()

        b_out = base_prov.generate(sys_p, usr_p, temperature=0.55, max_tokens=320) or ""
        f_out = ft_prov.generate(sys_p, usr_p, temperature=0.55, max_tokens=320) or ""

        b_ok = pair_preserves_numbers(src_txt, b_out)
        f_ok = pair_preserves_numbers(src_txt, f_out)
        if b_ok:
            base_num_ok += 1
        if f_ok:
            ft_num_ok += 1

        # Score both generations under the frozen BASE model for consistent reference perplexity comparison
        b_diag = compute_linguistic_diagnostics(b_out, mlx_scorer=base_prov).to_dict()
        f_diag = compute_linguistic_diagnostics(f_out, mlx_scorer=base_prov).to_dict()
        base_cvs.append(b_diag["sentence_length_distribution"]["cv"])
        ft_cvs.append(f_diag["sentence_length_distribution"]["cv"])
        base_openers.append(b_diag["sentence_opening_repetition"]["opener_diversity"])
        ft_openers.append(f_diag["sentence_opening_repetition"]["opener_diversity"])

        bp = b_diag["diagnostic_perplexity"].get("neural_mlx", {}).get("paragraph_perplexity")
        fp = f_diag["diagnostic_perplexity"].get("neural_mlx", {}).get("paragraph_perplexity")
        if isinstance(bp, (int, float)):
            base_ppls.append(float(bp))
        if isinstance(fp, (int, float)):
            ft_ppls.append(float(fp))

        results.append(
            {
                "idx": idx,
                "source": src_txt,
                "human_reference": ref_tgt,
                "base_output": b_out,
                "finetuned_output": f_out,
                "base_numbers_ok": b_ok,
                "finetuned_numbers_ok": f_ok,
                "base_ref_ppl_diagnostic": bp,
                "finetuned_ref_ppl_diagnostic": fp,
            }
        )

    return {
        "samples_evaluated": len(sample),
        "base_number_preservation_rate": round(base_num_ok / max(len(sample), 1), 3),
        "finetuned_number_preservation_rate": round(ft_num_ok / max(len(sample), 1), 3),
        "base_mean_length_cv": round(sum(base_cvs) / max(len(base_cvs), 1), 3),
        "finetuned_mean_length_cv": round(sum(ft_cvs) / max(len(ft_cvs), 1), 3),
        "base_mean_opener_diversity": round(sum(base_openers) / max(len(base_openers), 1), 3),
        "finetuned_mean_opener_diversity": round(sum(ft_openers) / max(len(ft_openers), 1), 3),
        "base_mean_ref_ppl_diagnostic": round(sum(base_ppls) / len(base_ppls), 2) if base_ppls else None,
        "finetuned_mean_ref_ppl_diagnostic": round(sum(ft_ppls) / len(ft_ppls), 2) if ft_ppls else None,
        "examples": results[:5],
    }


def run_mlx_training(
    *,
    model: str = DEFAULT_MLX_MODEL,
    data_dir: str = DEFAULT_DATA_DIR,
    adapter_path: str = DEFAULT_MLX_ADAPTER_PATH,
    iters: int = 240,
    num_layers: int = 12,
    lora_rank: int = 16,
    learning_rate: float = 2.0e-5,
) -> dict[str, Any]:
    """Run real Apple MLX QLoRA training + base-vs-finetuned held-out test evaluation."""
    adapter_dir = Path(adapter_path)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = write_training_yaml(
        adapter_dir / "mlx_v6_train_config.yaml",
        model=model,
        data_dir=data_dir,
        adapter_path=str(adapter_dir),
        iters=iters,
        num_layers=num_layers,
        lora_rank=lora_rank,
        learning_rate=learning_rate,
    )

    # 1. Measure BASE model held-out test loss/perplexity before fine-tuning
    base_eval_cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", model,
        "--data", data_dir,
        "--test",
        "--test-batches", "40",
        "--batch-size", "1",
        "--max-seq-length", "1024",
    ]
    t0 = time.perf_counter()
    base_proc = subprocess.run(base_eval_cmd, capture_output=True, text=True, check=False)
    base_log = (base_proc.stdout or "") + "\n" + (base_proc.stderr or "")
    base_metrics = _parse_mlx_log_metrics(base_log)

    # 2. Run actual QLoRA fine-tuning + post-training test evaluation
    train_cmd = [sys.executable, "-m", "mlx_lm", "lora", "-c", str(cfg_path)]
    t_train_start = time.perf_counter()
    train_proc = subprocess.run(train_cmd, capture_output=True, text=True, check=False)
    train_elapsed = round(time.perf_counter() - t_train_start, 2)
    train_log = (train_proc.stdout or "") + "\n" + (train_proc.stderr or "")
    (adapter_dir / "training.log").write_text(train_log, encoding="utf-8")
    if train_proc.returncode != 0:
        raise RuntimeError(f"mlx_lm lora failed (rc={train_proc.returncode}):\n{train_log[-2000:]}")

    ft_metrics = _parse_mlx_log_metrics(train_log)
    adapter_file = adapter_dir / "adapters.safetensors"
    adapter_size_mb = round(adapter_file.stat().st_size / (1024 * 1024), 2) if adapter_file.exists() else 0.0

    # 3. Generative base vs fine-tuned comparison on held-out test.jsonl
    gen_eval = evaluate_base_vs_finetuned_on_test(
        Path(data_dir) / "test.jsonl",
        model=model,
        adapter_path=str(adapter_dir),
        sample_n=12,
    )

    summary = {
        "model": model,
        "adapter_path": str(adapter_dir),
        "adapter_weights_mb": adapter_size_mb,
        "config_yaml": str(cfg_path),
        "train_elapsed_seconds": train_elapsed,
        "total_elapsed_seconds": round(time.perf_counter() - t0, 2),
        "base_test_loss": base_metrics["test_loss"],
        "base_test_ppl_on_human_revisions": base_metrics["test_ppl"],
        "finetuned_training": ft_metrics,
        "heldout_generation_eval": gen_eval,
    }
    (adapter_dir / "training_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def finalize_existing_training_eval(
    *,
    model: str = DEFAULT_MLX_MODEL,
    data_dir: str = DEFAULT_DATA_DIR,
    adapter_path: str = DEFAULT_MLX_ADAPTER_PATH,
    sample_n: int = 12,
) -> dict[str, Any]:
    """Compute base-vs-finetuned held-out test metrics from an already-trained MLX adapter."""
    adapter_dir = Path(adapter_path)
    cfg_path = adapter_dir / "mlx_v6_train_config.yaml"
    log_path = adapter_dir / "training.log"
    t0 = time.perf_counter()

    base_eval_cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", model,
        "--data", data_dir,
        "--test",
        "--test-batches", "40",
        "--batch-size", "1",
        "--max-seq-length", "1024",
    ]
    base_proc = subprocess.run(base_eval_cmd, capture_output=True, text=True, check=False)
    base_metrics = _parse_mlx_log_metrics((base_proc.stdout or "") + "\n" + (base_proc.stderr or ""))
    ft_metrics = _parse_mlx_log_metrics(log_path.read_text(encoding="utf-8") if log_path.exists() else "")
    adapter_file = adapter_dir / "adapters.safetensors"
    adapter_size_mb = round(adapter_file.stat().st_size / (1024 * 1024), 2) if adapter_file.exists() else 0.0

    gen_eval = evaluate_base_vs_finetuned_on_test(
        Path(data_dir) / "test.jsonl",
        model=model,
        adapter_path=str(adapter_dir),
        sample_n=sample_n,
    )
    summary = {
        "model": model,
        "adapter_path": str(adapter_dir),
        "adapter_weights_mb": adapter_size_mb,
        "config_yaml": str(cfg_path),
        "eval_elapsed_seconds": round(time.perf_counter() - t0, 2),
        "base_test_loss": base_metrics["test_loss"],
        "base_test_ppl_on_human_revisions": base_metrics["test_ppl"],
        "finetuned_training": ft_metrics,
        "heldout_generation_eval": gen_eval,
    }
    (adapter_dir / "training_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    if "--eval-only" in sys.argv:
        out = finalize_existing_training_eval()
    else:
        out = run_mlx_training()
    print(json.dumps(out, indent=2))
