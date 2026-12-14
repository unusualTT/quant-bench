"""Experiment runner: sweeps schemes x batch sizes x prompt lengths."""

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np

from .env import environment_metadata
from .metrics import percentile_ms, quality_metrics
from .model import KVCache, ModelConfig, TinyDecoder, init_weights, sample_sequences
from .roofline import _from_dict, load_yaml

SCHEMA_VERSION = 1
LATENCY_FIELDS = [
    "scheme", "batch", "prompt_len", "decode_tokens", "prefill_ms_p50", "prefill_ms_p95",
    "decode_ms_p50", "decode_ms_p95", "tokens_per_s", "weight_mb", "kv_cache_mb",
]
QUALITY_FIELDS = ["scheme", "weight_mb", "logit_mse", "kl_div", "top1_agreement", "perplexity"]

DEFAULTS = {
    "name": "experiment",
    "schemes": ["fp32", "fp16", "int8", "int4", "fp8"],
    "batch_sizes": [1],
    "prompt_lens": [32],
    "decode_tokens": 16,
    "warmup": 1,
    "repeats": 3,
    "group_size": 32,
    "quality": {"num_sequences": 8, "seq_len": 64, "seed": 1234},
    "output_dir": "results",
}


def load_config(path: str | Path) -> dict:
    cfg = {**DEFAULTS, **load_yaml(path)}
    cfg["quality"] = {**DEFAULTS["quality"], **cfg.get("quality", {})}
    return cfg


def time_generation(model: TinyDecoder, batch: int, prompt_len: int, n_new: int,
                    rng: np.random.Generator) -> tuple[float, list[float], int]:
    """One prefill + greedy decode; returns (prefill_s, per-step decode_s, kv bytes)."""
    cache = KVCache(model.cfg, batch, prompt_len + n_new)
    prompt = rng.integers(0, model.cfg.vocab_size, (batch, prompt_len))
    t0 = time.perf_counter()
    logits = model.forward(prompt, cache)
    prefill = time.perf_counter() - t0
    steps = []
    nxt = logits[:, -1].argmax(-1)[:, None]
    for _ in range(n_new):
        t0 = time.perf_counter()
        logits = model.forward(nxt, cache)
        steps.append(time.perf_counter() - t0)
        nxt = logits[:, -1].argmax(-1)[:, None]
    return prefill, steps, cache.used_bytes()


def run_experiment(cfg: dict, log=print) -> dict:
    mcfg = _from_dict(ModelConfig, cfg["model"])
    needed = max(cfg["prompt_lens"]) + cfg["decode_tokens"]
    mcfg.max_seq_len = max(mcfg.max_seq_len, needed, cfg["quality"]["seq_len"])
    weights = init_weights(mcfg)
    ref = TinyDecoder(mcfg, weights, "fp32")
    q = cfg["quality"]
    held_out = sample_sequences(ref, q["num_sequences"], q["seq_len"], q["seed"])
    ref_logits = ref.forward(held_out)

    quality, latency = [], []
    for scheme in cfg["schemes"]:
        model = TinyDecoder(mcfg, weights, scheme, cfg["group_size"])
        wmb = model.weight_bytes() / 1e6
        qm = quality_metrics(ref_logits, model.forward(held_out), held_out)
        quality.append({"scheme": scheme, "weight_mb": wmb, **qm})
        log(f"[{scheme}] weights {wmb:.2f} MB  KL {qm['kl_div']:.2e}  ppl {qm['perplexity']:.3f}")
        for batch in cfg["batch_sizes"]:
            for plen in cfg["prompt_lens"]:
                rng = np.random.default_rng(0)
                for _ in range(cfg["warmup"]):
                    time_generation(model, batch, plen, cfg["decode_tokens"], rng)
                prefills, steps = [], []
                for _ in range(cfg["repeats"]):
                    p, s, kv = time_generation(model, batch, plen, cfg["decode_tokens"], rng)
                    prefills.append(p)
                    steps.extend(s)
                d50 = percentile_ms(steps, 50)
                row = {
                    "scheme": scheme, "batch": batch, "prompt_len": plen,
                    "decode_tokens": cfg["decode_tokens"],
                    "prefill_ms_p50": percentile_ms(prefills, 50),
                    "prefill_ms_p95": percentile_ms(prefills, 95),
                    "decode_ms_p50": d50, "decode_ms_p95": percentile_ms(steps, 95),
                    "tokens_per_s": batch / (d50 / 1e3), "weight_mb": wmb, "kv_cache_mb": kv / 1e6,
                }
                latency.append(row)
                log(f"  B={batch:<3d} prompt={plen:<4d} prefill {row['prefill_ms_p50']:.2f} ms  "
                    f"decode p50 {d50:.2f} ms  {row['tokens_per_s']:.1f} tok/s")
    return {
        "schema_version": SCHEMA_VERSION,
        "meta": environment_metadata(),
        "config": {**cfg, "model": mcfg.to_dict()},
        "quality": quality,
        "latency": latency,
    }


def write_results(results: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = results["meta"]["timestamp_utc"].replace(":", "").replace("-", "")[:15]
    base = out / f"{results['config']['name']}-{stamp}"
    json_path = base.with_suffix(".json")
    json_path.write_text(json.dumps(results, indent=2))
    for kind, fields in (("latency", LATENCY_FIELDS), ("quality", QUALITY_FIELDS)):
        with open(f"{base}-{kind}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(results[kind])
    shutil.copyfile(json_path, out / "latest.json")
    return json_path


def validate_results(results: dict) -> None:
    """Raise ValueError if ``results`` does not match the expected schema."""
    for key in ("schema_version", "meta", "config", "quality", "latency"):
        if key not in results:
            raise ValueError(f"missing key {key!r}")
    if results["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported schema_version")
    for kind, fields in (("latency", LATENCY_FIELDS), ("quality", QUALITY_FIELDS)):
        for row in results[kind]:
            missing = set(fields) - set(row)
            if missing:
                raise ValueError(f"{kind} row missing {sorted(missing)}")
