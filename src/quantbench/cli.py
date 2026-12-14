"""Command-line interface: ``qbench run | report | roofline | probe-hw``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from . import __version__


def _cmd_run(args) -> int:
    from .harness import load_config, run_experiment, write_results

    cfg = load_config(args.config)
    path = write_results(run_experiment(cfg), args.out or cfg["output_dir"])
    print(f"wrote {path}")
    return 0


def _cmd_report(args) -> int:
    from .report import generate_report

    for p in generate_report(args.results, args.out):
        print(f"wrote {p}")
    return 0


def _cmd_roofline(args) -> int:
    from .quant import SCHEMES
    from .roofline import crossover_batch, decode_step, load_arch, load_hardware, plot_roofline

    arch, hw = load_arch(args.model), load_hardware(args.hw)
    schemes = args.schemes.split(",") if args.schemes else list(SCHEMES)
    batches = [int(b) for b in args.batches.split(",")]
    print(f"model: {arch.name}  linear params {arch.linear_params / 1e9:.2f}B, "
          f"head {arch.head_params / 1e6:.0f}M")
    print(f"hardware: {hw.name} [{hw.source}]  {hw.mem_bandwidth_gbs:g} GB/s, "
          f"{hw.peak_tflops:g} TFLOP/s, ridge {hw.ridge_point:.1f} FLOPs/byte")
    print(f"decode step at context {args.seq_len} (modelled, not measured)\n")
    print(f"{'scheme':<6} {'batch':>5} {'weights GB':>10} {'KV GB':>8} {'AI':>8} "
          f"{'ms/step':>9} {'tok/s':>10}  bound")
    for s in schemes:
        for b in batches:
            r = decode_step(arch, hw, s, b, args.seq_len, args.group_size)
            note = "" if r["fits_in_memory"] else "  (exceeds memory capacity)"
            print(f"{s:<6} {b:>5} {r['weight_gb']:>10.2f} {r['kv_gb']:>8.2f} "
                  f"{r['intensity']:>8.1f} {r['step_ms']:>9.2f} {r['tokens_per_s']:>10.1f}  "
                  f"{r['bound']}{note}")
    print("\ncompute-bound crossover batch:")
    for s in schemes:
        x = crossover_batch(arch, hw, s, args.seq_len, args.group_size)
        print(f"  {s:<6} " + ("never (KV traffic dominates)" if x is None else f"{x:.1f}"))
    if args.plot:
        plot_roofline(arch, hw, schemes, args.seq_len, batches, args.plot, args.group_size)
        print(f"\nwrote {args.plot}")
    return 0


def _cmd_probe(args) -> int:
    from .env import probe_local_cpu

    prof = probe_local_cpu()
    text = "# Measured by `qbench probe-hw`; re-run on your machine.\n" + yaml.safe_dump(
        prof, sort_keys=False, width=100)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="qbench", description=__doc__)
    p.add_argument("--version", action="version", version=f"qbench {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a benchmark sweep from a YAML config")
    r.add_argument("config")
    r.add_argument("--out", help="output directory (default: config output_dir)")
    r.set_defaults(fn=_cmd_run)

    rp = sub.add_parser("report", help="render Markdown + PNG charts from a results JSON")
    rp.add_argument("results")
    rp.add_argument("--out", default="reports")
    rp.set_defaults(fn=_cmd_report)

    rf = sub.add_parser("roofline", help="analytic decode roofline for a model + hardware")
    rf.add_argument("--model", required=True)
    rf.add_argument("--hw", required=True)
    rf.add_argument("--seq-len", type=int, default=2048)
    rf.add_argument("--batches", default="1,8,32,128")
    rf.add_argument("--schemes", default="")
    rf.add_argument("--group-size", type=int, default=128)
    rf.add_argument("--plot", help="write a roofline PNG to this path")
    rf.set_defaults(fn=_cmd_roofline)

    ph = sub.add_parser("probe-hw", help="measure local CPU bandwidth/FLOPs into a profile")
    ph.add_argument("--out")
    ph.set_defaults(fn=_cmd_probe)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
