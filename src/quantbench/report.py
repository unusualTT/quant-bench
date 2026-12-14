"""Render Markdown tables and PNG charts from a results JSON."""

from __future__ import annotations

import json
from pathlib import Path

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(TEXT)
    ax.title.set_fontsize(10)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def _fmt(v) -> str:
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-2 or abs(v) >= 1e5):
            return f"{v:.2e}"
        return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
    return str(v)


def markdown_table(rows: list[dict], cols: list[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(_fmt(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def render_markdown(res: dict) -> str:
    m, c = res["meta"], res["config"]
    mc = c["model"]
    return "\n".join([
        f"# quant-bench report: {c['name']}",
        "",
        f"- Measured on: {m['cpu_model']} ({m['cpu_count']} vCPU), {m['platform']}",
        f"- Python {m['python']}, NumPy {m['numpy']}, BLAS: {m['blas']}, commit {m['git_commit']}",
        f"- Timestamp (UTC): {m['timestamp_utc']}",
        f"- Model: {mc['n_layers']} layers, d_model {mc['d_model']}, {mc['n_heads']} heads, "
        f"d_ff {mc['d_ff']}, vocab {mc['vocab_size']}, {mc['pos_encoding']} positions",
        f"- Warmup {c['warmup']}, repeats {c['repeats']}, {c['decode_tokens']} decode steps "
        f"per repeat, INT4 group size {c['group_size']}",
        "",
        "## Quality vs FP32 (held-out sequences sampled from the FP32 model)",
        "",
        markdown_table(res["quality"], ["scheme", "weight_mb", "logit_mse", "kl_div",
                                        "top1_agreement", "perplexity"]),
        "",
        "## CPU latency (NumPy, measured)",
        "",
        markdown_table(res["latency"], ["scheme", "batch", "prompt_len", "prefill_ms_p50",
                                        "decode_ms_p50", "decode_ms_p95", "tokens_per_s",
                                        "kv_cache_mb"]),
        "",
    ])


def plot_latency(res: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    plen = res["config"]["prompt_lens"][0]
    batches = res["config"]["batch_sizes"]
    schemes = [q["scheme"] for q in res["quality"]]
    fig, axes = plt.subplots(1, len(batches), figsize=(4 * len(batches), 3.4), dpi=110,
                             squeeze=False, sharey=False)
    for ax, b in zip(axes[0], batches, strict=True):
        rows = {r["scheme"]: r for r in res["latency"]
                if r["batch"] == b and r["prompt_len"] == plen}
        p50 = [rows[s]["decode_ms_p50"] for s in schemes]
        p95 = [rows[s]["decode_ms_p95"] for s in schemes]
        ax.bar(schemes, p50, width=0.6, color=PALETTE[0], edgecolor="white", linewidth=2)
        ax.scatter(schemes, p95, marker="_", s=200, color=TEXT, linewidths=2, zorder=3,
                   label="p95")
        ax.set(title=f"batch {b}, prompt {plen}", ylabel="decode ms/step (p50 bar, p95 tick)")
        style_axes(ax)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Measured CPU decode latency per step (NumPy, dequant-on-the-fly)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_pareto(res: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=110)
    rows = [q for q in res["quality"] if q["kl_div"] > 0]
    ax.scatter([q["weight_mb"] for q in rows], [q["kl_div"] for q in rows], s=60,
               color=PALETTE[0], edgecolor="white", linewidth=2, zorder=3)
    for q in rows:
        ax.annotate(q["scheme"], (q["weight_mb"], q["kl_div"]), textcoords="offset points",
                    xytext=(6, 4), fontsize=8, color=TEXT)
    ax.set(yscale="log", xlabel="Weight memory (MB)", ylabel="KL(FP32 || scheme), nats/token",
           title="Quality vs weight memory (measured; FP32 KL = 0 not shown)")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def generate_report(results_path: str | Path, out_dir: str | Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    res = json.loads(Path(results_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md = out / "report.md"
    md.write_text(render_markdown(res))
    plot_latency(res, out / "latency.png")
    plot_pareto(res, out / "quality_vs_memory.png")
    return [md, out / "latency.png", out / "quality_vs_memory.png"]
