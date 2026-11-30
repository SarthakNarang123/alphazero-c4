"""Make every figure in results/ from the json/jsonl outputs.

    python experiments/plots.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
BLUE, ORANGE, GREY = "#2563eb", "#ea580c", "#6b7280"


def training_curves(run: str) -> None:
    log = RES / f"train_log_{run}.jsonl"
    if not log.exists():
        return
    rows = [json.loads(x) for x in open(log)]
    it = [r["iteration"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    ax[0].plot(it, [r["p_loss"] for r in rows], color=BLUE, label="policy (cross-entropy)")
    ax[0].plot(it, [r["v_loss"] for r in rows], color=ORANGE, label="value (MSE)")
    ax[0].set_title("Training loss"); ax[0].set_xlabel("iteration"); ax[0].legend()
    ax[1].plot(it, [r["mean_len"] for r in rows], color=BLUE)
    ax[1].set_title("Mean self-play game length (plies)"); ax[1].set_xlabel("iteration")
    ax[2].plot([r["total_positions"] / 1000 for r in rows], [r["p_loss"] for r in rows], color=BLUE)
    ax[2].set_title("Policy loss vs positions generated"); ax[2].set_xlabel("positions (thousands)")
    fig.tight_layout(); fig.savefig(RES / f"training_{run}.png"); plt.close(fig)


def accuracy_curves(run: str) -> None:
    f = RES / f"accuracy_{run}.json"
    if not f.exists():
        return
    d = json.load(open(f))
    key = f"mcts{d['sims']}"
    it = [r["iteration"] for r in d["rows"]]
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for k, lab, col in (("policy", "raw policy (no search)", ORANGE), (key, f"MCTS {d['sims']} sims", BLUE)):
        ax.plot(it, [100 * r[k]["value_preserving"] for r in d["rows"]], "-o", ms=3, color=col, label=f"{lab}: value-preserving")
        ax.plot(it, [100 * r[k]["optimal"] for r in d["rows"]], "--", color=col, alpha=0.7, label=f"{lab}: exactly optimal")
    ax.set_xlabel("training iteration"); ax.set_ylabel("% of positions")
    ax.set_title(f"Move accuracy vs perfect solver (n={d['n_positions']})")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(RES / f"accuracy_{run}.png"); plt.close(fig)


def accuracy_vs_sims(run: str) -> None:
    f = RES / f"accuracy_vs_sims_{run}.json"
    if not f.exists():
        return
    d = json.load(open(f))
    s = [max(r["sims"], 1) for r in d["rows"]]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(s, [100 * r["value_preserving"] for r in d["rows"]], "-o", color=BLUE, label="value-preserving")
    ax.plot(s, [100 * r["optimal"] for r in d["rows"]], "-s", color=ORANGE, label="exactly optimal")
    ax.set_xscale("log"); ax.set_xlabel("MCTS simulations per move (1 = raw policy)")
    ax.set_ylabel("% of positions"); ax.set_title(f"Test-time search, iteration {d['iteration']}")
    ax.legend(); fig.tight_layout(); fig.savefig(RES / f"accuracy_vs_sims_{run}.png"); plt.close(fig)


def elo(run: str) -> None:
    f = RES / f"elo_{run}.json"
    if not f.exists():
        return
    d = json.load(open(f))
    names = [n for n in d["elo"] if n.startswith("iter")]
    it = [int(n[4:]) for n in names]
    e = [d["elo"][n] for n in names]
    lo = [d["elo"][n] - d["ci95"][n][0] for n in names]
    hi = [d["ci95"][n][1] - d["elo"][n] for n in names]
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.errorbar(it, e, yerr=[lo, hi], fmt="-o", ms=3, color=BLUE, capsize=2, label=f"agent, MCTS {d['sims']} sims")
    for n, ls in (("random", ":"), (f"uct{d['uct_sims']}", "--")):
        ax.axhline(d["elo"][n], color=GREY, ls=ls, label=f"{n} ({d['elo'][n]:.0f})")
    ax.set_xlabel("training iteration"); ax.set_ylabel("Elo (random = 0)")
    ax.set_title("Elo ladder (95% bootstrap CI)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(RES / f"elo_{run}.png"); plt.close(fig)


def ablations() -> None:
    f = RES / "ablations.json"
    if not f.exists():
        return
    d = json.load(open(f))
    runs = ["main", "main_seed1", "small", "nonoise", "main_iter40"]
    labels = ["main\n(it 15)", "main seed 1\n(it 15)", "small net\n(it 15)", "no noise\n(it 15)", "main\n(it 40)"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    x = range(len(runs))
    for k, (key, col, off) in enumerate((("policy", ORANGE, -0.18), ("mcts100", BLUE, 0.18))):
        acc = d["accuracy"]
        m = [100 * acc[r][key]["value_preserving"] for r in runs]
        lo = [m[i] - 100 * acc[r][key]["value_preserving_ci95"][0] for i, r in enumerate(runs)]
        hi = [100 * acc[r][key]["value_preserving_ci95"][1] - m[i] for i, r in enumerate(runs)]
        ax[0].bar([i + off for i in x], m, 0.36, yerr=[lo, hi], capsize=2, color=col,
                  label="raw policy" if key == "policy" else "MCTS 100 sims")
    ax[0].set_xticks(list(x)); ax[0].set_xticklabels(labels, fontsize=8)
    ax[0].set_ylim(60, 100); ax[0].set_ylabel("value-preserving moves (%)")
    ax[0].set_title("Move accuracy (95% bootstrap CI)"); ax[0].legend(fontsize=8)
    names = ["uct500", "main", "main_seed1", "small", "nonoise"]
    e = [d["elo"][n] for n in names]
    lo = [d["elo"][n] - d["elo_ci95"][n][0] for n in names]
    hi = [d["elo_ci95"][n][1] - d["elo"][n] for n in names]
    ax[1].bar(range(len(names)), e, yerr=[lo, hi], capsize=2, color=[GREY, BLUE, BLUE, ORANGE, ORANGE])
    ax[1].set_xticks(range(len(names)))
    ax[1].set_xticklabels(["UCT-500", "main", "main seed 1", "small net", "no noise"], fontsize=8)
    ax[1].axhline(0, color="black", lw=0.6)
    ax[1].set_ylabel("Elo relative to main (it 15)"); ax[1].set_title("Round robin, MCTS 50 (95% CI)")
    fig.tight_layout(); fig.savefig(RES / "ablations.png"); plt.close(fig)


if __name__ == "__main__":
    runs = sys.argv[1:] or ["main"]
    for r in runs:
        training_curves(r); accuracy_curves(r); accuracy_vs_sims(r); elo(r)
    ablations()
    print("figures written to", RES)


def ablation_training() -> None:
    """Training curves of the 15-iteration ablation runs vs the main run's first 15."""
    runs = [("main", "main (seed 0)", BLUE, "-"), ("main_seed1", "main (seed 1)", BLUE, "--"),
            ("small", "small net", ORANGE, "-"), ("nonoise", "no noise", GREY, "-")]
    if not all((RES / f"train_log_{r}.jsonl").exists() for r, *_ in runs):
        return
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for r, lab, col, ls in runs:
        rows = [json.loads(x) for x in open(RES / f"train_log_{r}.jsonl")][:15]
        it = [x["iteration"] for x in rows]
        ax[0].plot(it, [x["p_loss"] for x in rows], ls, color=col, label=lab)
        ax[1].plot(it, [x["v_loss"] for x in rows], ls, color=col)
        ax[2].plot(it, [x["t_total"] / 60 for x in rows], ls, color=col)
    ax[0].set_title("Policy loss"); ax[1].set_title("Value loss (MSE)")
    ax[2].set_title("Wall-clock per iteration (min)")
    for a in ax:
        a.set_xlabel("iteration")
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(RES / "training_ablations.png"); plt.close(fig)


if __name__ == "__main__":
    ablation_training()
