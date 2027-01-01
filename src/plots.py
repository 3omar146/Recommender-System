"""One look for every figure in the report."""
import matplotlib
import matplotlib.pyplot as plt

from common import RES_DIR

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, SOFT, GRID, FAINT = "#191919", "#666666", "#e6e6e6", "#d4d4d4"

matplotlib.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False})


def save(fig, name, show=False):
    fig.savefig(RES_DIR / name, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def bars(labels, values, title, name, highlight=(), xlabel="", fmt="{:.2f}", show=False):
    """Horizontal bars, best at the top, with the number at the end of each bar."""
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(labels) + 1.2))
    ax.barh(range(len(labels)), values, height=0.55, color=[ORANGE if x in highlight else BLUE for x in labels])
    ax.set_yticks(range(len(labels)), labels, color=INK)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlim(0, max(values) * 1.12)
    for i, v in enumerate(values):
        ax.text(v + max(values) * 0.012, i, fmt.format(v), va="center", color=INK)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    save(fig, name, show)


def training_curves(show=False):
    """Validation accuracy per epoch for the models trained so far."""
    import pandas as pd
    runs = [(c, RES_DIR / f"history_{c}.csv") for c in ("rnn", "lstm", "gru", "transformer")]
    runs = [(c, pd.read_csv(p)) for c, p in runs if p.exists()]
    if not runs:
        return
    color = {"rnn": BLUE, "lstm": ORANGE, "gru": AQUA, "transformer": YELLOW}
    label = {"transformer": "Transformer"}
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for cell, h in runs:
        ax.plot(h["epoch"], h["val_accuracy"], color=color[cell], lw=2, label=label.get(cell, cell.upper()))
        best = h.loc[h["val_accuracy"].idxmax()]
        ax.scatter(best["epoch"], best["val_accuracy"], s=48, color=color[cell], edgecolor="white", linewidth=1.5, zorder=3)
    ax.grid(axis="y")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel("epoch (the dot is the epoch we keep)")
    ax.set_ylabel("validation accuracy")
    ax.set_title("Guessing the product type")
    ax.legend(loc="lower right")
    save(fig, "training_curves.png", show)


def data_overview(products, show=False):
    """Products per category, biggest first."""
    counts = products["category"].value_counts()
    bars(counts.index.tolist(), counts.tolist(), "Products in each category after cleaning", "data_overview.png",
         fmt="{:,.0f}", show=show)


def compare_models(results, title, name, show=False):
    """Precision@10 of each model alone."""
    r = results.sort_values("precision_full_text", ascending=False)
    bars(r["model"].tolist(), r["precision_full_text"].tolist(), title, name, fmt="{:.3f}", show=show)
