import pickle

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

# single-hue light->dark blue ramp
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f7fbff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)


def plot_transition_matrix(t_mat, state_labels=None, gamma=0.5, ax=None, cbar=True):
    """
    Annotated heatmap of an HMM transition matrix (row = from, column = to).

    gamma < 1 stretches the low end of the color scale so small off-diagonal
    transitions stay visible next to the large self-transition probabilities.
    Exact zeros are drawn as a dash.
    """
    n = t_mat.shape[0]
    if state_labels is None:
        state_labels = [str(i) for i in range(n)]
    if ax is None:
        fig, ax = plt.subplots(figsize=(0.75 * n + 1.6, 0.75 * n + 0.6))
    else:
        fig = ax.figure

    norm = PowerNorm(gamma=gamma, vmin=0, vmax=1)
    im = ax.imshow(t_mat, cmap=BLUES, norm=norm)

    # thin white gaps between cells
    for k in range(1, n):
        ax.axhline(k - 0.5, color="white", linewidth=2)
        ax.axvline(k - 0.5, color="white", linewidth=2)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(n):
        for j in range(n):
            p = t_mat[i, j]
            text = "–" if p == 0 else (f"{p:.2f}" if p >= 0.01 else "<.01")
            r, g, b, _ = BLUES(norm(p))
            dark_cell = 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45
            ax.text(j, i, text, ha="center", va="center", fontsize=9,
                    color="white" if dark_cell else "#333333",
                    fontweight="bold" if i == j else "normal")

    ax.set_xticks(range(n), state_labels)
    ax.set_yticks(range(n), state_labels)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("to state")
    ax.set_ylabel("from state")
    ax.tick_params(which="major", length=0)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)

    if cbar:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                          ticks=[0, 0.01, 0.05, 0.1, 0.25, 0.5, 1])
        cb.ax.set_yticklabels(["0", ".01", ".05", ".1", ".25", ".5", "1"])
        cb.set_label("transition probability")
        cb.outline.set_visible(False)
    return fig, ax


if __name__ == "__main__":
    hmm = pickle.load(open("hb_hmm_fit_results.pkl", "rb"))
    fig, ax = plot_transition_matrix(hmm["transition_mat"])
    fig.tight_layout()
    fig.savefig("transition_matrix.pdf", bbox_inches="tight")
    fig.savefig("transition_matrix.png", dpi=300, bbox_inches="tight")
