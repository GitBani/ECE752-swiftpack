import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Patch
from matplotlib.animation import FuncAnimation, PillowWriter

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

INF = np.inf

# Direct edge weights. INF means no direct edge.
# Diagonal entries are zero.
initial_dist = np.array(
    [
        [0, 3, 10, INF],
        [4, 0, 2, 50],
        [8, 6, 0, 4],
        [20, 1, 40, 0],
    ],
    dtype=float,
)

n = len(initial_dist)

# Colors
COLORS = {
    "normal": "#ffffff",
    "pivot": "#dceaff",
    "active": "#f6c76b",
    "improved": "#b5dfc1",
    "past": "#a8d9bd",
    "current": "#90c8e8",
    "future": "#e9edf2",
}


def fmt(x):
    """Format a distance for display."""
    if np.isinf(x):
        return "∞"
    return f"{x:g}"


# ------------------------------------------------------------
# Precompute the Floyd-Warshall animation
# ------------------------------------------------------------

frames = []
D = initial_dist.copy()


def add_frame(frame, repeats=1):
    for _ in range(repeats):
        frames.append(frame)


# Initial state: only direct edges are known.
add_frame(
    {
        "kind": "intro",
        "D": D.copy(),
        "k": None,
        "current": None,
        "changed": set(),
    },
    repeats=4,
)


for k in range(n):

    # --------------------------------------------------------
    # Begin iteration k: allow city k as an intermediate.
    # --------------------------------------------------------

    add_frame(
        {
            "kind": "start",
            "D": D.copy(),
            "k": k,
            "current": None,
            "changed": set(),
        },
        repeats=3,
    )

    changed = set()

    # --------------------------------------------------------
    # Consider every source/destination pair (i, j).
    # --------------------------------------------------------

    for i in range(n):
        for j in range(n):

            old = D[i, j]
            left = D[i, k]
            right = D[k, j]

            candidate = left + right
            improved = candidate < old

            if improved:
                D[i, j] = candidate
                changed.add((i, j))

            add_frame(
                {
                    "kind": "check",
                    "D": D.copy(),
                    "k": k,
                    "current": (i, j),
                    "changed": changed.copy(),
                    "old": old,
                    "left": left,
                    "right": right,
                    "new": D[i, j],
                    "improved": improved,
                },
                repeats=2 if improved else 1,
            )

    # --------------------------------------------------------
    # End iteration k: invariant now holds through city k.
    # --------------------------------------------------------

    add_frame(
        {
            "kind": "complete",
            "D": D.copy(),
            "k": k,
            "current": None,
            "changed": changed.copy(),
        },
        repeats=4,
    )


# ------------------------------------------------------------
# Visualization setup
# ------------------------------------------------------------

fig = plt.figure(figsize=(8, 7.5), facecolor="white")

fig.text(
    0.5,
    0.965,
    "FLOYD–WARSHALL",
    ha="center",
    fontsize=16,
    fontweight="bold",
)

fig.text(
    0.5,
    0.925,
    "Each iteration expands the set of permitted intermediate cities.",
    ha="center",
    fontsize=10,
)

fig.text(
    0.5,
    0.855,
    "ALLOWED INTERMEDIATE CITIES",
    ha="center",
    fontsize=10,
    fontweight="bold",
)

fig.text(
    0.5,
    0.825,
    "Green: previously allowed     Blue: current     Grey: not yet allowed",
    ha="center",
    fontsize=8,
    color="#555555",
)


# ------------------------------------------------------------
# City indicators
# ------------------------------------------------------------

city_ax = fig.add_axes([0.30, 0.745, 0.40, 0.065])
city_ax.set_xlim(-0.5, n - 0.5)
city_ax.set_ylim(0, 1)
city_ax.axis("off")

city_circles = []
city_labels = []

for city in range(n):

    circle = Circle(
        (city, 0.5),
        radius=0.22,
        facecolor=COLORS["future"],
        edgecolor="none",
    )

    city_ax.add_patch(circle)
    city_circles.append(circle)

    label = city_ax.text(
        city,
        0.5,
        str(city),
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#263238",
    )

    city_labels.append(label)


# ------------------------------------------------------------
# Phase title
# ------------------------------------------------------------

phase_title = fig.text(
    0.5,
    0.685,
    "",
    ha="center",
    fontsize=12,
    fontweight="bold",
)


# ------------------------------------------------------------
# Distance matrix
# ------------------------------------------------------------

ax = fig.add_axes([0.21, 0.235, 0.58, 0.42])

ax.set_aspect("equal")
ax.set_xlim(0, n)
ax.set_ylim(n, 0)

ax.set_xticks(np.arange(n) + 0.5)
ax.set_xticklabels(range(n))

ax.set_yticks(np.arange(n) + 0.5)
ax.set_yticklabels(range(n))

ax.set_xlabel("Destination city j", labelpad=10)
ax.set_ylabel("Source city i", labelpad=10)

ax.tick_params(length=0, pad=8)

for spine in ax.spines.values():
    spine.set_visible(False)


cells = {}
cell_labels = {}

for i in range(n):
    for j in range(n):

        rect = Rectangle(
            (j, i),
            1,
            1,
            facecolor=COLORS["normal"],
            edgecolor="#d1d5db",
            linewidth=1.2,
        )

        ax.add_patch(rect)
        cells[i, j] = rect

        label = ax.text(
            j + 0.5,
            i + 0.5,
            "",
            ha="center",
            va="center",
            fontsize=12,
            color="#263238",
        )

        cell_labels[i, j] = label


# ------------------------------------------------------------
# Explanation text
# ------------------------------------------------------------

detail_text = fig.text(
    0.5,
    0.125,
    "",
    ha="center",
    fontsize=10,
)

invariant_text = fig.text(
    0.5,
    0.078,
    "",
    ha="center",
    fontsize=9,
    color="#555555",
)


# ------------------------------------------------------------
# Legend
# ------------------------------------------------------------

legend = [
    Patch(facecolor=COLORS["pivot"], label="Pivot row / column"),
    Patch(facecolor=COLORS["active"], label="Current pair"),
    Patch(facecolor=COLORS["improved"], label="Improved distance"),
]

fig.legend(
    handles=legend,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.015),
    ncol=3,
    frameon=False,
    fontsize=9,
)


# ------------------------------------------------------------
# Animation update
# ------------------------------------------------------------


def update(frame):

    D = frame["D"]
    k = frame["k"]

    current = frame["current"]
    changed = frame["changed"]
    kind = frame["kind"]

    # --------------------------------------------------------
    # Update city indicators
    # --------------------------------------------------------

    for city in range(n):

        if k is None:
            color = COLORS["future"]

        elif kind == "complete":
            color = COLORS["past"] if city <= k else COLORS["future"]

        elif city < k:
            color = COLORS["past"]

        elif city == k:
            color = COLORS["current"]

        else:
            color = COLORS["future"]

        city_circles[city].set_facecolor(color)

    # --------------------------------------------------------
    # Update distance matrix
    # --------------------------------------------------------

    for i in range(n):
        for j in range(n):

            cell = (i, j)

            if cell == current:
                color = COLORS["active"]

            elif cell in changed:
                color = COLORS["improved"]

            elif k is not None and (i == k or j == k):
                color = COLORS["pivot"]

            else:
                color = COLORS["normal"]

            cells[cell].set_facecolor(color)
            cell_labels[cell].set_text(fmt(D[i, j]))

            cell_labels[cell].set_fontweight("bold" if cell == current else "normal")

    # --------------------------------------------------------
    # Update explanatory text
    # --------------------------------------------------------

    if kind == "intro":

        phase_title.set_text("INITIAL DISTANCES")

        detail_text.set_text(
            "Initially, D[i,j] contains the direct edge weight (or ∞ if none exists)."
        )

        invariant_text.set_text("No intermediate cities have been considered.")

    elif kind == "start":

        phase_title.set_text(f"ALLOW CITY {k}")

        detail_text.set_text(f"City {k} can now be used as an intermediate stop.")

        invariant_text.set_text(
            "Check every source/destination pair for a shorter path through this city."
        )

    elif kind == "check":

        i, j = current

        detail_text.set_text(
            f"({i}, {j}) via {k}: "
            f"min({fmt(frame['old'])}, "
            f"{fmt(frame['left'])} + {fmt(frame['right'])}) "
            f"= {fmt(frame['new'])}"
        )

        phase_title.set_text(f"CHECKING PATHS THROUGH CITY {k}")

        invariant_text.set_text(
            "Compare the existing path with the path i → k → j."
            + (" Distance improved." if frame["improved"] else " No improvement.")
        )

    elif kind == "complete":

        phase_title.set_text(f"AFTER CITY {k}")

        detail_text.set_text(
            f"Iteration {k} complete: all source/destination pairs have been checked."
        )

        if k == n - 1:
            invariant_text.set_text(
                "All cities are now allowed as intermediate stops: all-pairs shortest paths found."
            )
        else:
            invariant_text.set_text(
                f"Invariant: shortest paths using only cities 0 through {k} as intermediate stops."
            )

    return []


# ------------------------------------------------------------
# Generate animation
# ------------------------------------------------------------

animation = FuncAnimation(
    fig,
    update,
    frames=frames,
    interval=250,
    repeat=True,
    blit=False,
)

animation.save(
    "floyd_warshall_invariant.gif",
    writer=PillowWriter(fps=4),
)

plt.show()
