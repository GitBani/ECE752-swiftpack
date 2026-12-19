import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Patch
from matplotlib.animation import FuncAnimation, PillowWriter
from math import hypot

# Configuration
N = 4  # Number of blocks per dimension
K = 1  # Current diagonal/pivot block
TARGET = (0, 2)  # Example tile for phase 3

COLORS = {
    "pending": "#e9edf2",
    "active": "#90c8e8",
    "done": "#a8d9bd",
    "target": "#f6c76b",
}

fig = plt.figure(figsize=(7, 7), facecolor="white")
ax = fig.add_axes([0.19, 0.22, 0.62, 0.62])

ax.set_aspect("equal")
ax.set_xlim(0, N)
ax.set_ylim(0, N)

ax.set_xticks([j + 0.5 for j in range(N)])
ax.set_xticklabels(range(N))
ax.set_yticks([N - i - 0.5 for i in range(N)])
ax.set_yticklabels(range(N))

ax.set_xlabel("Column block j", labelpad=10)
ax.set_ylabel("Row block i", labelpad=10)
ax.tick_params(length=0, pad=8)

for spine in ax.spines.values():
    spine.set_visible(False)


# Create the block grid
cells = {}
labels = {}

for i in range(N):
    for j in range(N):
        x, y = j, N - 1 - i

        rect = Rectangle(
            (x, y),
            1,
            1,
            facecolor=COLORS["pending"],
            edgecolor="white",
            linewidth=3,
        )
        ax.add_patch(rect)
        cells[i, j] = rect

        label = "K" if (i, j) == (K, K) else f"({i}, {j})"

        txt = ax.text(
            x + 0.5,
            y + 0.5,
            label,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold" if (i, j) == (K, K) else "normal",
            color="#263238",
            zorder=5,
        )
        labels[i, j] = txt


# Cell center in plot coordinates
def center(cell):
    i, j = cell
    return j + 0.5, N - i - 0.5


# Draw an arrow between adjacent tiles
arrows = []


def add_arrow(source, destination):
    sx, sy = center(source)
    tx, ty = center(destination)

    dx, dy = tx - sx, ty - sy
    length = hypot(dx, dy)

    start = (sx + 0.42 * dx / length, sy + 0.42 * dy / length)

    end = (tx - 0.42 * dx / length, ty - 0.42 * dy / length)

    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=1.5,
        color="#334155",
        zorder=4,
    )

    ax.add_patch(arrow)
    arrows.append(arrow)


# Determine each tile's state for a given animation stage
def tile_color(i, j, stage):

    # Phase 1: diagonal tile
    if (i, j) == (K, K):
        return (
            COLORS["active"]
            if stage == 1
            else (COLORS["done"] if stage >= 2 else COLORS["pending"])
        )

    # Phase 2: pivot row and column
    if i == K or j == K:
        if stage >= 4:
            return COLORS["done"]
        if stage == 3:
            return COLORS["active"]
        return COLORS["pending"]

    # Phase 3: all remaining tiles
    if stage >= 6:
        return COLORS["done"]

    if stage == 5:
        if (i, j) == TARGET:
            return COLORS["target"]
        return COLORS["active"]

    return COLORS["pending"]


PHASES = [
    ("BLOCKED FLOYD–WARSHALL", "One iteration, using pivot block K."),
    ("1. DIAGONAL BLOCK", "Update (k, k). Its only inter-tile dependency is itself."),
    ("1. DIAGONAL BLOCK", "Complete. Its B internal k-iterations have finished."),
    (
        "2. PIVOT ROW + COLUMN",
        "Each tile reads itself and (k, k). These updates are independent.",
    ),
    (
        "2. PIVOT ROW + COLUMN",
        "Complete. All inputs required by phase 3 are now ready.",
    ),
    ("3. REMAINING BLOCKS", "Each (i, j) reads itself, (i, k), and (k, j)."),
    (
        "ITERATION COMPLETE",
        "All tiles are updated. Advance to the next diagonal block.",
    ),
]

phase_title = fig.text(
    0.5,
    0.94,
    "",
    ha="center",
    va="center",
    fontsize=14,
    fontweight="bold",
)

phase_description = fig.text(
    0.5,
    0.12,
    "",
    ha="center",
    va="center",
    fontsize=10,
)


# Legend
legend = [
    Patch(facecolor=COLORS["pending"], label="Not updated"),
    Patch(facecolor=COLORS["active"], label="Updating"),
    Patch(facecolor=COLORS["done"], label="Completed"),
    Patch(facecolor=COLORS["target"], label="Example target"),
]

fig.legend(
    handles=legend,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.035),
    ncol=4,
    frameon=False,
    fontsize=9,
)


def update(stage):

    # Remove arrows from previous frame
    for arrow in arrows:
        arrow.remove()
    arrows.clear()

    # Update tile colors
    for i in range(N):
        for j in range(N):
            cells[i, j].set_facecolor(tile_color(i, j, stage))

            # Label the example target in phase 3
            if stage == 5 and (i, j) == TARGET:
                labels[i, j].set_text("T")
                labels[i, j].set_fontweight("bold")
            else:
                labels[i, j].set_text("K" if (i, j) == (K, K) else f"({i}, {j})")

    # Phase 2: show representative dependencies on the diagonal tile
    if stage == 3:
        add_arrow((K, K), (K, K + 1))  # Pivot row
        add_arrow((K, K), (K - 1, K))  # Pivot column

    # Phase 3: demonstrate the dependencies of one remaining tile
    if stage == 5:
        i, j = TARGET

        add_arrow((i, K), TARGET)  # Pivot column tile
        add_arrow((K, j), TARGET)  # Pivot row tile

        phase_description.set_text(
            f"Example: T = {TARGET} reads ({i}, {K}) and ({K}, {j})."
        )

    else:
        phase_description.set_text(PHASES[stage][1])

    phase_title.set_text(PHASES[stage][0])

    return (
        list(cells.values())
        + list(labels.values())
        + arrows
        + [phase_title, phase_description]
    )


animation = FuncAnimation(
    fig,
    update,
    frames=range(len(PHASES)),
    interval=1100,
    repeat=True,
    blit=False,
)

animation.save(
    "blocked_fw_phases.gif",
    writer=PillowWriter(fps=1),
)

plt.show()
