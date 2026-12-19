import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.animation import FuncAnimation, PillowWriter

# ============================================================
# Configuration
# ============================================================

BG = "#ffffff"
GRAY = "#e9edf2"
BLUE = "#90c8e8"
GREEN = "#a8d9bd"
ORANGE = "#f6c76b"
RED = "#e7a5a5"
DARK = "#263238"
MUTED = "#64748b"

# Graph: 0 -> 3 -> 2 -> 1
# Edge weights: 2, 6, 13

POSITIONS = {
    0: (0.5, 1.0),
    3: (2.1, 1.0),
    2: (3.7, 1.0),
    1: (5.3, 1.0),
}

EDGES = [
    (0, 3, 2),
    (3, 2, 6),
    (2, 1, 13),
]


# ============================================================
# Animation stages
# ============================================================

STAGES = [
    {
        "title": "A PATH EXISTS",
        "description": ("We want the shortest path from city 0 to city 1."),
        "edges": [],
        "nodes": [],
        "left": [
            ("∞", "Not yet discovered.", GRAY),
            ("∞", "Not yet discovered.", GRAY),
        ],
        "right": [
            ("∞", "Not yet discovered.", GRAY),
            ("∞", "Not yet discovered.", GRAY),
        ],
        "left_status": "Process each pivot completely.",
        "right_status": "We will interchange the i and k loops.",
    },
    {
        "title": "CORRECT: FINISH PIVOT 2 FIRST",
        "description": ("The update discovers the path 3 → 2 → 1."),
        "edges": [(3, 2), (2, 1)],
        "nodes": [3, 2, 1],
        "left": [
            ("∞ → 19", "k = 2: 6 + 13 = 19", GREEN),
            ("∞", "Still waiting for pivot 3.", GRAY),
        ],
        "right": [
            ("∞", "No updates yet.", GRAY),
            ("∞", "No updates yet.", GRAY),
        ],
        "left_status": "D[3,1] is now ready for later pivots.",
        "right_status": "Compare with the reordered execution →",
    },
    {
        "title": "CORRECT: NOW PROCESS PIVOT 3",
        "description": ("D[3,1] is already finalized, so 0 can reach 1 through 3."),
        "edges": [(0, 3), (3, 2), (2, 1)],
        "nodes": [0, 3, 2, 1],
        "left": [
            ("19", "Already discovered using pivot 2.", GREEN),
            ("∞ → 21", "k = 3: 2 + 19 = 21", GREEN),
        ],
        "right": [
            ("∞", "No updates yet.", GRAY),
            ("∞", "No updates yet.", GRAY),
        ],
        "left_status": "Correct answer: D[0,1] = 21.",
        "right_status": "Now consider what happens when i is outermost.",
    },
    {
        "title": "WRONG: ROW 0 REACHES PIVOT 3 TOO EARLY",
        "description": ("At i = 0, k = 3, D[3,1] has not been finalized."),
        "edges": [(0, 3)],
        "nodes": [0, 3],
        "left": [
            ("19", "Previously finalized.", GREEN),
            ("21", "Correct result.", GREEN),
        ],
        "right": [
            ("∞", "D[3,1] is still ∞.", GRAY),
            ("∞", "2 + ∞ = ∞. No improvement.", ORANGE),
        ],
        "left_status": "Correct loop: D[0,1] = 21.",
        "right_status": "The candidate path cannot be discovered yet.",
    },
    {
        "title": "TOO LATE: ROW 3 FINALLY GETS PROCESSED",
        "description": ("Row 3 discovers the missing path, but row 0 has finished."),
        "edges": [(3, 2), (2, 1)],
        "nodes": [3, 2, 1],
        "left": [
            ("19", "Already finalized.", GREEN),
            ("21", "Correct result.", GREEN),
        ],
        "right": [
            ("∞ → 19", "i = 3, k = 2: 6 + 13 = 19", GREEN),
            ("∞", "Row 0 is never revisited.", RED),
        ],
        "left_status": "D[0,1] = 21.",
        "right_status": "D[0,1] remains ∞. The answer is wrong.",
    },
    {
        "title": "THE INVARIANT HAS BEEN BROKEN",
        "description": ("The path exists, but the reordered loop never propagates it."),
        "edges": [(0, 3), (3, 2), (2, 1)],
        "nodes": [0, 3, 2, 1],
        "left": [
            ("19", "D[3,1]", GREEN),
            ("21", "D[0,1]", GREEN),
        ],
        "right": [
            ("19", "D[3,1]", GREEN),
            ("∞", "D[0,1]", RED),
        ],
        "left_status": "Correct: all pivots completed in order.",
        "right_status": "Incorrect: later pivots ran before earlier ones finished.",
    },
]


# ============================================================
# Figure setup
# ============================================================

fig = plt.figure(figsize=(10, 7), facecolor=BG)

fig.text(
    0.5,
    0.965,
    "WHY k MUST BE OUTERMOST",
    ha="center",
    fontsize=16,
    fontweight="bold",
    color=DARK,
)

fig.text(
    0.5,
    0.925,
    "Every pivot iteration must finish before the next one begins.",
    ha="center",
    fontsize=10,
    color=MUTED,
)


# ============================================================
# Graph visualization
# ============================================================

graph_ax = fig.add_axes([0.19, 0.69, 0.62, 0.17])

graph_ax.set_xlim(0, 5.8)
graph_ax.set_ylim(0, 2)
graph_ax.axis("off")

edge_patches = {}
edge_labels = {}
nodes = {}
node_labels = {}

for source, dest, weight in EDGES:

    p1 = POSITIONS[source]
    p2 = POSITIONS[dest]

    arrow = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>",
        mutation_scale=18,
        linewidth=2,
        color=GRAY,
        shrinkA=23,
        shrinkB=23,
        zorder=2,
    )

    graph_ax.add_patch(arrow)
    edge_patches[source, dest] = arrow

    label = graph_ax.text(
        (p1[0] + p2[0]) / 2,
        1.28,
        str(weight),
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
    )

    edge_labels[source, dest] = label


for city, pos in POSITIONS.items():

    circle = Circle(
        pos,
        radius=0.28,
        facecolor=GRAY,
        edgecolor="none",
        zorder=3,
    )

    graph_ax.add_patch(circle)
    nodes[city] = circle

    label = graph_ax.text(
        pos[0],
        pos[1],
        str(city),
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color=DARK,
        zorder=4,
    )

    node_labels[city] = label


# ============================================================
# Phase description
# ============================================================

phase_title = fig.text(
    0.5,
    0.645,
    "",
    ha="center",
    fontsize=12,
    fontweight="bold",
    color=DARK,
)

phase_description = fig.text(
    0.5,
    0.605,
    "",
    ha="center",
    fontsize=9,
    color=MUTED,
)


# ============================================================
# Execution panels
# ============================================================


def create_panel(ax, title, loop_order):

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Outer border
    border = FancyBboxPatch(
        (0, 0),
        1,
        1,
        boxstyle="round,pad=0.012",
        linewidth=1.2,
        edgecolor="#d1d5db",
        facecolor="white",
    )
    ax.add_patch(border)

    ax.text(
        0.5,
        0.91,
        title,
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=DARK,
    )

    ax.text(
        0.5,
        0.82,
        loop_order,
        ha="center",
        fontsize=10,
        family="monospace",
        color=MUTED,
    )

    row_patches = []
    row_values = []
    row_descriptions = []

    row_positions = [0.53, 0.26]

    for y, label in zip(row_positions, ["D[3,1]", "D[0,1]"]):

        patch = FancyBboxPatch(
            (0.05, y),
            0.90,
            0.21,
            boxstyle="round,pad=0.008",
            linewidth=0,
            facecolor=GRAY,
        )

        ax.add_patch(patch)
        row_patches.append(patch)

        ax.text(
            0.10,
            y + 0.145,
            label,
            fontsize=10,
            fontweight="bold",
            color=DARK,
        )

        value = ax.text(
            0.90,
            y + 0.145,
            "∞",
            ha="right",
            fontsize=13,
            fontweight="bold",
            color=DARK,
        )

        row_values.append(value)

        description = ax.text(
            0.10,
            y + 0.055,
            "",
            fontsize=8.5,
            color=MUTED,
        )

        row_descriptions.append(description)

    status = ax.text(
        0.5,
        0.09,
        "",
        ha="center",
        fontsize=8.5,
        color=MUTED,
        wrap=True,
    )

    return {
        "patches": row_patches,
        "values": row_values,
        "descriptions": row_descriptions,
        "status": status,
    }


left_ax = fig.add_axes([0.045, 0.11, 0.445, 0.455])

right_ax = fig.add_axes([0.510, 0.11, 0.445, 0.455])

left_panel = create_panel(
    left_ax,
    "CORRECT",
    "for k → i → j",
)

right_panel = create_panel(
    right_ax,
    "REORDERED",
    "for i → k → j",
)


# ============================================================
# Update execution panels
# ============================================================


def update_panel(panel, rows, status):

    for i, (value, description, color) in enumerate(rows):

        panel["patches"][i].set_facecolor(color)
        panel["values"][i].set_text(value)
        panel["descriptions"][i].set_text(description)

    panel["status"].set_text(status)


# ============================================================
# Animation update
# ============================================================


def update(stage_index):

    stage = STAGES[stage_index]

    phase_title.set_text(stage["title"])
    phase_description.set_text(stage["description"])

    # Update graph edges
    active_edges = set(stage["edges"])
    active_nodes = set(stage["nodes"])

    for edge, patch in edge_patches.items():

        if edge in active_edges:
            patch.set_color("#3984c6")
            patch.set_linewidth(3)
        else:
            patch.set_color(GRAY)
            patch.set_linewidth(2)

    # Update graph nodes
    for city, circle in nodes.items():

        if city in active_nodes:
            circle.set_facecolor(BLUE)
        else:
            circle.set_facecolor(GRAY)

    # Update both execution panels
    update_panel(
        left_panel,
        stage["left"],
        stage["left_status"],
    )

    update_panel(
        right_panel,
        stage["right"],
        stage["right_status"],
    )

    return []


# ============================================================
# Generate GIF
# ============================================================

# Duplicate frames to give each stage time to be understood.
frame_sequence = [
    0,
    0,
    1,
    1,
    1,
    2,
    2,
    2,
    3,
    3,
    3,
    4,
    4,
    4,
    5,
    5,
    5,
]

animation = FuncAnimation(
    fig,
    update,
    frames=frame_sequence,
    interval=1000,
    repeat=True,
    blit=False,
)

animation.save(
    "fw_k_loop_dependency.gif",
    writer=PillowWriter(fps=1),
)

plt.show()
