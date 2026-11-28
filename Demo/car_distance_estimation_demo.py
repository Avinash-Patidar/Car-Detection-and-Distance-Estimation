import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# ---------------------------------------------------------
# PROJECT CONSTANTS
# ---------------------------------------------------------
FOCAL_LENGTH = 721.5       # KITTI horizontal focal length (pixels)
REAL_CAR_WIDTH = 1.8       # Assumed average car width (meters)
CONF_THRESHOLD = 0.5       # YOLO confidence threshold

# Distance formula:
# D = (REAL_CAR_WIDTH * FOCAL_LENGTH) / pixel_width


# ---------------------------------------------------------
# FIGURE SETUP
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=100)

fig.patch.set_facecolor("#0f172a")
ax.set_facecolor("#1e293b")

ax.set_xlim(0, 100)
ax.set_ylim(0, 100)

ax.set_xticks([])
ax.set_yticks([])

for spine in ax.spines.values():
    spine.set_visible(False)


# ---------------------------------------------------------
# ROAD
# ---------------------------------------------------------
road = patches.Polygon(
    [[15, 0], [85, 0], [58, 62], [42, 62]],
    closed=True,
    facecolor="#334155",
    edgecolor="none",
)
ax.add_patch(road)

# Background
ax.add_patch(
    patches.Rectangle(
        (0, 62),
        100,
        38,
        facecolor="#0f172a",
        edgecolor="none",
    )
)

# Left side
ax.add_patch(
    patches.Polygon(
        [[0, 0], [15, 0], [42, 62], [0, 62]],
        closed=True,
        facecolor="#14532d",
        alpha=0.45,
    )
)

# Right side
ax.add_patch(
    patches.Polygon(
        [[85, 0], [100, 0], [100, 62], [58, 62]],
        closed=True,
        facecolor="#14532d",
        alpha=0.45,
    )
)


# ---------------------------------------------------------
# ROAD MARKINGS
# ---------------------------------------------------------
ax.plot(
    [50, 50],
    [0, 62],
    color="#facc15",
    linestyle="--",
    linewidth=2,
    alpha=0.85,
)

ax.plot(
    [32, 46],
    [0, 62],
    color="#e2e8f0",
    linestyle="-",
    linewidth=1.2,
    alpha=0.4,
)

ax.plot(
    [68, 54],
    [0, 62],
    color="#e2e8f0",
    linestyle="-",
    linewidth=1.2,
    alpha=0.4,
)


# ---------------------------------------------------------
# PROJECT TITLE
# ---------------------------------------------------------
ax.text(
    3,
    93,
    "YOLOv8n CAR DETECTION + MONOCULAR DISTANCE ESTIMATION",
    color="#f8fafc",
    fontsize=9.5,
    fontweight="bold",
    family="monospace",
)

ax.text(
    3,
    86,
    "Class = car (0) | Conf >= 0.50 | f = 721.5 px | Car Width = 1.8 m",
    color="#94a3b8",
    fontsize=7.8,
    family="monospace",
)

ax.text(
    3,
    80,
    "D = (Real Car Width × Focal Length) / Bounding Box Width",
    color="#94a3b8",
    fontsize=7.8,
    family="monospace",
)


# ---------------------------------------------------------
# CAR 1
# ---------------------------------------------------------
box_near = patches.Rectangle(
    (0, 0),
    1,
    1,
    linewidth=2,
    edgecolor="#22c55e",
    facecolor="none",
)

car_near = patches.Rectangle(
    (0, 0),
    1,
    1,
    linewidth=1,
    edgecolor="#cbd5e1",
    facecolor="#3b82f6",
    alpha=0.9,
)

ax.add_patch(car_near)
ax.add_patch(box_near)

label_near = ax.text(
    0,
    0,
    "",
    color="#052e16",
    fontsize=8,
    fontweight="bold",
    family="monospace",
    bbox=dict(
        boxstyle="square,pad=0.2",
        facecolor="#22c55e",
        edgecolor="none",
    ),
)


# ---------------------------------------------------------
# CAR 2
# ---------------------------------------------------------
box_far = patches.Rectangle(
    (0, 0),
    1,
    1,
    linewidth=2,
    edgecolor="#38bdf8",
    facecolor="none",
)

car_far = patches.Rectangle(
    (0, 0),
    1,
    1,
    linewidth=1,
    edgecolor="#cbd5e1",
    facecolor="#f97316",
    alpha=0.9,
)

ax.add_patch(car_far)
ax.add_patch(box_far)

label_far = ax.text(
    0,
    0,
    "",
    color="#082f49",
    fontsize=7.5,
    fontweight="bold",
    family="monospace",
    bbox=dict(
        boxstyle="square,pad=0.2",
        facecolor="#38bdf8",
        edgecolor="none",
    ),
)


# ---------------------------------------------------------
# ANIMATION
# ---------------------------------------------------------
def update(frame):

    t = frame / 30.0

    # =====================================================
    # NEAR CAR
    # =====================================================

    progress_near = t % 1.0

    y_near = 8 + 30 * progress_near

    scale_near = 1.0 - 0.60 * progress_near

    pixel_width_near = 150 * scale_near

    # Actual project distance formula
    distance_near = (
        REAL_CAR_WIDTH * FOCAL_LENGTH
    ) / pixel_width_near

    confidence_near = 0.96 - 0.06 * progress_near

    w_near = 18 * scale_near
    h_near = 12 * scale_near

    x_near = 24 + 14 * progress_near

    car_near.set_xy(
        (x_near, y_near)
    )

    car_near.set_width(w_near)
    car_near.set_height(h_near)

    pad = 1.2 * scale_near

    box_near.set_xy(
        (x_near - pad, y_near - pad)
    )

    box_near.set_width(
        w_near + 2 * pad
    )

    box_near.set_height(
        h_near + 2 * pad
    )

    label_near.set_position(
        (
            x_near - pad,
            y_near + h_near + pad + 1.2,
        )
    )

    label_near.set_text(
        f"car {confidence_near:.2f} | "
        f"{distance_near:.2f}m"
    )


    # =====================================================
    # FAR CAR
    # =====================================================

    progress_far = (t + 0.5) % 1.0

    y_far = 14 + 24 * progress_far

    scale_far = 0.90 - 0.55 * progress_far

    pixel_width_far = 85 * scale_far

    # Actual project distance formula
    distance_far = (
        REAL_CAR_WIDTH * FOCAL_LENGTH
    ) / pixel_width_far

    confidence_far = 0.94 - 0.05 * progress_far

    w_far = 16 * scale_far
    h_far = 10.5 * scale_far

    x_far = 56 - 6 * progress_far

    car_far.set_xy(
        (x_far, y_far)
    )

    car_far.set_width(w_far)
    car_far.set_height(h_far)

    pad2 = 1.1 * scale_far

    box_far.set_xy(
        (x_far - pad2, y_far - pad2)
    )

    box_far.set_width(
        w_far + 2 * pad2
    )

    box_far.set_height(
        h_far + 2 * pad2
    )

    label_far.set_position(
        (
            x_far - pad2,
            y_far + h_far + pad2 + 1.0,
        )
    )

    label_far.set_text(
        f"car {confidence_far:.2f} | "
        f"{distance_far:.2f}m"
    )

    return (
        car_near,
        box_near,
        label_near,
        car_far,
        box_far,
        label_far,
    )


# ---------------------------------------------------------
# CREATE GIF
# ---------------------------------------------------------
anim = FuncAnimation(
    fig,
    update,
    frames=30,
    interval=80,
    blit=True,
)

anim.save(
    "car_distance_estimation_demo.gif",
    writer=PillowWriter(fps=12),
)

plt.close(fig)

print("Saved car_distance_estimation_demo.gif")


