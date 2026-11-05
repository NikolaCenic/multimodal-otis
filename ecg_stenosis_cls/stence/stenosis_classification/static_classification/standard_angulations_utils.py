
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from enum import Enum

    
class StandardCoronaryView(Enum):
    ZERO_CRANIAL30      = (" ZERO – Cranial 30",  0,  30)
    RAO30_CRANIAL30      = (" RAO 30 – Cranial 30",  -30,  30)
    LAO30_CRANIAL30      = (" LAO 30 – Cranial 30",  30,  30)
    LAO90_ZERO      = (" LAO 90 – ZERO",  90,  0)
    
    LAO30_CAUDAL30       = ("LAO 30 – Caudal 30",    30, -30)
    RAO10_ZERO      = (" RAO 10 – ZERO",  -10,  0)
    
    ZERO_CAUDAL30      = (" ZERO – Caudal 30",  0,  -30)
    RAO20_CAUDAL30       = ("RAO 20 – Caudal 30",    -20, -30)
    

    @property
    def label(self):  return self.value[0]

    @property
    def x(self):      return self.value[1]

    @property
    def y(self):      return self.value[2]

def create_standard_angulations_circles():
    # Convention: LAO = positive X (right), RAO = negative X (left)
    #             Cranial = positive Y, Caudal = negative Y

    # ── Build circle objects ────────────────────────────────────────────────
    coords = np.array([(standard_view.x, standard_view.y) for standard_view in StandardCoronaryView])

    circles = []
    

    for i, standard_view in enumerate(StandardCoronaryView):
        
        label = standard_view.label
        px = standard_view.x
        py = standard_view.y
        dists = [np.hypot(px - coords[j, 0], py - coords[j, 1])
                for j in range(len(coords)) if j != i]
        radius = min(dists) * 0.5
        circle_obj = mpatches.Circle(
            (px, py), radius=radius,
            linewidth=1.8, edgecolor="#a855f7", facecolor="black",
            alpha=0.85, zorder=1
        )
        circles.append({
            "patch":  circle_obj,
            "cx":     px,
            "cy":     py,
            "label":  label,
            "radius": radius,
        })
    return circles


def point_in_circle(circle, x, y):
    dist = np.hypot(x - circle["cx"], y - circle["cy"])
    return dist <= circle["radius"]

def assign_standard_angulations(circles, x, y):
    for circle in circles:
        if point_in_circle(circle, x, y):
            return circle['label']
    return None
def plot_standard_angulations():
    XLIM = (-90, 90)
    YLIM = (-60, 60)
    circles = create_standard_angulations_circles()
        
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    for c in circles:
        ax.add_patch(c["patch"])
        ax.text(c["cx"], c["cy"], c["label"],
                ha="center", va="center",
                fontsize=7, color="#a855f7", alpha=0.3,
                fontweight="bold", zorder=2)

    # Grid & axes
    ax.grid(color="#334155", linestyle="--", linewidth=0.7, zorder=0)
    ax.axhline(0, color="#64748b", linewidth=1.5, zorder=3)
    ax.axvline(0, color="#64748b", linewidth=1.5, zorder=3)


    for standard_view in StandardCoronaryView:
        
        label = standard_view.label
        x = standard_view.x
        y = standard_view.y
        
        ax.scatter(x, y, color="#3b82f6", s=120, zorder=5, edgecolors="white", linewidths=0.8)
        ax.annotate(label, xy=(x, y), xytext=(x + 3, y + 3),
                    fontsize=8.5, color="#93c5fd",
                    arrowprops=dict(arrowstyle="-", color="#3b82f6", lw=0.8),
                    bbox=dict(boxstyle="round,pad=0.3", fc="#1e3a5f", ec="#3b82f6", lw=0.7))


    # Axis labels & title
    ax.set_xlabel("← RAO                                              LAO →",
                color="#94a3b8", fontsize=11)
    ax.set_ylabel("← Caudal                                        Cranial →",
                color="#94a3b8", fontsize=11)
    ax.set_title("Coronary Angiography Angulations", color="#f1f5f9", fontsize=14, pad=14)

    # Tick styling
    ax.tick_params(colors="#64748b")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xticks(range(-90, 91, 30))
    ax.set_yticks(range(-60, 61, 30))

    xtick_labels = []
    for v in range(-90, 91, 30):
        if v < 0:   xtick_labels.append(f"RAO {abs(v)}")
        elif v > 0: xtick_labels.append(f"LAO {v}")
        else:       xtick_labels.append("0")
    ax.set_xticklabels(xtick_labels, color="#64748b", fontsize=8)

    ytick_labels = []
    for v in range(-60, 61, 30):
        if v < 0:   ytick_labels.append(f"Caudal {abs(v)}")
        elif v > 0: ytick_labels.append(f"Cranial {v}")
        else:       ytick_labels.append("0")
    ax.set_yticklabels(ytick_labels, color="#64748b", fontsize=8)


    plt.tight_layout()
    plt.savefig("coronary_angulations.png", dpi=150, bbox_inches="tight")
    plt.show()