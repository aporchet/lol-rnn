"""Style commun des figures du notebook."""

import matplotlib.pyplot as plt

BLUE = "#257de0"     # équipe bleue / victoire bleue
RED = "#ec4647"      # équipe rouge / victoire rouge
GREY = "#8a8a8a"     # références (50 %, zéro, règle du gold...)
# Couleurs des modèles comparés (ordre fixe, une couleur = un modèle dans tout le notebook)
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#008a17"]
TEXT = "#191919"
TEXT_2 = "#666666"


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "figure.facecolor": "white",
        "axes.facecolor": "white", "axes.edgecolor": "#d0d0d0", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": TEXT_2, "axes.labelsize": 9.5,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.frameon": False, "legend.fontsize": 8.5,
        "lines.linewidth": 2, "font.size": 9.5,
    })
