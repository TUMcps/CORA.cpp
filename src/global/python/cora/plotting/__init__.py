"""plotting - plots in the style of MATLAB CORA, drawn with matplotlib, and TikZ

`plot(obj, dims)` draws a set, a reachable set, a trajectory, points or a specification;
`plot_over_time` and `plot_rand_point` draw one dimension over time and random points of a set;
`zoom` adds a zoomed inset of a region.
`subplots` makes a `Figure` of several axes that `save_tikz` writes as pgfplots. `cora_color` and
`use_cora_colors` give CORA's colors. What is drawn and in which color is decided by the C++
library, the same for every language; matplotlib is imported when something is drawn.

    from cora.plotting import plot

    plot(R, dims=(0, 1))

See also: cora.sets, cora.dynamics
"""

# Authors:       Claude Sonnet 5.5
# Written:       07-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from .._cora import cora_color, use_cora_colors
from .._home import adopt
from .figure import Figure, save_tikz, subplots
from .plot import (
    plot,
    plot_density,
    plot_halfspaces,
    plot_over_time,
    plot_probability,
    plot_rand_point,
    plot_single_gen,
    plot_splits,
    plot_transitions,
    plot_zono,
    zoom,
)
from .road import (
    plot_crossing,
    plot_histogram,
    plot_histogram_bars,
    plot_lanes,
    plot_path,
    plot_road,
    plot_vehicle,
)


__all__ = [
    "Figure", "cora_color", "plot", "plot_crossing", "plot_density", "plot_halfspaces",
    "plot_histogram", "plot_histogram_bars", "plot_lanes", "plot_over_time", "plot_path",
    "plot_probability", "plot_rand_point", "plot_road", "plot_single_gen", "plot_splits",
    "plot_transitions", "plot_vehicle", "plot_zono", "save_tikz", "subplots", "use_cora_colors",
    "zoom",
]

adopt(__name__)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
