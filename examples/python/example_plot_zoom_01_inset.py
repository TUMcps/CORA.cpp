"""example_plot_zoom_01_inset - a reachable set over time with a zoomed inset of its end

The first state of a damped oscillator over time. Its reachable set shrinks towards zero, so a zoom
into the last seconds shows what the full view cannot: a thin rectangle in the axes marks the
region, two lines join it to the inset in the lower right corner, and the inset draws the same
layers within the limits of the region. TikZ and SVG draw the inset as well.

Syntax:
          PYTHONPATH=build python examples/python/example_plot_zoom_01_inset.py [--save PREFIX]

Outputs:
          PREFIX.png and PREFIX.tikz with --save, else the figure is shown

See also: example_plot_zoom_01_inset of the C++ examples, example_plot_reach_01_over_time
"""

# Authors:       Claude Sonnet 5.5
# Written:       10-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse

from cora import Rng, Tensor
from cora.dynamics import LinearSys, ReachProblem, alg
from cora.plotting import plot_over_time, subplots, use_cora_colors
from cora.sets import Zonotope


parser = argparse.ArgumentParser()
parser.add_argument("--save", metavar="PREFIX", help="write the figure instead of showing it")
args = parser.parse_args()
if args.save:
    import matplotlib

    matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Parameters --------------------------------------------------------------------------------

t_final, time_step = 10, 0.1
X0 = Zonotope(Tensor([1, 0]), 0.1 * Tensor.eye(2))
sys = LinearSys(Tensor([[-0.5, 1], [-1, -0.5]]))


# Reachability Analysis ---------------------------------------------------------------------

R = sys.reach(X0, time_step=time_step, t_final=t_final, taylor_terms=6)
problem = ReachProblem(initial_set=X0, t_final=t_final)
x = sys.simulate_random(problem, alg.Exact(time_step=time_step), num_samples=10, rng=Rng(0))


# Visualization -----------------------------------------------------------------------------

# The first state over time, as in example_plot_reach_01_over_time.
use_cora_colors("CORA:contDynamics")
f = subplots()
plot_over_time(R, 0, ax=f[0, 0], label="reachable set")
plot_over_time(x, 0, ax=f[0, 0], label="simulations")
f[0, 0].set_xlabel("$t$")
f[0, 0].set_ylabel("$x_1$")
f[0, 0].set_ylim(-1, 1.2)
f.legend(each=True)

# The zoom: the last seconds, where the set is thin; the inset draws the same layers.
f.zoom(x=(7, 10), y=(-0.04, 0.04), at="lower right")
if args.save:
    f.savefig(f"{args.save}.png", dpi=130, bbox_inches="tight")
    f.save_tikz(f"{args.save}.tikz")
else:
    plt.show()

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
