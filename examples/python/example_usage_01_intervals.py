"""example_usage_01_intervals - two intervals, their intersection, a figure and its TikZ export

The usage snippet of the CORA++ paper, in Python: set up two intervals, intersect them with & (an
Interval again), draw the three in one figure with a legend and axis labels, save it as an image
and export it as TikZ. The C++ version of the snippet is the same example in C++.

Syntax:
          PYTHONPATH=build python examples/python/example_usage_01_intervals.py [--save]

Outputs:
          intervals.png and intervals.tikz, written with --save; the figure is shown without it

See also: example_usage_01_intervals of the C++ examples, example_plot_sets_01,
          example_plot_tikz_01_group
"""

# Authors:       Claude Sonnet 5.5
# Written:       10-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse

import matplotlib.pyplot as plt
from cora.plotting import plot, save_tikz
from cora.sets import Interval


parser = argparse.ArgumentParser()
parser.add_argument("--save", action="store_true", help="write intervals.png and intervals.tikz instead of showing")
args = parser.parse_args()
if args.save:
    plt.switch_backend("Agg")


# Sets ---------------------------------------------------------------------------------------------

# init sets
I1 = Interval([1, 2], [3, 4])
I2 = Interval([2, 3], [4, 5])

# compute intersection
I3: Interval = I1 & I2


# Figure -------------------------------------------------------------------------------------------

# visualize
plt.figure()
plot(I1, label="$I_1$")
plot(I2, label="$I_2$")
plot(I3, label="$I_3$")
plt.legend()
plt.xlabel("$x_{(1)}$")
plt.ylabel("$x_{(2)}$")
if args.save:
    plt.savefig("intervals.png")


# TikZ Export --------------------------------------------------------------------------------------

# export to TikZ
if args.save:
    save_tikz("intervals.tikz")
else:
    plt.show()


# Check --------------------------------------------------------------------------------------------

# check the snippet: the intersection of the boxes [1,3]x[2,4] and [2,4]x[3,5] is [2,3]x[3,4]
assert isinstance(I3, Interval)
assert I3.inf.tolist() == [2, 3] and I3.sup.tolist() == [3, 4]

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
