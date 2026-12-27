"""example_spaceex_reach_01_bouncing_ball - reachability of a SpaceEx model

spaceex2cora reads the xml file of a bouncing ball as a hybrid automaton and takes the initial
set, the forbidden states and the time horizon from the cfg file; reach computes the reachable
set over two bounces and checks the forbidden states on the way.

Syntax:
          PYTHONPATH=build python examples/python/example_spaceex_reach_01_bouncing_ball.py [--save FILE]

Outputs:
          the names of the model, the verdict, and the figure (FILE with --save)

See also: example_nonlinear_reach_01_van_der_pol
"""

# Authors:       Claude Opus 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
from pathlib import Path

from cora.dynamics import spaceex2cora
from cora.plotting import plot, use_cora_colors
from cora.sets import Zonotope


parser = argparse.ArgumentParser()
parser.add_argument("--save", metavar="FILE", help="write the figure instead of showing it")
args = parser.parse_args()
if args.save:
    import matplotlib

    matplotlib.use("Agg")
import matplotlib.pyplot as plt


# System Dynamics ---------------------------------------------------------------------------

# the parallel components of the model; this one has a single one, a HybridAutomaton
data = Path(__file__).parents[1] / "data" / "spaceex"
model = spaceex2cora(str(data / "bouncing_ball.xml"), cfg_file=str(data / "bouncing_ball.cfg"))
ball = model.system

print(f"model {model.name} with the states {model.states}")


# Parameters --------------------------------------------------------------------------------

# the initial set and the time horizon of the cfg file
R0 = Zonotope(model.initial_set)


# Reachability Analysis ---------------------------------------------------------------------

R = ball.reach(
    R0,
    t_final=model.t_final,
    time_step=model.sampling_time,
    start_location=model.start_locations[0],
    specs=model.specs,
)

verdict = "not reached" if R.verified else "possibly reached"
print(f"{len(R.branches)} visits of a location, the forbidden states are {verdict}")


# Visualization -----------------------------------------------------------------------------

use_cora_colors("CORA:contDynamics")
plt.figure()
for i, branch in enumerate(R.branches):
    for j, S in enumerate(branch.time_interval):
        plot(S, (0, 1), label="Reachable set" if i + j == 0 else None)
plot(R0, (0, 1), label="Initial set")

# label plot
plt.xlabel("$x$")
plt.ylabel("$v$")
if args.save:
    plt.savefig(args.save, dpi=130, bbox_inches="tight")
else:
    plt.show()

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
