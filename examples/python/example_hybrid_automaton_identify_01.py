"""example_hybrid_automaton_identify_01 - a hybrid automaton identified from runs of room heating

CORA's room heating: two rooms, each heater switched off at 21 degrees and on at 20 (hysteresis),
four locations. Runs from random temperatures under random outside temperatures are simulated;
identify finds the locations by clustering local affine models, and their exit surfaces from the
observed switches. The identified automaton is simulated from the first states of the runs (a run
that leaves a location where no guard takes it stops, and is counted); the figure shows a run and
the run of the identified automaton. --long uses more and longer runs.

Syntax:
          PYTHONPATH=build python examples/python/example_hybrid_automaton_identify_01.py [--long] [--save FILE]

Outputs:
          the locations and their flows, the error of the identified runs, the figure

See also: example_nonlinear_sys_dt_identify_01, example_nonlinear_sys_dt_conform_01
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import time

from cora import Rng
from cora.dynamics import HybridAutomaton, LinearReset, LinearSys, Location, Trajectory, Transition
from cora.sets import Polytope
import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("--long", action="store_true", help="more and longer runs")
parser.add_argument("--save", metavar="FILE", help="write the figure instead of showing it")
args = parser.parse_args()
if args.save:
    import matplotlib

    matplotlib.use("Agg")
import matplotlib.pyplot as plt


# System Dynamics ---------------------------------------------------------------------------

def plane(e, d):
    """The hyperplane e' x = d."""
    return Polytope(np.zeros((0, 2)), np.zeros(0), np.array([e], float), np.array([d], float))


A, B, I = np.array([[-0.9, 0.5], [0.5, -0.8]]), np.array([[0.4], [0.3]]), LinearReset(np.eye(2))
# each location: the heaters on or off, the invariant, the switches
spec = [("on", [[1, 0], [0, 1]], [21, 21], [([1, 0], 21, 1), ([0, 1], 21, 2)], [6, 7]),
        ("off1", [[-1, 0], [0, 1]], [-20, 21], [([1, 0], 20, 0), ([0, 1], 21, 3)], [0, 7]),
        ("off2", [[1, 0], [0, -1]], [21, -20], [([1, 0], 21, 3), ([0, 1], 20, 0)], [6, 0]),
        ("off", [[-1, 0], [0, -1]], [-20, -20], [([1, 0], 20, 2), ([0, 1], 20, 1)], [0, 0])]
truth = HybridAutomaton("roomHeating", [
    Location(name, Polytope(np.array(inv, float), np.array(b, float)),
             [Transition(plane(e, d), I, to) for e, d, to in switches], LinearSys(A, B),
             np.array(c, float))
    for name, inv, b, switches, c in spec])


# Data --------------------------------------------------------------------------------------

M, horizon, dt = (20, 10.0, 0.01) if args.long else (8, 6.0, 0.01)
K = round(horizon / dt)
# runs from random temperatures in [15, 25], the outside at a random constant in [18, 22]
rng = Rng(12)  # the library's generator: the data of the C++ example
x0 = rng.uniform(2 * M, 15, 25).reshape(M, 2)
outside = rng.uniform(M, 18, 22)
xs, us = [], []
for m in range(M):
    u = np.full((K, 1), outside[m])
    start = (0 if x0[m, 0] < 21 else 1) + (0 if x0[m, 1] < 21 else 2)
    runs = truth.simulate(x0[m], horizon, start_location=start, input=u, time_step=dt)
    xs.append(np.asarray(runs.x)[0, 0])
    us.append(u)
x, u = np.stack(xs), np.stack(us)


# Identification ----------------------------------------------------------------------------

start = time.perf_counter()
HA = HybridAutomaton.identify(Trajectory(u=u, x=x[:, None], time_step=dt))
print(f"computation time of identify: {time.perf_counter() - start:.6g} s")
print(f"identified locations: {len(HA.locations)}")
for L in HA.locations:
    a, c = np.asarray(L.flow.A).ravel(), np.asarray(L.c)
    print(f"  {L.name}: A = [{a[0]:.6g} {a[1]:.6g}; {a[2]:.6g} {a[3]:.6g}], "
          f"c = [{c[0]:.6g} {c[1]:.6g}], {len(L.transitions)} transitions")


# Evaluation --------------------------------------------------------------------------------

# a run that leaves a location where no guard takes it stops (NaN after)
distances, replays = [], []
for m in range(M):
    loc = HA.best_initial_location(x[m], dt, u=u[m])
    runs = HA.simulate(x[m, 0], horizon, start_location=loc, input=u[m], time_step=dt)
    replay = np.asarray(runs.x)[0, 0]
    replays.append(replay)
    distances.append(np.linalg.norm(replay - x[m], axis=1))
stopped = sum(bool(np.isnan(d[-1])) for d in distances)
print(f"mean distance of the identified runs to the data: "
      f"{np.nanmean(np.concatenate(distances)):.6g} degrees; runs that stop: {stopped} of {M}")


# Visualization -----------------------------------------------------------------------------

t = dt * np.arange(K + 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for i, ax in enumerate(axes):
    ax.plot(t, x[0, :, i], color="0.3", label="Data")
    ax.plot(t, replays[0][:, i], "--", color="tab:blue", label="Identified automaton")
    ax.set_xlabel("time")
    ax.set_ylabel(f"temperature of room {i + 1}")
axes[0].legend()
fig.tight_layout()
if args.save:
    fig.savefig(args.save)
else:
    plt.show()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
