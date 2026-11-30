"""example_nonlinear_sys_dt_conform_01 - conformance synthesis of a pendulum, with outliers

A damped pendulum, sampled every 0.1, measures its angle and the product of angle and velocity.
Test cases are simulated from initial states and inputs perturbed within sets unknown to the
synthesis; two test cases are corrupted. conform scales the sets of an estimate so that the output
sets of the system linearized along every test case hold its measurements: with every test case,
with two outliers found by the search, and with the Frobenius cost. The figure shows the measured
angles of the test cases, the outliers marked. --long uses more test cases and realizations.

Syntax:   PYTHONPATH=build python examples/python/example_nonlinear_sys_dt_conform_01.py [--long] [--save FILE]
Outputs:  the cost, the outliers and the time of every synthesis, the figure
See also: example_linear_sys_dt_conform_01_pedestrian, example_hybrid_automaton_identify_01

Authors:       Claude Opus 5.5
Written:       30-November-2026
Last update:   ---
Reviewed:      ---
"""
import argparse
import time

from cora import NonlinearSysDT, Trajectory, Zonotope, sin
import numpy as np


# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

parser = argparse.ArgumentParser()
parser.add_argument("--long", action="store_true", help="more test cases and realizations")
parser.add_argument("--save", metavar="FILE", help="write the figure instead of showing it")
args = parser.parse_args()
if args.save:
    import matplotlib

    matplotlib.use("Agg")
import matplotlib.pyplot as plt

# System Dynamics ---------------------------------------------------------------------------

dt = 0.1
sys = NonlinearSysDT(lambda x, u: [x[0] + dt * x[1], x[1] + dt * (-sin(x[0]) - 0.2 * x[1] + u[0])],
                     2, inputs=1, time_step=dt, g=lambda x, u: [x[0], x[0] * x[1]], outputs=2)

# Test Suite ---------------------------------------------------------------------------------

M, S, K = (40, 20, 10) if args.long else (16, 3, 10)
rng = np.random.default_rng(0)
x0 = rng.uniform(-0.5, 0.5, (M, 2))
u = rng.uniform(-0.3, 0.3, (M, K, 1))
ys = []
for _ in range(S):
    # the realizations: initial states within 0.05, inputs within 0.02
    xs = x0 + rng.uniform(-0.05, 0.05, x0.shape)
    signal = [u[:, k] + rng.uniform(-0.02, 0.02, (M, 1)) for k in range(K)]
    run = sys.simulate(xs, (K - 1) * dt, input_signal=signal, with_output=True)
    ys.append(np.asarray(run["y"]).transpose(1, 0, 2))
y = np.stack(ys, 1)
outliers = [3, 11]
y[outliers] += [0.4, -0.3]                                     # two corrupted test cases
suite = Trajectory(u=u, x=x0[:, None, None], y=y, time_step=dt)

# Conformance Synthesis ----------------------------------------------------------------------

R0, U = Zonotope(np.zeros(2), np.eye(2)), Zonotope(np.zeros(1), np.eye(1))
for what, options in [("every test case", {}),
                      ("two outliers, search", {"num_outliers": 2, "outlier_method": "search"}),
                      ("two outliers, rmse", {"num_outliers": 2}),
                      ("Frobenius cost", {"cost": "frob", "num_outliers": 2})]:
    start = time.perf_counter()
    r = sys.conform(suite, R0, input_set=U, constraints="half", **options)
    print(f"{what}: cost {r.cost:.4g}, outliers {list(r.outliers) or 'none'} "
          f"({time.perf_counter() - start:.3f} s)")

# Visualization ------------------------------------------------------------------------------

t = dt * np.arange(K)
fig, ax = plt.subplots(figsize=(7, 4))
for m in range(M):
    bad = m in outliers
    ax.plot(t, y[m, :, :, 0].T, color="tab:red" if bad else "0.6", lw=1.5 if bad else 0.7)
ax.set_xlabel("time")
ax.set_ylabel("measured angle")
ax.set_title("test cases (outliers in red)")
fig.tight_layout()
if args.save:
    fig.savefig(args.save)
else:
    plt.show()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
