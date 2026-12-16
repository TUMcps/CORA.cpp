"""example_stl_model_check_01 - model checking an STL formula on a reachable set

A damped oscillator from a small box. The formula asks that the first state leaves the band x1 >=
-0.3 within the first three seconds and stays above -0.9 for the first four seconds. Each method
answers true only if every trajectory in the reachable set satisfies the formula: "rtl" through
reachset temporal logic, "signals" through three-valued signals and "incremental" through the online
analyzer, which stops as soon as the verdict is known.

Syntax:
          PYTHONPATH=build python examples/python/example_stl_model_check_01.py

Outputs:
          the formula, and the verdict of each method

See also: example_linear_reach_03_specification
"""

# Authors:       Claude Opus 5.5
# Written:       15-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from cora import Tensor
from cora.dynamics import LinearSys
from cora.sets import Zonotope
from cora.specification import Stl, StlExpr, StlInterval


# Parameters --------------------------------------------------------------------------------

t_final = 6.0
R0 = Zonotope(Tensor([1.0, 0.0]), 0.05 * Tensor.eye(2))


# Reachability Settings ---------------------------------------------------------------------

time_step = 0.1
taylor_terms = 8


# System Dynamics ---------------------------------------------------------------------------

sys = LinearSys(Tensor([[-0.1, 1.0], [-1.0, -0.1]]))


# Specification -----------------------------------------------------------------------------

# Leave x1 >= -0.3 within [0, 3], and stay above x1 = -0.9 on [0, 4].
x = StlExpr.variables("x", 2)
phi = (x[0] < -0.3).finally_(StlInterval(0, 3)) & (x[0] > -0.9).globally(StlInterval(0, 4))


# Reachability Analysis ---------------------------------------------------------------------

R = sys.reach(R0, time_step=time_step, t_final=t_final, taylor_terms=taylor_terms)


# Verification ------------------------------------------------------------------------------

print("phi =", phi)
for method in ("rtl", "signals", "incremental"):
    print(f"{method}:", phi.model_check_reach_set(R, method))

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
