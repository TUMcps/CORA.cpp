"""example_linear_sys_dt_conform_02_gray_box - model parameters by gradient descent through conform

Gray-box reachset-conformant identification: the structure of the pedestrian model is known, its
parameters p are not. For a model p, conform gives the least cost (the interval norm of the output
sets) of uncertain sets that hold every measurement; a wrong model needs larger sets. The cost is
differentiable in p (the gradient of the optimal value of the linear program, from its multipliers),
so p is fit by Adam through conform, where CORA runs fmincon or a genetic algorithm around the
program (priv_conform_gray).

Syntax:
          PYTHONPATH=build python examples/python/example_linear_sys_dt_conform_02_gray_box.py

Outputs:
          the cost while fitting, the fitted and the true parameters

See also: example_linear_sys_dt_conform_01_pedestrian, example_linear_learn_01_dynamics
"""

# Authors:       Claude Opus 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from cora import backend
from cora.dynamics import LinearSysDT, Trajectory
from cora.sets import Zonotope
import numpy as np
import torch


dt = 0.01
p_true = torch.tensor([1.0, 0.01, 5e-5, 0.01], dtype=torch.float64)


def pedestrian(p):
    """The pedestrian model of CORA's loadDynamics with the parameters p (a torch tensor)."""
    z = torch.zeros((), dtype=p.dtype)
    A = torch.stack([torch.stack([p[0], z, p[1], z]), torch.stack([z, p[0], z, p[1]]),
                     torch.stack([z, z, p[0], z]), torch.stack([z, z, z, p[0]])])
    B = torch.stack([torch.stack([p[2], z, z, z]), torch.stack([z, p[2], z, z]),
                     torch.stack([p[3], z, z, z]), torch.stack([z, p[3], z, z])])
    return LinearSysDT(A, dt, B=B, C=torch.eye(2, 4, dtype=p.dtype),
                       D=torch.eye(4, dtype=p.dtype)[2:])


# Data ---------------------------------------------------------------------------------------

rng = np.random.default_rng(2)
M, S, K = 6, 4, 8
u = rng.uniform(-1, 1, (M, K, 4))
x0 = rng.uniform(-1, 1, (M, 4))
radius = np.array([0.1, 0.1, 0.01, 0.01])            # input and noise sets, unknown


# Learning -----------------------------------------------------------------------------------

with backend("torch"):
    sys_true = pedestrian(p_true)
    ys = [sys_true.simulate(torch.tensor(x0), (K - 1) * dt,
                            u=torch.tensor(u + radius * rng.uniform(-1, 1, (M, K, 4)))).y[:, 0]
          for _ in range(S)]
    suite = Trajectory(u=torch.tensor(u), x=torch.tensor(x0[:, None, None]),
                       y=torch.stack(ys, 1), time_step=dt)
    shape = Zonotope(torch.zeros(4, dtype=torch.float64),
                     torch.vstack([torch.eye(4, dtype=torch.float64),
                                   torch.ones(1, 4, dtype=torch.float64)]))

    # the parameters in units of the truth, started 20 % off
    scale = p_true.clone()
    q = torch.tensor([0.98, 1.2, 0.8, 1.2], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([q], lr=0.02)
    for step in range(60):
        optimizer.zero_grad()
        cost = pedestrian(q * scale).conform(suite, shape, input_set=shape).cost
        cost.backward()
        optimizer.step()
        if step % 10 == 0:
            print(f"step {step:3d}: cost {cost.item():.5f}")

print("fitted p:", (q * scale).detach().numpy())
print("true p:  ", p_true.numpy())

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
