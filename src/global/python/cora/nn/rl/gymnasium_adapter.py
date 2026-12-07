"""gymnasium_adapter - a Gymnasium environment as an environment of the agents of CORA.cpp

`GymEnvironment(env)` wraps a `gymnasium.Env` (an instance, a registered id such as "Pendulum-v1",
or a factory) as a `cora.nn.rl.Environment`, so that `cora.nn.rl.DdpgAgent` and
`cora.nn.rl.Td3Agent` train on it with their own `train`: the actions of the actor, in [-1, 1], are
scaled to the action space's bounds, and the observations and rewards are torch tensors. Several
copies (`num_envs`) run in lockstep, as the environments of CORA.cpp's `CtrlEnvironment` do.
Gymnasium is optional: it is imported when the adapter is built, and `cora` imports without it.

What is set-based and what is not: a Gymnasium environment is a black box (`step(action)` gives one
next observation), so its dynamics have no set-valued version, and an agent on it is trained point-
based or adversarially in its rollouts. Set-based training still applies to the agent's networks, as
in the paper: the actor maps the noise ball around an observed state to a set of actions (SetActor),
and the critic maps the state's ball and the action set to a set of values (SetCritic); both are
propagated through the networks only, never through the environment. `noise` is in the units of the
observations the agent sees (`normalize_observation=True` maps a bounded observation space to [-1,
1] first). The set-based benchmark of `CtrlEnvironment` (`Agent.benchmark`, `compare_agents`) needs
set-valued dynamics and so a `CtrlEnvironment`.

Syntax:
          env = cora.nn.rl.GymEnvironment("Pendulum-v1", num_envs=1, seed=0)
          agent = cora.nn.rl.DdpgAgent(actor, critic, actor_method="set", noise=0.05)
          history = agent.train(env, episodes=50)

Inputs:
          env - a gymnasium.Env, its id, or a function that returns one, or a list of them
          num_envs - the number of copies of an id or a function

Outputs:
          env - a cora.nn.rl.Environment: reset() -> (N, n), step(a) -> (obs, reward, done, ...)

See also: example_neural_network_rl_03_gymnasium, docs/nn_rl.md

References: none (an adapter; the interface is Gymnasium's)
"""

# Authors:       Claude Sonnet 5.5
# Written:       30-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import numpy as np
import torch

from ..._cora import Environment


class GymEnvironment(Environment):
    """A Gymnasium environment (continuous actions) as an environment of CORA.cpp's agents."""

    def __init__(
        self,
        env,
        num_envs=1,
        seed=None,
        dtype=torch.float64,
        device="cpu",
        normalize_observation=False,
        rescale_actions=True,
    ):
        super().__init__()
        gym = _import_gymnasium()
        self._envs = _make_envs(gym, env, num_envs)
        self._dtype, self._device = dtype, torch.device(device)
        self._seed = seed
        self._started = False
        first = self._envs[0]
        obs, act = first.observation_space, first.action_space
        if not isinstance(act, gym.spaces.Box):
            raise TypeError(
                f"GymEnvironment: the action space must be a Box, not {type(act).__name__}"
            )
        if not isinstance(obs, gym.spaces.Box) or len(obs.shape) != 1:
            raise TypeError("GymEnvironment: the observation space must be a Box of vectors")
        self._n, self._m = obs.shape[0], act.shape[0]
        # the actor's [-1, 1] to the bounds of the action space (where they are finite)
        low, high = act.low.astype(np.float64), act.high.astype(np.float64)
        finite = np.isfinite(low) & np.isfinite(high)
        self._action_center = (
            np.where(finite, 0.5 * (low + high), 0.0) if rescale_actions else np.zeros(self._m)
        )
        self._action_scale = (
            np.where(finite, 0.5 * (high - low), 1.0) if rescale_actions else np.ones(self._m)
        )
        self._action_low, self._action_high = low, high
        # the observations to [-1, 1] where the space is bounded
        lo, hi = obs.low.astype(np.float64), obs.high.astype(np.float64)
        bounded = np.isfinite(lo) & np.isfinite(hi) & normalize_observation
        self._obs_center = np.where(bounded, 0.5 * (lo + hi), 0.0)
        self._obs_scale = np.where(bounded, 0.5 * (hi - lo), 1.0)
        self._done = np.zeros(len(self._envs), dtype=bool)
        self._last = np.zeros((len(self._envs), self._n))

    def num_envs(self):
        return len(self._envs)

    def observation_dim(self):
        return self._n

    def action_dim(self):
        return self._m

    def reset(self):
        rows = []
        for i, env in enumerate(self._envs):
            # Gymnasium seeds an environment on its first reset only
            seed = None if self._started or self._seed is None else self._seed + i
            obs, _ = env.reset(seed=seed)
            rows.append(self._observation(obs))
        self._started = True
        self._done[:] = False
        self._last = np.stack(rows)
        return self._tensor(self._last)

    def step(self, action):
        a = action.detach().cpu().double().numpy().reshape(len(self._envs), self._m)
        a = np.clip(
            self._action_center + self._action_scale * a, self._action_low, self._action_high
        )
        n = len(self._envs)
        reward, terminated, truncated = (
            np.zeros(n),
            np.zeros(n, dtype=bool),
            np.zeros(n, dtype=bool),
        )
        for i, env in enumerate(self._envs):
            # an environment that finished its episode waits for the others
            if self._done[i]:
                terminated[i] = True
                continue
            obs, r, term, trunc, _ = env.step(a[i].astype(env.action_space.dtype))
            self._last[i], reward[i] = self._observation(obs), float(r)
            terminated[i], truncated[i] = bool(term), bool(trunc)
            self._done[i] = term or trunc
        return (
            self._tensor(self._last),
            self._tensor(reward),
            torch.as_tensor(terminated),
            torch.as_tensor(truncated),
        )

    def close(self):
        for env in self._envs:
            env.close()

    def _observation(self, obs):
        return (np.asarray(obs, dtype=np.float64) - self._obs_center) / self._obs_scale

    def _tensor(self, array):
        return torch.as_tensor(np.array(array), dtype=self._dtype, device=self._device)


def gymnasium_available():
    """Whether gymnasium can be imported."""
    try:
        _import_gymnasium()
    except ImportError:
        return False
    return True


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def _import_gymnasium():
    try:
        import gymnasium
    except ImportError as error:
        raise ImportError("GymEnvironment needs gymnasium: pip install gymnasium") from error
    return gymnasium


def _make_envs(gym, env, num_envs):
    """The list of environments of an instance, an id, a factory, or a list."""
    if isinstance(env, (list, tuple)):
        return list(env)
    if isinstance(env, str):
        return [gym.make(env) for _ in range(num_envs)]
    if callable(env) and not hasattr(env, "step"):
        return [env() for _ in range(num_envs)]
    if num_envs != 1:
        raise ValueError(
            "GymEnvironment: several copies need an id, a factory, or a list of environments"
        )
    return [env]


# ----------------------------------------  END OF CODE  ----------------------------------------- #
