"""rl - reinforcement learning: agents, environments and the replay buffer

`DdpgAgent` and `Td3Agent` train a `NeuralNetwork` actor against an environment: a `CtrlEnvironment`
of a control system, a Python subclass of `Environment`, or a Gymnasium environment through
`GymEnvironment`. `ReplayBuffer` holds the experience, `compare_agents` ranks trained agents, and
`td_target` and `volume_loss` are the losses. All of it needs a build with libtorch: this module
imports without it, and reading one of its names says so.

    from cora.nn.rl import DdpgAgent, CtrlEnvironment

    agent = DdpgAgent(actor, critic)

See also: cora.nn, cora.dynamics, docs/nn_rl.md
"""

# Authors:       Claude Sonnet 5.5
# Written:       07-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from ..._home import adopt, torch_only


__all__ = []

try:
    from ..._cora import (
        Agent,
        CtrlEnvironment,
        DdpgAgent,
        Environment,
        ReplayBuffer,
        Td3Agent,
        compare_agents,
        td_target,
        volume_loss,
    )
    from .gymnasium_adapter import GymEnvironment

    __all__ += [
        "Agent",
        "CtrlEnvironment",
        "DdpgAgent",
        "Environment",
        "GymEnvironment",
        "ReplayBuffer",
        "Td3Agent",
        "compare_agents",
        "td_target",
        "volume_loss",
    ]
except ImportError:  # a build without libtorch
    __getattr__ = torch_only(
        __name__,
        [
            "Agent",
            "CtrlEnvironment",
            "DdpgAgent",
            "Environment",
            "GymEnvironment",
            "ReplayBuffer",
            "Td3Agent",
            "compare_agents",
            "td_target",
            "volume_loss",
        ],
    )

adopt(__name__)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
