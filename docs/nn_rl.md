# Set-based reinforcement learning

CORA.cpp trains agents with the actor-critic methods of CORA's `nn/rl` (Wendl, Koller, Ladner, Althoff,
*Training verifiably robust agents using set-based reinforcement learning*, TMLR 2026): DDPG and TD3,
trained point-based or set-based, and the adversarial baselines of Pattanaik et al. It is written on
libtorch (the torch backend), builds on the training module ([nn_training.md](nn_training.md)) and is equally
available from C++ and Python. The design follows what a libtorch or PyTorch user expects: CORA's mathematics
and semantics are ported, not its MATLAB structure; each departure and its reason is in
[cora-differences.md](cora-differences.md).

```
Environment (environment.h)   reset() -> (N, n), step(a (N, m)) -> observations, rewards, terminated, truncated
CtrlEnvironment               CORA's ctrlEnvironment: a NonlinearSys plant, reward and collision functions, N copies
ReplayBuffer                  the transitions on the device, as a ring; seeded sampling
Actor, Critic                 a NeuralNetworkModule, its target, torch's optimizer, and its training step
losses.h                      td_target, soft_update, volume_loss, critic_loss, actor_loss, attack_observation
DdpgAgent, Td3Agent           actor + critics + buffer: act, explore, observe, update, train, benchmark
evaluate.h                    benchmark, compare_agents, evaluate_agents_statistically
GymEnvironment (Python)       any gymnasium.Env with continuous actions as an Environment
```

## Three ways in

**`train`** is CORA's loop: `agent.train(env, episodes)` resets the environment, acts with exploration noise,
stores the transitions, and updates once per step when the buffer holds a batch. It returns the history
(`reward`, `q0` and the losses per episode).

```cpp
DdpgOptions o;  o.actor.method = SetActor{0.1, 0.5};  o.critic.method = SetCritic{};  o.noise.radius = 0.1;
DdpgAgent agent(actor_nn, critic_nn, o);   RlHistory h = agent.train(env, {.episodes = 300});
```

```python
agent = cora.DdpgAgent(actor, critic, actor_method="set", critic_method="set", actor_omega=0.5, noise=0.1)
history = agent.train(env, episodes=300)
```

**The steps of the loop** are methods of their own, so that a program can write its own: `act`, `explore`,
`observe`, `ready`, `update` (critics, actor, targets), and `next_exploration`. The environment may be anything
that implements `Environment`, a learned dynamics model included.

**The pieces of an update** are functions of networks and tensors: `critic_loss` and `actor_loss` return the
scalars with their autograd graph (`total`, `center`, `vol`), `td_target`, `soft_update`, `volume_loss`,
`attack_observation`. `Actor` and `Critic` are their torch modules and optimizers. The network is a
`NeuralNetworkModule` as in the training module; the optimizer is `make_optimizer` (Adam or SGD with CORA's
hyperparameters).

## What is set-based

The perturbation of an observation `s` is the noise ball `s + noise [-1, 1]^q` (a box of radius `noise`, or
the generators of a zonotope), propagated as a zonotope (`evaluate_zonotope_batch`) through the networks.

- **Set-based actor** (`SetActor{eta, omega}`): the actor maps the ball to a set of actions with a center
  and generators. The loss is minus the mean value of the action's center, plus `eta` times the logarithmic
  size `1/B sum log(2 r)` of the set of actions over the noise (`r` the sum of the absolute generators).
- **Set-based critic** (`SetCritic{eta}`, needs a set-based actor): the critic maps the state's ball and the
  action set (over the same generators) to a set of values. Its loss is half the squared error of the center
  against the temporal-difference target plus `eta` times the size of the value set. The actor's loss then
  uses the value set: the generators' gradient through the critic is weighed by `(1 - omega) eta / noise`, the
  actor's own size by `omega eta / noise`, as CORA's `backpropZonotopeBatch` combines them by hand.
- **Adversarial baselines** (`AttackActor`: `rand`, `extreme`, `naive`, `grad`): the actor trains at points but
  acts on an attacked observation (the least valued by the target critic of `samples` Beta perturbations).

The replay buffer of a set-based critic stores the generators of the action set with the transition: the
actor's set at the state at the time, over the noise's generators and the errors of its activations. As CORA
does, the stored action is the center of that set, not the action executed with the exploration noise.

The gradients are autograd's by default, as everywhere in the training stack. CORA's hand-written backward pass is
the option `SetPropagation::custom_backward`, and with `exact_backprop` false it holds the lines of the activations,
as CORA's `validateRLoptions` does. Autograd is finite where a set has collapsed to a point: the extreme point of
the "bounds" line is stationary for f(x) - m x, so it stays out of the graph, and the gradient is -x through the
slope (test_neural_network_evaluate_degenerate_torch).

## Environments

`CtrlEnvironment(plant, reward, collision, options)` is CORA's `ctrlEnvironment`. The plant is a `NonlinearSys`
`x' = f(x, u)`, the action is held for the control step `dt`, and the plant is integrated by Runge-Kutta on the
device for all `num_envs` environments at once, sampled every `time_step`. `reward(x, t)` and `collision(x)` are
functions of the sampled trajectory `(N, T, n)` (CORA's one-argument and two-argument reward functions are the
same function). The episode ends at `max_steps` or on a collision (the goal in CORA's examples). Initial states:
`uniform`, `symmetric` (a corner), `center`, `inf`, `sup` of the box.

`step_set(state, action, step)` is CORA's set-valued step (`evalMode 'set'`): the reachable set of the closed loop
for a state set and an action set over one control step, the next state set, the reward of a set function and
whether the episode ends. `benchmark(agent, env, epsilon)` runs the agent against the perturbation `epsilon` three
ways: set-based (the lower bound of the return), and at points under the naive and the gradient attack.
`compare_agents` and `evaluate_agents_statistically` (mean and 0.95 interval over seeds) run it for several agents.

An environment that is a learned dynamics model implements `Environment` (reset, step, dimensions); the agents do
not know the difference.

## Gymnasium

`cora.GymEnvironment(env)` wraps any `gymnasium.Env` whose action space is a `Box` (an instance, an id such as
`"Pendulum-v1"`, or a factory; `num_envs` copies run in lockstep). The actor's actions in `[-1, 1]` are scaled to
the action space, the observations can be mapped to `[-1, 1]` (`normalize_observation`), and `terminated` and
`truncated` are Gymnasium's (the target bootstraps through a truncation). Gymnasium is optional: it is imported when
the adapter is built, `import cora` does not need it, and the tests skip without it.

A Gymnasium environment is a black box (`step(action)` gives one next observation), so what is set-based is
limited: the **agent's networks** are trained set-based as in the paper (the noise ball around an observed state
through the actor and the critic), the **environment's dynamics are not propagated**. The set-valued benchmark
(`benchmark`, `step_set`) needs a `CtrlEnvironment`; on a Gymnasium environment the robustness is measured by
rollouts under the attacks (`agent.attack(obs, "naive", epsilon)`, `example_neural_network_rl_03_gymnasium`).

## Seeds and devices

Every random number comes from seeded CPU generators of the agent, the buffer and the environment (the seeds in
the options), moved to the device: a seed gives the same run on CPU and CUDA up to the device's floating point, and
torch's global generator is neither read nor reseeded. Networks, buffer, optimizers and the environment's tensors
stay on `AgentOptions::device` (empty: the actor's); the host transfers of the loop are the flags of finished
episodes, and the losses once per episode.

## Cost of an update

A set-based update is limited by the number of small tensor operations, not by arithmetic. For DDPG with a 2-32-16-1
actor and a 3-32-16-1 critic, batch 64, on one CPU core (best of seven runs of 50 updates):

| | before | after |
|---|---|---|
| set-based update, torch's default of 16 threads | 26.5 ms | 7.8 ms |
| set-based update, 1 thread | 8.1 ms | 7.8 ms |
| point-based update | 1.2 ms | 1.2 ms |
| tensor operations per set-based update | about 4000 | about 3700 |

The breakdown at one thread, before: the batch 0.04 ms, the targets 0.12 ms, the critic's update 3.3 ms, the actor's
update 6.6 ms (two set propagations with their backward passes), the soft updates 0.13 ms. There is no host
synchronization in an update; the losses stay on the device. What changed:

- `AgentOptions::threads` (default 1; 0 keeps torch's setting). With the tensors this small the thread pool of the
  intra-op parallelism cost more than it gained: at torch's default of 16 threads an update was 3.4 times slower than at
  one. `update` and `train` set it for their duration and restore it. A width of 128 is arithmetic-bound (about 75 ms) and
  gains nothing from either setting.
- The four candidates of the "bounds" line of tanh and sigmoid are stacked into one tensor (7 % fewer operations,
  4 % faster, forward values identical; the lean oracle tests are unchanged).

On a GPU the same update is about 3700 kernel launches, about 20 to 30 ms at a launch cost of 5 to 8 us: not faster than
the CPU at this size (an expectation, not a measurement). A GPU pays off with wider networks or batches, where the
arithmetic dominates; capturing the update in a CUDA graph would remove the launch cost and is not done.

## Verifying what was trained: NAV

`example_neural_network_rl_04_nav` (C++ and Python) is the navigation task of the ARCH-COMP AINNCS category: the plant
and the specification of `benchmark_neur_net_contr_reach_nav` (a robot x' = (x3 cos x4, x3 sin x4, u1, u2) from
[2.9, 3.1]^2 at rest, in the goal [-0.5, 0.5]^2 at t = 6, never in the obstacle [1, 2]^2) as a `CtrlEnvironment`. A
point-based and a set-based DDPG agent train from the same weights, and each trained actor goes to
`NeurNetContrSys::verify` with the benchmark's settings (steps of 0.1, regression lines, 20 random runs, splitting of
the initial set); the shipped network that Wendl et al. trained set-based is verified as a reference (VERIFIED). The
reward is ours (progress to the goal, a bonus in the goal, a penalty and the end of the episode in the obstacle); the
paper's is not in CORA.

**The outcome the paper reports, a verifiable controller from set-based training, did not come out of a short run.**
With the default settings (100 episodes of 8 environments, 32-32 networks, sizes of the sets weighted by 0.01 and 0.001,
which are smaller than the defaults because the larger ones made the set-based actor saturate), over the seeds 1 to 30:

| | point-based (PA-PC) | set-based (SA-SC) |
|---|---|---|
| verified | 4 of 30 (seeds 8, 13, 22, 26) | 0 of 30 |
| falsified by the random runs | 26 of 30 | 30 of 30 |
| return above 0 | 20 of 30 | 0 of 30 |

The set-based return was above the point-based one in 3 of the 30 seeds. A run at 300 episodes with 64-64 networks
(`--paper`, 470 s, seed 1) verified neither. The default seed 1 was not picked to show a difference: no seed of the 30
gives a verified set-based and an unverified point-based controller (the opposite occurred four times). The set-based
agent learns more slowly than the point-based one here (its actor is pulled to saturate by the size term of its sets);
the shipped network was trained far longer and tuned for this task. What the example does show is the pipeline: train,
extract the actor, verify it with the set-based reachability, and the time of each.

Two defects of the library came out of this and are fixed: ReLU's autograd gradient at a point set was 0 / 0 in float32
(the denominator 1e-300 underflows), and the size term of a collapsed set (radius below 1e-30) could overflow. Set-based
runs had produced NaN weights; with the first fix they no longer do.

## Examples and tests

`examples/cpp/example_neural_network_rl_01_quadrocopter.cpp` (DDPG) and `..._02_pendulum.cpp` (TD3) are CORA's
two benchmarks, point against set-based, with the evaluation under perturbations; the Python versions are the
same, and `examples/python/example_neural_network_rl_03_gymnasium.py` trains on Pendulum-v1. The defaults run
under a minute on the CPU; `--paper` is the 300 episodes and the networks of CORA's examples. The tests are in
`tests/nn/rl/` (C++, `*_torch.cpp` only with libtorch) and `tests/python/test_rl.py`,
`tests/python/test_rl_gymnasium.py`; the values of MATLAB CORA's agents are recorded in
`tests/nn/rl/matlab_rl_reference.h` (script: `matlab_rl_reference.m`).
