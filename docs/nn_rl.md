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
agent = cora.nn.rl.DdpgAgent(actor, critic, actor_method="set", critic_method="set", actor_omega=0.5, noise=0.1)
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

The perturbation of an observation `s` is the noise ball `s + noise [-1, 1]^q` (an interval of
radius `noise`, or the generators of a zonotope), propagated as a zonotope
(`evaluate_zonotope_batch`) through the networks.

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
the option `SetPropagation::custom_backward`. With `exact_backprop` false either pass holds the lines of the
activations (slope, offset and error, as functions of the neurons' bounds; autograd differentiates through them
detached), as CORA's `validateRLoptions` does; the values are the same.

**Set `exact_backprop = false` for the set-based agents.** The size term of the RL losses is the logarithm of the
diameter, `log(2 r)` (Wendl et al.), unbounded below. The exact gradient through the enclosure (the default, on)
shrinks it by saturating tanh, and training collapses (the analysis below); with the lines held it trains. The
default stays exact because it is the best gradient for supervised set-based training with the bounded F-radius
size (docs/nn_training.md). Autograd is finite where a set has collapsed to a point: the extreme point of
the "bounds" line is stationary for f(x) - m x, so it stays out of the graph, and the gradient is -x through the
slope (test_neural_network_evaluate_degenerate_torch).

## Environments

`CtrlEnvironment(plant, reward, collision, options)` is CORA's `ctrlEnvironment`. The plant is a `NonlinearSys`
`x' = f(x, u)`, the action is held for the control step `dt`, and the plant is integrated by Runge-Kutta on the
device for all `num_envs` environments at once, sampled every `time_step`. `reward(x, t)` and `collision(x)` are
functions of the sampled trajectory `(N, T, n)` (CORA's one-argument and two-argument reward functions are the
same function). The episode ends at `max_steps` or on a collision (the goal in CORA's examples). Initial states:
`uniform`, `symmetric` (a corner), `center`, `inf`, `sup` of the interval.

`step_set(state, action, step)` is CORA's set-valued step (`evalMode 'set'`): the reachable set of the closed loop
for a state set and an action set over one control step, the next state set, the reward of a set function and
whether the episode ends. `benchmark(agent, env, epsilon)` runs the agent against the perturbation `epsilon` three
ways: set-based (the lower bound of the return), and at points under the naive and the gradient attack.
`compare_agents` and `evaluate_agents_statistically` (mean and 0.95 interval over seeds) run it for several agents.

An environment that is a learned dynamics model implements `Environment` (reset, step, dimensions); the agents do
not know the difference.

## Gymnasium

`cora.nn.rl.GymEnvironment(env)` wraps any `gymnasium.Env` whose action space is a `Box` (an instance, an id such as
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

## Saving and loading

`agent.save(path)` (CORA's `saveobj`) writes one file in torch's archive format (`torch::save`, the format of
`NeuralNetworkModule`'s state): the weights of the actor, the critics and their target networks with their
activations, the state of the optimizers (Adam's moments and step count, SGD's momentum), the options (TD3's as
well), the states of the agent's and the buffer's generators, and the count of updates (TD3's policy delay).
The replay buffer's rows are written only with `save(path, true)` (Python: `buffer=True`): `train()` starts from
an empty buffer, so they matter only to a loop of one's own that calls `update()`.
`Agent::load(path, device)` (Python: `cora.nn.rl.Agent.load(path, device="")`) returns a `DdpgAgent` or a
`Td3Agent` on the saved device or the one asked for. It acts, evaluates and trains on as the saved agent would
have: on the CPU the actions, the benchmark and further updates and episodes are bit-identical
(`tests/nn/rl/test_rl_save_torch.cpp`). Networks with activations that carry parameters (softplus, group sort)
are refused.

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
the initial set to depth 4); the shipped network that Wendl et al. trained set-based is verified as a reference.

**The seed 8 of the example was chosen to show the contrast** (set-based verified, point-based falsified); the results
vary across seeds. With the settings of the example (100 episodes of 8 environments, 32-32 networks, autograd with the
lines held, `exact_backprop` false, the sizes of the sets weighted by 0.003 and 0.0003), over the seeds 1 to 80 on the
CPU the set-based agent was verified three times (seeds 8, 41, 46; unknown at depth 4: 13, 64, 68) and the point-based
agent twice (seeds 38, 80; unknown: 10, 26, 37, 64, 77); the mean returns are 5.0 (set-based) and 5.5 (point-based).
With CORA's backward pass instead (`custom_backward`, the same held lines; slower, and float32 rounding sends the runs
elsewhere) the set-based agent was verified in none of the seeds 1 to 40. In a short run set-based training does not
make a verifiable controller clearly more likely here; the example shows that it can, and what the pipeline costs.
The shipped network of the paper is verified in 0.1 s.

The verdicts are from the CPU. On CUDA the runs differ, because RL amplifies last-bit floating point differences between
devices: seed 8 gave 11.22 (point-based) and 16.18 (set-based) there, both falsified. The rates above are the honest
ones for a sweep.

### Why set-based training fails here, and what helps

The setup of the paper was taken from the authors' script `benchmark_rl_agentDDPG_NavTask.m`
(github.com/ManuelWendl/VerifiablyRobustSetBasedRL) and Tab. 3 of arXiv:2408.09112: the start state (3, 3, 0, 0), the
control step 0.2 s, 40 steps, the reward -(|x| + |y|) minus one for every sampled point inside the obstacle, the end of
the episode in the goal, 4-64-32-2 and 6-64-32-1 networks, DDPG with gamma 0.99, tau 0.005, OU noise 0.2, learning
rates 1e-4 and 1e-3, perturbation radius 0.1, weights 0.1 and 0.01, and **2000 episodes** (20 times the example's).
Not in the sources: the dt of the sampling inside a step (ours 0.05), the paper's seeds, and how nav_set was
trained exactly. The installed MATLAB CORA could not build the NAV environment of that script (an error about the
dimension of `R0` in `ctrlEnvironment`), so there is no MATLAB run of NAV; the update rules were compared line by line
with `@actor/train.m`, `@critic/train.m` and `getPolicyGradient.m`, and agree with them except as noted below.

Training at that setup (one seed, 2000 episodes; verdict of verify with the interval enclosure of
starts, depth 6):

| agent | return | the actions saturate | verdict |
|---|---|---|---|
| PA-PC | -86 | 0.34 | verified |
| SA-PC, autograd | -212 | 1.00 | falsified |
| SA-SC omega 0.5, autograd | -278 | 1.00 | falsified |
| SA-SC omega 0, autograd | -73 | 0.21 | falsified (the nominal run reaches the goal) |
| SA-PC, CORA's backward pass | -162 | 0.00 | falsified (does not reach the goal) |
| SA-SC omega 0.5, CORA's backward pass | -372 | 0.00 | falsified (stays at the start) |
| SA-SC omega 0, CORA's backward pass | -82 | 0.20 | falsified (reaches the goal) |

Isolation in the short run (seeds 1 to 10, 100 episodes, set-based agent only; the mean return and the share of
actions at |a| > 0.99; no run was verified in any row):

| change | mean return | saturated |
|---|---|---|
| autograd, no size term (weights 0) | 1.0 | 0.48 |
| autograd, actor weight 0.001 / 0.01 / 0.03 / 0.1 (critic a tenth) | -22.8 / -11.7 / -17.6 / -26.5 | 0.99 / 0.91 / 1.00 / 1.00 |
| autograd, a ramp of the weights from 0 over 50 or 100 episodes | -23 to -26 | 0.93 to 1.00 |
| autograd, set actor, point critic, weight 0.01 / 0.001 | -22.8 / -22.2 | 0.95 / 0.99 |
| autograd, set critic only (actor weight 0, critic 0.001) | 2.6 | 0.63 |
| autograd, set actor only (actor 0.01, critic 0) | -18.8 | 0.86 |
| CORA's backward pass, actor weight 0.1 / 0.03 / 0.01 / 0 | -15.2 / -13.1 / -3.7 / 0.6 | 0.00 / 0.00 / 0.17 / 0.56 |

The robustness term of the **actor** is the cause, not the weights of the critic, and not the size of the weight:
any positive weight collapses the autograd runs (a ramp does not help, since the collapse needs a positive weight at
the end only). The term is the logarithm of the size of the action set, which is unbounded below, and autograd
differentiates it through the slope of the line of tanh: shrinking the set by saturating tanh lowers the loss without
limit while the gradient of the reward through the saturated tanh vanishes. Adam divides the gradient by its own
size, so a small weight only delays the collapse. CORA's backward pass holds the lines (as autograd does with
`exact_backprop` false), so the size has no gradient through the slope; the actions then do not saturate, and training works for weights of 0.1 down. Two other points of the
comparison: CORA's `exact_backprop true` weighs the size of the critic's value set by 1 through the action's center,
for any eta (ours: by (1 - omega) eta / scale; docs/cora-differences.md), and the size of the critic's value set,
weighted by 0.001 or 0.01, is harmless. CORA has no schedule of the weights or of the perturbation radius, so no
ramp of the radius was tried.

The examples therefore hold the lines for the set-based agents (`exact_backprop` false; the NAV example also with
CORA's backward pass, `custom_backward`) and the weights 0.003 and 0.0003.

Two defects of the library came out of this and are fixed: ReLU's autograd gradient at a point set was 0 / 0 in float32
(the denominator 1e-300 underflows), and the size term of a collapsed set (radius below 1e-30) could overflow. Set-based
runs had produced NaN weights; with the first fix they no longer do. The same 0 / 0 was in CORA's exact backward pass
(`custom_backward`, `exact_backprop`): the derivatives of a crossing ReLU's line divided by the squared width of its
bounds, which underflows in float32 below a width of about 1e-19 (a critic neuron at an action set that the saturated
tanh of the actor has collapsed), so the actor's weights became NaN in about 40% of the NAV runs with a size weight;
the derivatives are now written in u / (u - l) and -l / (u - l), with no square of the width. Autograd had the
same defect at widths below float's least normal (1.2e-38, a critic neuron whose weights on the observation have
decayed to 1e-27): the floor 1e-300 of the denominator is 0 in float32, and autograd's u / (u - l)^2 overflowed
(NaN in the 300-episode NAV run, lambda 0.997). Both passes now floor the width at the dtype's least normal
(`least_normal`); a slope in [0, 1] is sound at any width, so only these subnormal widths see a different slope.

## Examples and tests

`examples/cpp/example_neural_network_rl_01_quadrocopter.cpp` (DDPG) and `..._02_pendulum.cpp` (TD3) are CORA's
two benchmarks, point against set-based, with the evaluation under perturbations; the Python versions are the
same, and `examples/python/example_neural_network_rl_03_gymnasium.py` trains on Pendulum-v1. The defaults run
under a minute on the CPU; `--paper` is the 300 episodes and the networks of CORA's examples. The tests are in
`tests/nn/rl/` (C++, `*_torch.cpp` only with libtorch) and `tests/python/test_rl.py`,
`tests/python/test_rl_gymnasium.py`; the values of MATLAB CORA's agents are recorded in
`tests/nn/rl/matlab_rl_reference.h` (script: `matlab_rl_reference.m`).
