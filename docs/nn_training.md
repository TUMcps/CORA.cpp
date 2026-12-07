# Neural-network training

CORA.cpp trains the dense networks it verifies, with the six methods of CORA's `train.m`: point-based
training, set-based training (Koller, Ladner, Althoff, TMLR 2025), PGD adversarial training (`madry`),
interval bound propagation (`gowal`), `trades` and `sabr`. The gradients come from libtorch's autograd
through the network's own forward passes, so training needs the torch backend; it is equally available
from C++ and Python. The design follows what a libtorch or PyTorch user expects: CORA's methods are
ported, not its MATLAB structure.

```
NeuralNetworkModule   the weights as torch parameters (parameters(), to(device), state_dict, torch::save)
Loss (loss.h)         a method = a loss over a batch, built from propagations: PointLoss, SetLoss, MadryLoss,
                      GowalLoss, TradesLoss, SabrLoss; options typed per method (options.h)
make_optimizer        torch::optim::SGD / Adam from CORA's optimizer options; clip_grad_norm
fit / train           the epoch loop over a torch DataLoader; train() builds the module, the data loader
                      and the optimizer from tensors and returns a new network and CORA's loss struct
custom_backward.h     CORA's hand-written backward passes as custom autograd functions (optional)
```

## Three ways in

**`train`** is the convenience. The network given is not changed; it returns the trained network and the
losses (CORA's `loss` struct: `center`, `vol`, `train` per iteration, `val_*` at the validations).

```cpp
SetOptions set;  set.objective = Objective::cross_entropy();  set.perturbation.noise = 0.1;  set.tau = 0.1;
TrainOptions options;  options.optim = OptimizerOptions::adam(5e-3);  options.max_epoch = 50;
TrainResult r = train(nn, x, t, val_x, val_t, set, options);   // x (N, in), t (N, out): rows, torch backend
```

```python
net, loss = net.train(x, t, val_x, val_t, method="set", loss="softmax+log", noise=0.1, tau=0.1,
                      optim=cora.nn.OptimizerOptions.adam(5e-3), max_epoch=50)
```

**`fit`** runs the same loop for a module, a loss and any torch optimizer and `DataLoader` of your own
(`include/cora/nn/train/trainer.h`).

**The losses** are usable in your own loop: `make_loss(options)` gives a function of a network, a batch and
targets, returning scalars with their autograd graph (`total`, `center`, `vol`). The network is built
from your parameters (`NeuralNetworkModule::network()` in C++, `cora.nn.NeuralNetwork([(W, b), ...])` in
Python) so `total.backward()` reaches them; `set_progress(scale)` ramps the noise as the trainer does.
An actor or critic of reinforcement learning builds on the same optimizer factory and losses.

## The methods and their options

Every method has its own options struct (`SetOptions`, `MadryOptions`, ...), the variant `MethodOptions`
holds one. CORA's names are kept: `noise`, `tau`, `kappa`, `lambda`, `pgd_iterations`, `pgd_stepsize`,
`pgd_stepsize_decay(_iter)`, `volume_heuristic` (`interval`, `f-radius`), `init_gens` (`l_inf`, `random`,
`sensitivity`), `num_init_gens`, `num_approx_err`, `poly_method` (`bounds`, `singh`), `approx_error_order`
(`sequential`, `length`). The `Objective` is `mse` (half the squared error, CORA's `'mse'`),
`cross_entropy` of logits (CORA's `'softmax+log'`) or your function of `(t, c, G)` (`'custom'`). The noise
ball is cut to the input space (`input_space_inf`, `input_space_sup`, default [0, 1]). The trainer's
`TrainOptions` holds the optimizer, `max_epoch`, `mini_batch_size`, `shuffle`, the learning rate's decay
(`lr_decay`, `lr_decay_epoch`), `grad_threshold`, the noise's schedule (`warm_up`, `ramp_up`), the
validation (`val_freq`, `early_stop`), `seed` and `device`.

- A robust method at noise 0 is point-based training, as in CORA.
- `warm_up` epochs have noise 0, then it grows linearly to `noise` at `ramp_up`; `gowal`'s kappa ramps
  from 1 down to `kappa` with it.
- The optimizer is `OptimizerOptions::sgd(lr, momentum, lambda)` or `adam(lr, beta1, beta2, epsilon,
  lambda, amsgrad)`: torch's optimizers with CORA's hyperparameters. The weight decay `lambda` is coupled
  L2, the term `lambda w` added to the gradient (as CORA does and as torch's `weight_decay` of SGD and
  Adam does), not AdamW's decoupled decay.

## Gradients

Autograd handles every method by default, through the plain forward passes: `evaluate` at points,
`evaluate_zonotope_batch` (set-based training) and `evaluate_interval_batch` (interval bounds). Two
propagations have an optional **custom backward pass**, CORA's hand-written one, as a custom autograd
function (forward: the propagation; backward: CORA's `backpropZonotopeBatch` or `backpropIntervalBatch`
with the weights' gradients, as `custom_backward` of the matrix exponential in `LinearSys`):

| Switch | Propagation | CORA's pass |
|---|---|---|
| `SetOptions::custom_backward` (+ `exact_backprop`) | zonotope batch | `backpropZonotopeBatch`: through the lines' bounds (`exact_backprop`) or with the lines held |
| `GowalOptions::custom_backward`, `SabrOptions::custom_backward` | interval batch | `backpropIntervalBatch` |

Points, the attacks and the losses always use autograd. `evaluate_zonotope_batch_custom` and
`evaluate_interval_batch_custom` (`custom_backward.h`, `cora.evaluate_*_custom`) use the passes outside
the trainer. `exact_backprop = false` holds each activation's line (slope, offset, error) fixed in the
gradient, in either pass: autograd then differentiates through the lines detached (the values are the
same; `ZonotopeBatchOptions::hold_lines`, Python `evaluate_zonotope_batch(..., hold_lines=True)`). The
exact gradient (the default) is the best with the bounded F-radius size of `method='set'`; the held lines
are for an unbounded size such as the log of the diameter of the RL losses (docs/nn_rl.md).

The custom passes were checked against autograd and float64 finite differences
(`tests/nn/train/test_train_gradients_torch.cpp`) and against MATLAB CORA
(`test_train_matlab_torch.cpp`): they agree. One discrepancy is CORA's, see
[cora-differences.md](cora-differences.md): MATLAB's exact pass is not the gradient of its loss when
`num_approx_err` leaves neurons without an error generator.

## Devices

Parameters, data, the propagations, the random numbers and the optimizer stay on the network's device (or
`TrainOptions::device`); the trained network is returned on the device of the network given. The loss values of
the iterations stay on the device until they are printed or training ends (one copy to the host, not one per
iteration); the validation loss is read on the host at each validation, as early stopping needs it. The random
draws (shuffling, random starts and generators) come from seeded CPU generators and are moved to the
device, so a seed gives the same run on CPU and CUDA up to the floating point of the device.
Training seeds torch's default CPU generator for the loader and restores its state afterwards, so the caller's random numbers are not changed.

## Examples and tests

`examples/cpp/example_neural_network_train_*.cpp` and `examples/python/example_neural_network_train_*.py`:
set-based training (the paper's Fig. 7), the six methods compared, interval bound propagation with the
custom backward pass, the optimizer options, and training on the GPU. The tests are in `tests/nn/train/`
(C++, `*_torch.cpp` only with libtorch) and `tests/python/test_train.py`; the MATLAB reference values
are recorded in `tests/nn/train/matlab_train_reference.h`.
