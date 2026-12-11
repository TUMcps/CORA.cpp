// priv_loss_common - what the losses share: outputs, the objective, the input interval
//
// See priv_loss_common.h.
//
// Syntax:
//           torch::Tensor z = priv_pgd_attack(net, z0, t, epsilon, pgd, l, u);
//
// See also: priv_loss_common.h
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/computePGDAttack.m
// CORA: nn/@neuralNetwork/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/train/private/priv_loss_common.h"
#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "cora/nn/train/custom_backward.h"
#include "cora/nn/train/loss.h"
#include "cora/nn/train/options/objective.h"
#include "cora/nn/train/options/perturbation.h"
#include "cora/nn/train/options/pgd.h"

#include <ATen/ScalarOps.h>
#include <cstdint>
#include <utility>

#include <algorithm>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

// The outputs and the objective -------------------------------------------------------------------

torch::Tensor priv_outputs(const NeuralNetwork &net, const torch::Tensor &x) {
    // 1. the network at the rows, with the graph
    return to_torch(net.evaluate(from_torch(x)));
}

torch::Tensor priv_objective(const Objective &objective, const torch::Tensor &t,
                             const torch::Tensor &y) {
    // 1. the number of rows
    const double batch = double(t.size(0));
    // 2. the objective of its kind
    switch (objective.kind) {
    case Objective::Kind::mse:
        return 0.5 / batch * (y - t).square().sum();
    case Objective::Kind::cross_entropy: {
        // the log-softmax of the logits shifted by their maximum (numerically stable)
        const torch::Tensor shifted = y - std::get<0>(y.max(1, true));
        const torch::Tensor log_softmax = shifted - shifted.exp().sum(1, true).log();
        return -1.0 / batch * (t * log_softmax).sum();
    }
    case Objective::Kind::custom:
        return to_torch(objective.custom(from_torch(t), from_torch(y), Tensor()));
    }
    // 3. no other kind exists
    CORA_FAIL(Error::wrong_value, "the objective of a loss is mse, cross_entropy or custom");
}

std::pair<torch::Tensor, torch::Tensor> priv_input_space(const Perturbation &p,
                                                         const torch::Tensor &x) {
    // 1. a bound of the input interval: the given one, or the fallback as a host scalar (no kernel)
    const auto bound = [&](const Tensor &given, double fallback) {
        if (!given.defined()) {
            return at::native::wrapped_scalar_tensor(fallback);
        }
        return to_torch(given).to(x.options());
    };
    // 2. the bounds of the input space, [0, 1] where none is given
    return {bound(p.input_inf, 0.0), bound(p.input_sup, 1.0)};
}

std::pair<torch::Tensor, torch::Tensor> priv_input_box(const Perturbation &p,
                                                       const torch::Tensor &x, double radius) {
    // 1. the input space
    const auto [inf, sup] = priv_input_space(p, x);
    // 2. the ball of the radius around x, cut to the input space
    return {torch::max(x - radius, inf), torch::min(x + radius, sup)};
}


// The attack --------------------------------------------------------------------------------------

torch::Tensor priv_uniform_like(torch::Generator &generator, const torch::Tensor &x) {
    // 1. drawn on the CPU, so that a seed gives the same values on every device
    return torch::rand(x.sizes(), generator, x.options().device(torch::kCPU)).to(x.device());
}

torch::Tensor priv_pgd_attack(const NeuralNetwork &net, const torch::Tensor &z0,
                              const torch::Tensor &t, double epsilon, const Pgd &pgd,
                              const torch::Tensor &l, const torch::Tensor &u) {
    // 1. an attack records no gradient
    torch::NoGradGuard no_grad;
    // 2. the box of the attack: the ball of the radius around the start, cut to the input box
    const torch::Tensor lower = torch::max(l, z0 - epsilon), upper = torch::min(u, z0 + epsilon);
    // 3. the first iterate is the start, with the first stepsize
    torch::Tensor z = z0.detach();
    double stepsize = pgd.stepsize;
    // 4. the iterations
    for (int64_t q = 1; q <= pgd.iterations; ++q) {
        // 4.a the stepsize decays at the given iterations
        if (std::find(pgd.decay_at.begin(), pgd.decay_at.end(), q) != pgd.decay_at.end()) {
            stepsize *= pgd.decay;
        }
        // 4.b a step along the gradient's sign
        z = to_torch(net.compute_fgsm_attack(from_torch(z), from_torch(t), stepsize));
        // 4.c projected onto the box
        z = torch::min(upper, torch::max(lower, z));
    }
    // 5. the attack is the last iterate
    return z;
}

std::pair<torch::Tensor, torch::Tensor> priv_interval(const NeuralNetwork &net, bool custom,
                                                      const torch::Tensor &l,
                                                      const torch::Tensor &u) {
    // 1. the bounds of the output: by the custom pass or by autograd's
    const auto [lower, upper] =
        custom ? evaluate_interval_batch_custom(net, from_torch(l), from_torch(u))
               : net.evaluate_interval_batch(from_torch(l), from_torch(u));
    // 2. the bounds as torch tensors
    return {to_torch(lower), to_torch(upper)};
}

SetOutput priv_zonotope(const NeuralNetwork &net, bool custom, bool exact, const torch::Tensor &c,
                        const torch::Tensor &G, const ZonotopeBatchOptions &options) {
    // 1. the options of autograd's pass, which holds the lines (detached) without exact
    ZonotopeBatchOptions held = options;
    held.hold_lines = !exact;
    // 2. the output zonotopes: by the custom pass or by autograd's
    const ZonotopeBatch Y =
        custom ? evaluate_zonotope_batch_custom(net, from_torch(c), from_torch(G), options, exact)
               : net.evaluate_zonotope_batch(from_torch(c), from_torch(G), held);
    // 3. the center, the generators and the radius (if any) as torch tensors
    return {to_torch(Y.c), to_torch(Y.G), Y.dr.defined() ? to_torch(Y.dr) : torch::Tensor()};
}

// the worst case of the logits for the target's class
torch::Tensor priv_worst_case(const torch::Tensor &t, const torch::Tensor &lower,
                              const torch::Tensor &upper) {
    // 1. the lower bound at the target's class, the upper one elsewhere
    return t * lower + (1.0 - t) * upper;
}

// the values of a loss, as tensors of the library
LossValue priv_value(const torch::Tensor &total, const torch::Tensor &center,
                     const torch::Tensor &vol) {
    // 1. the three values as tensors of the library
    return {from_torch(total), from_torch(center), from_torch(vol)};
}

// the loss of the points, three values
LossValue priv_point_value(const Objective &objective, const NeuralNetwork &net, const Tensor &x,
                           const Tensor &t) {
    // 1. the objective at the network's outputs
    const torch::Tensor loss =
        priv_objective(objective, to_torch(t), priv_outputs(net, to_torch(x)));
    // 2. the loss is the center, the size of the set is 0
    return priv_value(loss, loss, torch::zeros({}, loss.options()));
}

TorchLoss::TorchLoss(Objective objective, uint64_t seed)
    : objective_(std::move(objective)),
      generator_(torch::make_generator<torch::CPUGeneratorImpl>(seed)) {}

Tensor TorchLoss::at_points(const NeuralNetwork &net, const Tensor &x, const Tensor &t) const {
    // 1. the objective at the network's outputs
    return from_torch(priv_objective(objective_, to_torch(t), priv_outputs(net, to_torch(x))));
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
