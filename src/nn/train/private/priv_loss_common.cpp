// priv_loss_common - what the losses of the methods share: outputs, the objective, the input box
//
// See priv_loss_common.h.
//
// Syntax:   torch::Tensor z = priv_pgd_attack(net, z0, t, epsilon, pgd, l, u);
// See also: priv_loss_common.h
//
// CORA: nn/@neuralNetwork/computePGDAttack.m
// CORA: nn/@neuralNetwork/train.m:aux_computeLoss
// CORA authors: Lukas Koller
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#include "nn/train/private/priv_loss_common.h"

#include <algorithm>

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora {

// ===========================================  MAIN  =========================================== //

torch::Tensor priv_outputs(const NeuralNetwork &net, const torch::Tensor &x) {
    return to_torch(net.evaluate(from_torch(x)));
}

torch::Tensor priv_objective(const Objective &objective, const torch::Tensor &t,
                             const torch::Tensor &y) {
    const double batch = double(t.size(0));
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
    return y.sum();
}

std::pair<torch::Tensor, torch::Tensor> priv_input_space(const Perturbation &p,
                                                         const torch::Tensor &x) {
    const auto bound = [&](const Tensor &given, double fallback) {
        if (!given.defined()) return torch::full({}, fallback, x.options());
        return to_torch(given).to(x.options());
    };
    return {bound(p.input_inf, 0.0), bound(p.input_sup, 1.0)};
}

std::pair<torch::Tensor, torch::Tensor> priv_input_box(const Perturbation &p, const torch::Tensor &x,
                                                       double radius) {
    const auto [inf, sup] = priv_input_space(p, x);
    return {torch::max(x - radius, inf), torch::min(x + radius, sup)};
}

torch::Tensor priv_uniform_like(torch::Generator &generator, const torch::Tensor &x) {
    // drawn on the CPU, so that a seed gives the same values on every device
    return torch::rand(x.sizes(), generator, x.options().device(torch::kCPU)).to(x.device());
}

torch::Tensor priv_pgd_attack(const NeuralNetwork &net, const torch::Tensor &z0,
                              const torch::Tensor &t, double epsilon, const Pgd &pgd,
                              const torch::Tensor &l, const torch::Tensor &u) {
    // an attack records no gradient
    torch::NoGradGuard no_grad;
    const torch::Tensor lower = torch::max(l, z0 - epsilon), upper = torch::min(u, z0 + epsilon);
    torch::Tensor z = z0.detach();
    double stepsize = pgd.stepsize;
    for (int64_t q = 1; q <= pgd.iterations; ++q) {
        if (std::find(pgd.decay_at.begin(), pgd.decay_at.end(), q) != pgd.decay_at.end())
            stepsize *= pgd.decay;
        z = to_torch(net.compute_fgsm_attack(from_torch(z), from_torch(t), stepsize));
        z = torch::min(upper, torch::max(lower, z));
    }
    return z;
}

std::pair<torch::Tensor, torch::Tensor> priv_interval(const NeuralNetwork &net, bool custom,
                                                      const torch::Tensor &l, const torch::Tensor &u) {
    const auto [lower, upper] = custom
                                    ? evaluate_interval_batch_custom(net, from_torch(l), from_torch(u))
                                    : net.evaluate_interval_batch(from_torch(l), from_torch(u));
    return {to_torch(lower), to_torch(upper)};
}

SetOutput priv_zonotope(const NeuralNetwork &net, bool custom, bool exact, const torch::Tensor &c,
                        const torch::Tensor &G, const ZonotopeBatchOptions &options) {
    const ZonotopeBatch Y = custom ? evaluate_zonotope_batch_custom(net, from_torch(c), from_torch(G),
                                                                    options, exact)
                                   : net.evaluate_zonotope_batch(from_torch(c), from_torch(G), options);
    return {to_torch(Y.c), to_torch(Y.G), Y.dr.defined() ? to_torch(Y.dr) : torch::Tensor()};
}

torch::Tensor priv_worst_case(const torch::Tensor &t, const torch::Tensor &lower,
                              const torch::Tensor &upper) {
    return t * lower + (1.0 - t) * upper;
}

LossValue priv_value(const torch::Tensor &total, const torch::Tensor &center,
                     const torch::Tensor &vol) {
    return {from_torch(total), from_torch(center), from_torch(vol)};
}

LossValue priv_point_value(const Objective &objective, const NeuralNetwork &net, const Tensor &x,
                           const Tensor &t) {
    const torch::Tensor loss = priv_objective(objective, to_torch(t), priv_outputs(net, to_torch(x)));
    return priv_value(loss, loss, torch::zeros({}, loss.options()));
}

TorchLoss::TorchLoss(Objective objective, uint64_t seed)
    : objective_(std::move(objective)),
      generator_(torch::make_generator<torch::CPUGeneratorImpl>(seed)) {}

Tensor TorchLoss::at_points(const NeuralNetwork &net, const Tensor &x, const Tensor &t) const {
    return from_torch(priv_objective(objective_, to_torch(t), priv_outputs(net, to_torch(x))));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
