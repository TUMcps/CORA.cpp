// priv_set_loss - set-based training
//
// The loss of the output zonotopes of the inputs' noise balls (Koller, Ladner, Althoff): each
// point x becomes the interval [x - noise, x + noise] cut to the input space, as a zonotope with
// the generators of init_gens (the interval's own, random ones, or those of the inputs with the
// largest gradient); the batch goes through evaluate_zonotope_batch, whose activations are lines
// over the neurons' bounds with an error generator each. The loss is (1 - tau) the objective of the
// center + tau the size of the generators (sum of absolute values, or the F-radius, divided by the
// batch, the output dimension and the noise). The backward pass is autograd's through the
// propagation (the lines move with the bounds; with exact_backprop false they are detached, held),
// or the hand-written backward pass of the zonotope batch with its exact_backprop
// (custom_backward). The F-radius of a zero set has the gradient 0.
//
// Syntax:
//           auto loss = priv_set_loss(SetOptions{});
//           LossValue v = (*loss)(net, x, t);
//
// See also: cora/nn/train/loss.h, priv_loss_common.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Set-based training for neural network verification",
//        Transactions on Machine Learning Research, 2025.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m
// CORA: nn/@neuralNetwork/evaluateZonotopeBatch.m
// CORA: nn/@neuralNetwork/backpropZonotopeBatch.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "cora/nn/train/loss.h"
#include "cora/nn/train/options/objective.h"
#include "cora/nn/train/options/set_options.h"
#include "nn/train/private/priv_loss_common.h"
#include "nn/train/private/priv_losses.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The size of the set -----------------------------------------------------------------------------

/// The F-radius sqrt(sum of squares) of each set (B): its gradient is 0 for the zero set.
torch::Tensor aux_f_radius(const torch::Tensor &squares) {
    const torch::Tensor zero = squares == 0;
    return torch::where(zero, torch::zeros_like(squares),
                        torch::where(zero, torch::ones_like(squares), squares).sqrt());
}

class SetLoss final : public TorchLoss {
  public:
    explicit SetLoss(const SetOptions &options)
        : TorchLoss(options.objective, options.seed), o_(options) {}

    // NOLINTBEGIN(clones): the start of every attack-and-set method is the same by design
    LossValue operator()(const NeuralNetwork &net, const Tensor &xt, const Tensor &tt) override {
        const torch::Tensor x = to_torch(xt), t = to_torch(tt);
        const double noise = o_.perturbation.noise * scale_;
        // without noise every method is the point loss (CORA)
        if (noise == 0.0) {
            return priv_point_value(objective_, net, xt, tt);
        }
        // the intervals around the points, cut to the input space: their centers and radii
        const auto [l, u] = priv_input_box(o_.perturbation, x, noise);
        const torch::Tensor centers = 0.5 * (u + l), radii = 0.5 * (u - l);
        ZonotopeBatchOptions zo;
        zo.num_approx_err = o_.num_approx_err;
        zo.poly_method = o_.poly_method;
        zo.approx_error_order = o_.approx_error_order;
        const torch::Tensor G = generators(net, centers, radii, t, noise);
        const SetOutput Y =
            priv_zonotope(net, o_.custom_backward, o_.exact_backprop, centers, G, zo);
        torch::Tensor center, vol;
        const torch::Tensor total = value(t, Y, noise, center, vol);
        return priv_value(total, center, vol);
    }
    // NOLINTEND(clones)

  private:
    /// The input generators (B, q, n) of the intervals with the radii `radius` (B, n) around
    /// `center`.
    torch::Tensor generators(const NeuralNetwork &net, const torch::Tensor &center,
                             const torch::Tensor &radius, const torch::Tensor &t, double noise) {
        const int64_t B = center.size(0), n = center.size(1);
        // without any noise the generators are 0 (a tensor mask: no host test)
        const torch::Tensor noisy = (radius > 0).any().to(center.scalar_type());
        if (o_.init_gens == InitGens::l_inf) {
            return torch::diag_embed(radius);
        }
        const int64_t q =
            std::isinf(o_.num_init_gens) ? n : std::min<int64_t>(n, int64_t(o_.num_init_gens));
        if (o_.init_gens == InitGens::random) {
            // random generators in [-1, 1], each input's scaled to the sum `noise`
            const torch::Tensor G =
                2.0 * priv_uniform_like(generator_, center.new_empty({B, q, n})) - 1.0;
            return noisy * noise * G /
                   G.abs().sum(1, true).clamp_min(
                       std::numeric_limits<double>::epsilon()); // NOLINT(tolerance): CORA's eps
        }
        // sensitivity: a generator for each of the q inputs of the largest gradient of the loss
        torch::NoGradGuard no_grad;
        const torch::Tensor y = priv_outputs(net, center);
        const torch::Tensor grad = to_torch(net.backprop(from_torch(center), from_torch(y - t)));
        const torch::Tensor dims = std::get<1>(grad.sort(1, true)).slice(1, 0, q);
        torch::Tensor G = torch::zeros({B, q, n}, center.options());
        G.scatter_(2, dims.unsqueeze(2), radius.gather(1, dims).unsqueeze(2));
        return G;
    }

    /// (1 - tau) objective of the center + tau size of the set, divided by the batch, the output
    /// dimension and the noise.
    torch::Tensor value(const torch::Tensor &t, const SetOutput &Y, double noise,
                        torch::Tensor &center, torch::Tensor &vol) const {
        if (objective_.kind == Objective::Kind::custom) {
            // CORA: the custom loss is the total, the center and the volume count 0
            center = vol = torch::zeros({}, Y.c.options());
            return to_torch(objective_.custom(from_torch(t), from_torch(Y.c), from_torch(Y.G)));
        }
        center = priv_objective(objective_, t, Y.c);
        const double batch = double(t.size(0)), outputs = double(t.size(1));
        const bool with_dr = o_.interval_center && Y.dr.defined();
        torch::Tensor size;
        if (o_.volume_heuristic == VolumeHeuristic::interval) {
            // the sum of the absolute values of all generators (and of the radius)
            size = Y.G.abs().sum();
            if (with_dr) {
                size = size + Y.dr.abs().sum();
            }
            size = size / batch;
        } else {
            // the F-radius of each set, averaged over the batch
            torch::Tensor squares = Y.G.square().sum({1, 2});
            if (with_dr) {
                squares = squares + Y.dr.square().sum(1);
            }
            size = aux_f_radius(squares).sum() / batch;
        }
        vol = size / (outputs * noise);
        return (1.0 - o_.tau) * center + o_.tau * vol;
    }

    SetOptions o_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

// The loss ----------------------------------------------------------------------------------------

std::unique_ptr<Loss> priv_set_loss(const SetOptions &options) {
    // 1. the loss of the options
    return std::make_unique<SetLoss>(options);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
