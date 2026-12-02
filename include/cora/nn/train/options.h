// options - the options of training: one struct per method, the trainer's, the optimizer's
//
// A training method is a loss over a batch, built from a propagation of the network, with options
// of its own: PointOptions, SetOptions (set-based training), MadryOptions (PGD), GowalOptions
// (interval bound propagation), TradesOptions and SabrOptions, held in the variant MethodOptions.
// The loss is chosen by the Objective (mean squared error, cross-entropy of logits, or a function
// of the program). The noise (the radius of the perturbation) of the robust methods ramps up with
// the trainer's schedule. Fields are named and meant as in CORA's options.nn.train (noise, tau,
// kappa, lambda, pgd_*); what CORA keeps in one struct for all methods is split by method here.
// validate() raises the errors of CORA's validateNNoptions.
//
// Syntax:
//           SetOptions set;   set.perturbation.noise = 0.1;   set.tau = 0.1;   validate(set);
//           TrainOptions train;   train.optim = OptimizerOptions::adam(1e-3);
//
// See also: cora/nn/train/loss.h, cora/nn/train/train.h, docs/nn_training.md
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Set-based training for neural network verification",
//        Transactions on Machine Learning Research, 2025.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/optim/nnOptimizer.m:nnOptimizer
// CORA: nn/optim/nnSGDOptimizer.m:nnSGDOptimizer
// CORA: nn/optim/nnAdamOptimizer.m:nnAdamOptimizer
// CORA: nn/optim/nnOptimizer.m:print
// CORA: nn/optim/nnSGDOptimizer.m:print
// CORA: nn/optim/nnAdamOptimizer.m:print

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <variant>
#include <vector>

namespace cora {
// The objective -----------------------------------------------------------------------------------

/// A loss of the targets t, the centers c (B, out) and the generators G (B, q, out) of the output
/// set (undefined for points): a scalar, written with differentiable Tensor operations.
using CustomLoss = std::function<Tensor(const Tensor &t, const Tensor &c, const Tensor &G)>;

/// What a method minimizes on the outputs y at the targets t (rows): mse (half the squared error,
/// CORA's 'mse'), cross_entropy of the logits (CORA's 'softmax+log'), or the program's function.
struct Objective {
    enum class Kind { mse, cross_entropy, custom };
    Kind kind = Kind::mse;
    CustomLoss custom = nullptr;
    static Objective mse() { return {}; }
    static Objective cross_entropy() { return {Kind::cross_entropy, nullptr}; }
    static Objective function(CustomLoss f) { return {Kind::custom, std::move(f)}; }
};


// The perturbation and the attack -----------------------------------------------------------------

/// The noise ball of the robust methods: the radius at the end of the trainer's ramp-up, cut to the
/// input space [input_inf, input_sup] ((in) or undefined: [0, 1]).
struct Perturbation {
    double noise = 0.0;
    Tensor input_inf = Tensor(), input_sup = Tensor();
};

/// CORA's projected gradient descent: the steps, the step size, its decay factor at the iterations
/// of decay_at (1-based). Steps 0 leave the random start.
struct Pgd {
    int64_t iterations = 0;
    double stepsize = 0.01; // NOLINT(tolerance): a step size, not a tolerance
    double decay = 1.0;
    std::vector<int64_t> decay_at = {};
};


// The methods -------------------------------------------------------------------------------------

/// The generators of the input zonotopes of set-based training: the box (l_inf), random generators,
/// or the num_init_gens inputs of the largest gradient (sensitivity).
enum class InitGens { l_inf, random, sensitivity };

/// The size of the output set in the loss of set-based training: the sum of the absolute generators
/// (interval) or the Frobenius norm of the generator matrix (f_radius).
enum class VolumeHeuristic { interval, f_radius };

/// The loss of the outputs at the points (CORA's 'point'); also what a robust method does at noise
/// 0.
struct PointOptions {
    Objective objective;
};

/// Set-based training (CORA's 'set'): (1 - tau) loss of the output set's center + tau times its
/// size.
struct SetOptions {
    Objective objective;
    Perturbation perturbation;
    double tau = 0.0;
    VolumeHeuristic volume_heuristic = VolumeHeuristic::f_radius;
    InitGens init_gens = InitGens::l_inf;
    double num_init_gens = std::numeric_limits<double>::infinity();
    double num_approx_err = std::numeric_limits<double>::infinity();
    std::string poly_method = "bounds";            ///< "bounds" or "singh"
    std::string approx_error_order = "sequential"; ///< or "length"
    /// Whether the errors without a generator (num_approx_err) count in the size (CORA's
    /// interval_center); else they are dropped as in CORA's default.
    bool interval_center = false;
    /// CORA's backpropZonotopeBatch as the backward pass (a custom autograd function with the
    /// weights' gradients) instead of autograd's, with CORA's exact_backprop.
    bool custom_backward = false;
    /// CORA's exact_backprop, in either backward pass: through the activations' lines (default,
    /// the best with the F-radius size), or false: the lines held (detached for autograd).
    bool exact_backprop = true;
    uint64_t seed = 1; ///< the random generators
};

/// PGD adversarial training (CORA's 'madry'): the loss at the end of an attack inside the ball.
struct MadryOptions {
    Objective objective;
    Perturbation perturbation;
    Pgd pgd;
    uint64_t seed = 1;
};

/// Interval bound propagation (CORA's 'gowal'): kappa loss + (1 - kappa) loss of the worst case
/// over the interval bounds, kappa ramped from 1 at the start of the noise to this value.
struct GowalOptions {
    Objective objective;
    Perturbation perturbation;
    double kappa = 0.5;
    bool custom_backward = false; ///< CORA's backpropIntervalBatch as the backward pass
};

/// TRADES (CORA's 'trades'): loss + 1 / lambda loss of an attacked output against the clean
/// softmax.
struct TradesOptions {
    Objective objective;
    Perturbation perturbation;
    Pgd pgd;
    double lambda = 0.0; ///< 0: the clean loss only
    uint64_t seed = 1;
};

/// SABR (CORA's 'sabr'): interval bounds of a box of the fraction lambda of the ball around an
/// attack.
struct SabrOptions {
    Objective objective;
    Perturbation perturbation;
    Pgd pgd;
    double lambda = 0.0;
    bool custom_backward = false;
    uint64_t seed = 1;
};

using MethodOptions =
    std::variant<PointOptions, SetOptions, MadryOptions, GowalOptions, TradesOptions, SabrOptions>;

/// The name of the method of the options, as CORA writes it ("point", "set", ...).
std::string method_name(const MethodOptions &options);
/// The options of a method by its name with the defaults (an error for another name).
MethodOptions method_of(const std::string &name);
VolumeHeuristic volume_heuristic_of(const std::string &name);
InitGens init_gens_of(const std::string &name);
/// Objective of CORA's loss name: 'mse', 'softmax+log' (cross-entropy).
Objective objective_of(const std::string &name);

/// Raises CORA's error (CORA:wrongFieldValue, notSupported) for a value out of its range.
void validate(const MethodOptions &options);


// The optimizer and the trainer -------------------------------------------------------------------

/// CORA's nnSGDOptimizer or nnAdamOptimizer, mapped onto torch's SGD and Adam (optimizer.h). The
/// weight decay lambda is torch's coupled L2 weight_decay (also Adam's, not AdamW's decoupled one).
struct OptimizerOptions {
    enum class Kind { sgd, adam };
    Kind kind = Kind::adam;
    double lr = 1e-3;
    double momentum = 0.9;             ///< sgd
    double beta1 = 0.9, beta2 = 0.999; ///< adam
    double epsilon = 1e-8; ///< adam NOLINT(tolerance): the hyperparameter of Adam, not a tolerance
    bool amsgrad = false;  ///< adam
    double lambda = 0.0;   ///< weight decay (L2)

    /// CORA's nnSGDOptimizer(lr, momentum, lambda).
    static OptimizerOptions sgd(double lr = 1e-3, double momentum = 0.9, double lambda = 0.0);
    /// CORA's nnAdamOptimizer(lr, beta1, beta2, epsilon, lambda, amsgrad).
    static OptimizerOptions adam(double lr = 1e-3, double beta1 = 0.9, double beta2 = 0.999,
                                 double epsilon = 1e-8, // NOLINT(tolerance): Adam's hyperparameter
                                 double lambda = 0.0, bool amsgrad = false);
    /// The text of CORA's print.
    std::string print() const;
    void validate() const;
};

/// The training loop of train() and fit(): the optimizer, its schedule, the clipping of the
/// gradient norm, the noise's ramp (0 for warm_up epochs, then linear to full at ramp_up) and the
/// validation. Data are rows, (N, in) and (N, out).
struct TrainOptions {
    OptimizerOptions optim = OptimizerOptions::adam();
    int64_t max_epoch = 10;
    int64_t mini_batch_size = 64;
    bool shuffle = true; ///< a seeded random order every epoch
    double lr_decay = 1.0;
    std::vector<int64_t> lr_decay_epoch = {};
    double grad_threshold = 0.0; ///< clip the L2 norm of all gradients together (0: off)
    int64_t warm_up = 0;
    int64_t ramp_up = 0;
    int64_t val_freq = 50;   ///< validate every val_freq-th iteration (and first, last)
    int64_t print_freq = 50; ///< print every print_freq-th iteration (with a log)
    double early_stop = std::numeric_limits<double>::infinity(); ///< non-decreasing validations
    uint64_t seed = 1;       ///< the shuffling (torch's global seed during the run)
    std::string device = ""; ///< "cpu", "cuda", "cuda:1"; empty: where the network is

    void validate() const;
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
