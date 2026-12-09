// options - the options of training: one struct per method, the trainer's, the optimizer's
//
// A training method is a loss over a batch, built from a propagation of the network, with options
// of its own: PointOptions, SetOptions (set-based training), MadryOptions (PGD), GowalOptions
// (interval bound propagation), TradesOptions and SabrOptions, held in the variant MethodOptions.
// The loss is chosen by the Objective (mean squared error, cross-entropy of logits, or a function
// of the program). The noise (the radius of the perturbation) of the robust methods ramps up with
// the trainer's schedule; at noise 0 every method is the point loss. The fields are named as the
// options of MATLAB's train (noise, tau, kappa, lambda, pgd_*); what MATLAB keeps in one struct for
// all methods is split by method here. validate() raises Error::wrong_field_value,
// Error::wrong_value or Error::not_supported for a value out of its range.
//
// Syntax:
//           SetOptions set;
//           set.perturbation.noise = 0.1;
//           set.tau = 0.1;
//           validate(set);
//           TrainOptions train;
//           train.optim = OptimizerOptions::adam(1e-3);
//           train.validate();
//           OptimizerOptions o = OptimizerOptions::sgd(lr, momentum, lambda);
//           OptimizerOptions o = OptimizerOptions::adam(lr, beta1, beta2, epsilon, lambda,
//             amsgrad);
//           MethodOptions m = method_of(name);
//
// Inputs:
//           objective - what a method minimizes on the outputs y at the targets t (B, out):
//             mse (default)   0.5 / B times the sum of (y - t)^2
//             cross_entropy   -1 / B times the sum of t * log_softmax(y), y the logits
//             custom          a function (t, c, G) to a scalar of the program
//           noise - the radius of the perturbation ball at the end of the ramp-up (default 0)
//           input_inf - the lower bound of the input space (in), default 0
//           input_sup - the upper bound of the input space (in), default 1
//           tau - SetOptions: the weight of the volume in (1 - tau) center + tau volume, in [0, 1]
//           kappa - GowalOptions: the weight of the clean loss at the end of the ramp-up (default
//             0.5)
//           lambda - TradesOptions: 1 / lambda weighs the attacked loss, 0 is the clean loss only;
//             SabrOptions: the fraction of the ball that the interval enclosure of the attack
//             covers; OptimizerOptions: the L2 weight decay
//           pgd - the gradient attack: its iterations, step size, decay and the iterations of decay
//           name - the name of a method:
//             "point" "set" "madry" "gowal" "trades" "sabr"
//           lr - the learning rate
//           momentum - the momentum of SGD
//           beta1 - the first moment decay of Adam
//           beta2 - the second moment decay of Adam
//           epsilon - the denominator offset of Adam
//           amsgrad - whether Adam keeps the maximum of its second moments
//
// Outputs:
//           set - the options of set-based training; validate raises for a value out of its range
//           o - the options of the optimizer, kind SGD or Adam
//           m - the options of the method with the defaults, Error::wrong_field_value for another
//             name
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
#include <utility>
#include <variant>
#include <vector>

namespace cora::nn {
// The objective -----------------------------------------------------------------------------------

/// A loss of the targets t, the centers c (B, out) and the generators G (B, q, out) of the output
/// set (undefined for points): a scalar, written with differentiable Tensor operations.
using CustomLoss = std::function<Tensor(const Tensor &t, const Tensor &c, const Tensor &G)>;

/// What a method minimizes on the outputs y at the targets t (rows): mse (half the squared error),
/// cross_entropy of the logits, or the program's function.
struct Objective {
    /// The kind of the objective.
    enum class Kind {
        /// The mean squared error.
        mse,
        /// The cross entropy.
        cross_entropy,
        /// A custom loss function.
        custom,
    };
    /// The kind of the objective.
    Kind kind = Kind::mse;
    /// The custom loss function.
    CustomLoss custom = nullptr;

    /// The objective of the mean squared error.
    static Objective mse() { return {}; }

    /// The objective of the cross entropy.
    static Objective cross_entropy() { return {Kind::cross_entropy, nullptr}; }

    /// The objective of a custom function.
    static Objective function(CustomLoss f) { return {Kind::custom, std::move(f)}; }
};


// The perturbation and the attack -----------------------------------------------------------------

/// The noise ball of the robust methods: the radius at the end of the trainer's ramp-up, cut to the
/// input space [input_inf, input_sup] ((in) or undefined: [0, 1]).
struct Perturbation {
    /// The standard deviation of the noise on the input.
    double noise = 0.0;

    /// The lower bounds of the input.
    Tensor input_inf = Tensor();

    /// The upper bounds of the input.
    Tensor input_sup = Tensor();
};

/// Projected gradient descent: the steps, the step size, its decay factor at the iterations of
/// decay_at (1-based). Steps 0 leave the random start.
struct Pgd {
    /// The number of iterations.
    int64_t iterations = 0;
    /// The step size of the attack.
    // NOLINTNEXTLINE(tolerance): a step size, not a tolerance
    double stepsize = 0.01;
    /// The factor by which the step decays.
    double decay = 1.0;

    /// The iterations at which it decays.
    std::vector<int64_t> decay_at = {};
};


// The methods -------------------------------------------------------------------------------------

/// The generators of the input zonotopes of set-based training: the interval (l_inf), random
/// generators, or the num_init_gens inputs of the largest gradient (sensitivity).
enum class InitGens {
    /// Initial generators along the axes.
    l_inf,
    /// Initial generators chosen at random.
    random,
    /// Initial generators by the sensitivity of the network.
    sensitivity,
};

/// The size of the output set in the loss of set-based training: the sum of the absolute generators
/// (interval) or the Frobenius norm of the generator matrix (f_radius).
enum class VolumeHeuristic {
    /// The volume as the size of the interval.
    interval,
    /// The volume as the Frobenius radius of the generators.
    f_radius,
};

/// The loss of the outputs at the points ('point'); also what a robust method does at noise 0.
struct PointOptions {
    /// The objective of the point-based training.
    Objective objective;
};

/// Set-based training ('set'): (1 - tau) loss of the output set's center + tau times its
/// size.
struct SetOptions {
    /// The objective of the set-based training.
    Objective objective;
    /// The perturbation of the input.
    Perturbation perturbation;
    /// The weight tau of the volume.
    double tau = 0.0;
    /// The heuristic of the volume.
    VolumeHeuristic volume_heuristic = VolumeHeuristic::f_radius;
    /// How the initial generators are chosen.
    InitGens init_gens = InitGens::l_inf;

    /// The number of initial generators.
    double num_init_gens = std::numeric_limits<double>::infinity();

    /// The number of approximation errors that are kept.
    double num_approx_err = std::numeric_limits<double>::infinity();
    std::string poly_method = "bounds";            ///< "bounds" or "singh"
    std::string approx_error_order = "sequential"; ///< or "length"
    /// Whether the errors without a generator (num_approx_err) count in the size
    /// (interval_center); else they are dropped.
    bool interval_center = false;
    /// The backward pass of backprop_zonotope_batch (a custom autograd function with the weights'
    /// gradients) instead of autograd's, with exact_backprop.
    bool custom_backward = false;
    /// Exact backpropagation, in either backward pass: through the activations' lines (default,
    /// the best with the F-radius size), or false: the lines held (detached for autograd).
    bool exact_backprop = true;
    uint64_t seed = 1; ///< the random generators
};

/// PGD adversarial training ('madry'): the loss at the end of an attack inside the ball.
struct MadryOptions {
    /// The objective of the adversarial training.
    Objective objective;
    /// The perturbation of the input.
    Perturbation perturbation;
    /// The options of the gradient attack.
    Pgd pgd;
    /// The seed of the random choices.
    uint64_t seed = 1;
};

/// Interval bound propagation ('gowal'): kappa loss + (1 - kappa) loss of the worst case
/// over the interval bounds, kappa ramped from 1 at the start of the noise to this value.
struct GowalOptions {
    /// The objective of the training with a margin.
    Objective objective;
    /// The perturbation of the input.
    Perturbation perturbation;
    /// The weight kappa between the objectives.
    double kappa = 0.5;
    bool custom_backward = false; ///< backprop_interval_batch as the backward pass
};

/// TRADES ('trades'): loss + 1 / lambda loss of an attacked output against the clean
/// softmax.
struct TradesOptions {
    /// The objective of the mixed training.
    Objective objective;
    /// The perturbation of the input.
    Perturbation perturbation;
    /// The options of the gradient attack.
    Pgd pgd;
    double lambda = 0.0; ///< 0: the clean loss only
    /// The seed of the random choices.
    uint64_t seed = 1;
};

/// SABR ('sabr'): interval bounds of an interval of the fraction lambda of the ball around an
/// attack.
struct SabrOptions {
    /// The objective of the regularized training.
    Objective objective;
    /// The perturbation of the input.
    Perturbation perturbation;
    /// The options of the gradient attack.
    Pgd pgd;
    /// The weight lambda of the regularizer.
    double lambda = 0.0;
    /// Whether the gradient is computed by custom backward passes.
    bool custom_backward = false;
    /// The seed of the random choices.
    uint64_t seed = 1;
};

/// The options of the training methods.
using MethodOptions =
    std::variant<PointOptions, SetOptions, MadryOptions, GowalOptions, TradesOptions, SabrOptions>;

/// The name of the method of the options ("point", "set", ...).
std::string method_name(const MethodOptions &options);
/// The options of a method by its name with the defaults (an error for another name).
MethodOptions method_of(const std::string &name);

/// The volume heuristic of a name.
VolumeHeuristic volume_heuristic_of(const std::string &name);

/// The way of choosing initial generators of a name.
InitGens init_gens_of(const std::string &name);
/// Objective of a loss name: 'mse', 'softmax+log' (cross-entropy).
Objective objective_of(const std::string &name);

/// Raises Error::wrong_field_value or Error::not_supported for a value out of its range.
void validate(const MethodOptions &options);


// The optimizer and the trainer -------------------------------------------------------------------

/// SGD or Adam, mapped onto torch's SGD and Adam (optimizer.h). The
/// weight decay lambda is torch's coupled L2 weight_decay (also Adam's, not AdamW's decoupled one).
struct OptimizerOptions {
    /// The kind of the optimizer.
    enum class Kind {
        /// Stochastic gradient descent.
        sgd,
        /// Adam.
        adam,
    };
    /// The kind of the optimizer.
    Kind kind = Kind::adam;
    /// The learning rate.
    double lr = 1e-3;
    double momentum = 0.9;             ///< sgd
    double beta1 = 0.9, beta2 = 0.999; ///< adam
    double epsilon = 1e-8; ///< adam NOLINT(tolerance): the hyperparameter of Adam, not a tolerance
    bool amsgrad = false;  ///< adam
    double lambda = 0.0;   ///< weight decay (L2)

    /// The options of SGD.
    static OptimizerOptions sgd(double lr = 1e-3, double momentum = 0.9, double lambda = 0.0);
    /// The options of Adam.
    static OptimizerOptions adam(double lr = 1e-3, double beta1 = 0.9, double beta2 = 0.999,
                                 double epsilon = 1e-8, // NOLINT(tolerance): Adam's hyperparameter
                                 double lambda = 0.0, bool amsgrad = false);
    /// The text that describes the optimizer.
    std::string print() const;

    /// Refuses invalid values of the options.
    void validate() const;
};

/// The training loop of train() and fit(): the optimizer, its schedule, the clipping of the
/// gradient norm, the noise's ramp (0 for warm_up epochs, then linear to full at ramp_up) and the
/// validation. Data are rows, (N, in) and (N, out).
struct TrainOptions {
    /// The options of the optimizer.
    OptimizerOptions optim = OptimizerOptions::adam();
    /// The number of epochs.
    int64_t max_epoch = 10;
    /// The size of a mini-batch.
    int64_t mini_batch_size = 64;
    bool shuffle = true; ///< a seeded random order every epoch
    /// The factor by which the learning rate decays.
    double lr_decay = 1.0;

    /// The epochs at which it decays.
    std::vector<int64_t> lr_decay_epoch = {};
    double grad_threshold = 0.0; ///< clip the L2 norm of all gradients together (0: off)
    /// The number of epochs of warm-up.
    int64_t warm_up = 0;
    /// The number of epochs of ramp-up.
    int64_t ramp_up = 0;
    int64_t val_freq = 50;   ///< validate every val_freq-th iteration (and first, last)
    int64_t print_freq = 50; ///< print every print_freq-th iteration (with a log)
    double early_stop = std::numeric_limits<double>::infinity(); ///< non-decreasing validations
    uint64_t seed = 1;       ///< the shuffling (torch's global seed during the run)
    std::string device = ""; ///< "cpu", "cuda", "cuda:1"; empty: where the network is

    /// Refuses invalid values of the options.
    void validate() const;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
