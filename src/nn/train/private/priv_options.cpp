// priv_options - the defaults, the names and the validation of the options of training
//
// Every field has its range, a value outside it is the error CORA:wrongFieldValue (or wrongValue)
// naming the field. The names of the enumerations are the strings 'f-radius', 'softmax+log' and
// 'every_epoch', parsed back by the *_of functions.
//
// Syntax:
//           TrainOptions o;
//           o.validate();
//           std::string text = OptimizerOptions::sgd(0.01, 0.9).print();
//
// See also: cora/nn/train/options.h
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/optim/nnOptimizer.m:nnOptimizer
// CORA: nn/optim/nnSGDOptimizer.m:nnSGDOptimizer
// CORA: nn/optim/nnAdamOptimizer.m:nnAdamOptimizer
// CORA: nn/optim/nnOptimizer.m:print
// CORA: nn/optim/nnSGDOptimizer.m:print
// CORA: nn/optim/nnAdamOptimizer.m:print

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/nn/train/options/gowal_options.h"
#include "cora/nn/train/options/madry_options.h"
#include "cora/nn/train/options/method_options.h"
#include "cora/nn/train/options/objective.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "cora/nn/train/options/perturbation.h"
#include "cora/nn/train/options/pgd.h"
#include "cora/nn/train/options/point_options.h"
#include "cora/nn/train/options/sabr_options.h"
#include "cora/nn/train/options/set_options.h"
#include "cora/nn/train/options/trades_options.h"
#include "cora/nn/train/options/train_options.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The error of a field out of its range.
[[noreturn]] void aux_wrong(const std::string &field, const std::string &admissible) {
    CORA_FAIL(Error::wrong_field_value, "options.nn.train." + field + " has to be " + admissible);
}

bool aux_integer(double v) { return std::isfinite(v) && v == std::floor(v); }

void aux_nonnegative(const std::string &field, double v) {
    if (!(v >= 0.0)) {
        aux_wrong(field, "nonnegative");
    }
}

void aux_positive_integer(const std::string &field, int64_t v) {
    if (v < 1) {
        aux_wrong(field, "a positive integer");
    }
}

void aux_positive_integers(const std::string &field, const std::vector<int64_t> &v) {
    for (const int64_t e : v) {
        if (e < 1) {
            aux_wrong(field, "a vector of positive integers");
        }
    }
}

/// A nonnegative integer or infinity.
void aux_count_or_inf(const std::string &field, double v) {
    if (!(v >= 0.0) || (!aux_integer(v) && !std::isinf(v))) {
        aux_wrong(field, "a nonnegative integer or inf");
    }
}

/// The numbers a, b, c, d, e printed by the format.
std::string aux_format(const char *format, double a, double b = 0.0, double c = 0.0, double d = 0.0,
                       double e = 0.0) {
    char buffer[256];
    std::snprintf(buffer, sizeof buffer, format, a, b, c, d, e);
    return buffer;
}


/// The checks that the robust methods share: the noise, the input space, the attack.
void aux_check_perturbation(const Perturbation &p) {
    if (!(p.noise >= 0.0) || !std::isfinite(p.noise)) {
        aux_wrong("noise", "finite and nonnegative");
    }
}

void aux_check_pgd(const Pgd &p) {
    if (p.iterations < 0) {
        aux_wrong("pgd_iterations", "a nonnegative integer");
    }
    if (!(p.stepsize >= 0.0) || !std::isfinite(p.stepsize)) {
        aux_wrong("pgd_stepsize", "finite and nonnegative");
    }
    if (!(p.decay >= 0.0) || !std::isfinite(p.decay)) {
        aux_wrong("pgd_stepsize_decay", "finite and nonnegative");
    }
    aux_positive_integers("pgd_stepsize_decay_iter", p.decay_at);
}

/// A custom objective needs its function.
void aux_check_objective(const Objective &o) {
    if (o.kind == Objective::Kind::custom && !o.custom) {
        CORA_FAIL(Error::wrong_field_value, "options.nn.train.loss 'custom' needs a function");
    }
}

void aux_check_lambda(double lambda) {
    if (!(lambda >= 0.0) || !std::isfinite(lambda)) {
        aux_wrong("lambda", "finite and nonnegative");
    }
}

/// A scalar of the optimizer: nonnegative.
void aux_check_scalar(const char *name, double v) {
    if (!(v >= 0.0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("optim.") + name + " has to be a nonnegative scalar");
    }
}

/// The moment decays of Adam: below 1.
void aux_check_decays(double beta1, double beta2) {
    if (beta1 >= 1.0 || beta2 >= 1.0) {
        CORA_FAIL(Error::wrong_value,
                  "optim: the moment decays beta1 and beta2 have to be below 1");
    }
}

/// The checks of the set method: tau, the generators, the propagation.
void aux_check_set(const SetOptions &o) {
    if (!(o.tau >= 0.0) || o.tau > 1.0) {
        aux_wrong("tau", "in [0, 1]");
    }
    aux_count_or_inf("num_approx_err", o.num_approx_err);
    aux_count_or_inf("num_init_gens", o.num_init_gens);
    if (o.poly_method != "bounds" && o.poly_method != "singh") {
        CORA_FAIL(Error::not_supported,
                  "options.nn.train: poly_method '" + o.poly_method +
                      "' is not supported; use 'bounds' or 'singh' (CORA's 'center' is "
                      "not ported)");
    }
    if (o.approx_error_order != "sequential" && o.approx_error_order != "length") {
        CORA_FAIL(Error::not_supported, "options.nn.train: approx_error_order '" +
                                            o.approx_error_order +
                                            "' is not supported; use 'sequential' or 'length'");
    }
}

/// The bound kappa of the interval method.
void aux_check_gowal(const GowalOptions &o) {
    if (!(o.kappa >= 0.0) || !std::isfinite(o.kappa)) {
        aux_wrong("kappa", "finite and nonnegative");
    }
}

/// The patience of the early stop: a positive integer or inf.
void aux_check_early_stop(double early_stop) {
    if (!(early_stop > 0.0) || (!aux_integer(early_stop) && !std::isinf(early_stop))) {
        aux_wrong("early_stop", "a positive integer or inf");
    }
}

/// The warm-up and ramp-up epochs: nonnegative, the warm-up not after the ramp-up.
void aux_check_warm_up(int64_t warm_up, int64_t ramp_up) {
    if (warm_up < 0 || ramp_up < 0) {
        aux_wrong("warm_up", "a nonnegative integer");
    }
    if (warm_up > ramp_up) {
        CORA_FAIL(Error::wrong_field_value,
                  "options.nn.train.warm_up cannot be greater than options.nn.train.ramp_up");
    }
}

/// The methods by their names, in the order of the variant.
const std::vector<std::pair<std::string, MethodOptions>> &aux_methods() {
    static const std::vector<std::pair<std::string, MethodOptions>> methods{
        {"point", PointOptions{}}, {"set", SetOptions{}},       {"madry", MadryOptions{}},
        {"gowal", GowalOptions{}}, {"trades", TradesOptions{}}, {"sabr", SabrOptions{}}};
    return methods;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The optimizers ----------------------------------------------------------------------------------

OptimizerOptions OptimizerOptions::sgd(double lr, double momentum, double lambda) {
    // 1. the options of SGD
    OptimizerOptions o;
    o.kind = Kind::sgd;
    // 2. the learning rate, the momentum and the weight decay
    o.lr = lr;
    o.momentum = momentum;
    o.lambda = lambda;
    // 3. the options
    return o;
}

OptimizerOptions OptimizerOptions::adam(double lr, double beta1, double beta2, double epsilon,
                                        double lambda, bool amsgrad) {
    // 1. the options of Adam
    OptimizerOptions o;
    o.kind = Kind::adam;
    // 2. the learning rate and the moment decays
    o.lr = lr;
    o.beta1 = beta1;
    o.beta2 = beta2;
    // 3. the stabilizer, the weight decay and the variant
    o.epsilon = epsilon;
    o.lambda = lambda;
    o.amsgrad = amsgrad;
    // 4. the options
    return o;
}

std::string OptimizerOptions::print() const {
    // 1. SGD prints its learning rate and momentum
    if (kind == Kind::sgd) {
        return aux_format("SGDOptimizer, Learning Rate: %.2e, Momentum: %.2e", lr, momentum);
    }
    // 2. Adam prints its learning rate, moment decays, stabilizer and weight decay
    return aux_format("AdamOptimizer, Learning Rate: %.2e, Beta1: %.2e, Beta2: %.2e, Epsilon: "
                      "%.2e, Lambda: %.2e",
                      lr, beta1, beta2, epsilon, lambda);
}

void OptimizerOptions::validate() const {
    // 1. the learning rate, the weight decay and the momentum: scalars >= 0
    aux_check_scalar("lr", lr);
    aux_check_scalar("lambda", lambda);
    aux_check_scalar("momentum", momentum);
    // 2. the moment decays and the stabilizer of Adam: scalars >= 0
    aux_check_scalar("beta1", beta1);
    aux_check_scalar("beta2", beta2);
    aux_check_scalar("epsilon", epsilon);
    // 3. the moment decays below 1
    aux_check_decays(beta1, beta2);
}


// The methods -------------------------------------------------------------------------------------

void validate(const MethodOptions &options) {
    // 1. the checks of the method the options hold
    std::visit(
        [](const auto &o) {
            using T = std::decay_t<decltype(o)>;
            // 1.a the objective, of every method
            aux_check_objective(o.objective);
            // 1.b the noise, of the robust methods
            if constexpr (!std::is_same_v<T, PointOptions>) {
                aux_check_perturbation(o.perturbation);
            }
            // 1.c the set method: tau and the generators
            if constexpr (std::is_same_v<T, SetOptions>) {
                aux_check_set(o);
            }
            // 1.d the interval method: kappa
            if constexpr (std::is_same_v<T, GowalOptions>) {
                aux_check_gowal(o);
            }
            // 1.e the attack of the methods that run one
            if constexpr (std::is_same_v<T, MadryOptions> || std::is_same_v<T, TradesOptions> ||
                          std::is_same_v<T, SabrOptions>) {
                aux_check_pgd(o.pgd);
            }
            // 1.f the weight of the regularizer
            if constexpr (std::is_same_v<T, TradesOptions> || std::is_same_v<T, SabrOptions>) {
                aux_check_lambda(o.lambda);
            }
        },
        options);
}

// the name of a method, by its index
std::string method_name(const MethodOptions &options) {
    // 1. the name at the index of the method
    return aux_methods()[options.index()].first;
}

// the method of a name
MethodOptions method_of(const std::string &name) {
    // 1. the default options of the method of that name
    for (const auto &[entry, method] : aux_methods()) {
        if (entry == name) {
            return method;
        }
    }
    // 2. refused: no method has that name
    CORA_FAIL(Error::wrong_field_value, "options.nn.train.method has to be one of 'point', 'set', "
                                        "'madry', 'gowal', 'trades', 'sabr', got '" +
                                            name + "'");
}
// the trainer's options

VolumeHeuristic volume_heuristic_of(const std::string &name) {
    // 1. the interval heuristic
    if (name == "interval") {
        return VolumeHeuristic::interval;
    }
    // 2. the F-radius heuristic
    if (name == "f-radius") {
        return VolumeHeuristic::f_radius;
    }
    // 3. refused: no other heuristic exists
    CORA_FAIL(Error::wrong_field_value, "options.nn.train.volume_heuristic has to be 'interval' "
                                        "or 'f-radius', got '" +
                                            name + "'");
}

// the starts of the input generators
InitGens init_gens_of(const std::string &name) {
    // 1. the box generators
    if (name == "l_inf") {
        return InitGens::l_inf;
    }
    // 2. random generators
    if (name == "random") {
        return InitGens::random;
    }
    // 3. the generators of the inputs with the largest gradient
    if (name == "sensitivity") {
        return InitGens::sensitivity;
    }
    // 4. refused: the attack starts are not ported
    if (name.rfind("fgsm", 0) == 0) {
        CORA_FAIL(Error::not_supported, "options.nn.train.init_gens '" + name + "' is not ported");
    }
    // 5. refused: no other start exists
    CORA_FAIL(Error::wrong_field_value, "options.nn.train.init_gens has to be 'l_inf', 'random' "
                                        "or 'sensitivity', got '" +
                                            name + "'");
}

Objective objective_of(const std::string &name) {
    // 1. the mean squared error
    if (name == "mse") {
        return Objective::mse();
    }
    // 2. the cross entropy of the softmax of the logits
    if (name == "softmax+log") {
        return Objective::cross_entropy();
    }
    // 3. refused: no other objective is named
    CORA_FAIL(Error::wrong_field_value,
              "options.nn.train.loss has to be 'mse' or 'softmax+log' (or a function), got '" +
                  name + "'");
}


// The trainer -------------------------------------------------------------------------------------

void TrainOptions::validate() const {
    // 1. the optimizer
    optim.validate();
    // 2. the decay of the learning rate and its epochs
    aux_nonnegative("lr_decay", lr_decay);
    aux_positive_integers("lr_decay_epoch", lr_decay_epoch);
    // 3. the number of epochs and the size of a mini batch
    aux_positive_integer("max_epoch", max_epoch);
    aux_positive_integer("mini_batch_size", mini_batch_size);
    // 4. the patience of the early stop
    aux_check_early_stop(early_stop);
    // 5. how often to validate and print, and the gradient's threshold
    aux_positive_integer("val_freq", val_freq);
    aux_positive_integer("print_freq", print_freq);
    aux_nonnegative("grad_threshold", grad_threshold);
    // 6. the warm-up and the ramp-up
    aux_check_warm_up(warm_up, ramp_up);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
