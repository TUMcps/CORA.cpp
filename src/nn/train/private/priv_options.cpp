// priv_options - the defaults, the names and the validation of the options of training
//
// CORA's validateNNoptions for options.nn.train: every field has its range, a value outside it is
// the error CORA:wrongFieldValue (or wrongValue) naming the field. The names of the enumerations
// are CORA's strings ('f-radius', 'softmax+log', 'every_epoch'), parsed back by the *_of functions.
// The optimizers print as CORA's print does.
//
// Syntax:
//           TrainOptions o;   o.validate();   OptimizerOptions::sgd(0.01, 0.9).print();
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
#include "cora/nn/train/options.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The error of a field out of its range, as validateNNoptions's aux_checkField* raise it.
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

} // namespace


// ===========================================  MAIN  =========================================== //

// The optimizers ----------------------------------------------------------------------------------

OptimizerOptions OptimizerOptions::sgd(double lr, double momentum, double lambda) {
    OptimizerOptions o;
    o.kind = Kind::sgd;
    o.lr = lr;
    o.momentum = momentum;
    o.lambda = lambda;
    return o;
}

OptimizerOptions OptimizerOptions::adam(double lr, double beta1, double beta2, double epsilon,
                                        double lambda, bool amsgrad) {
    // the fields of the options, with CORA's defaults
    OptimizerOptions o;
    o.kind = Kind::adam;
    o.lr = lr;
    o.beta1 = beta1;
    o.beta2 = beta2;
    o.epsilon = epsilon;
    o.lambda = lambda;
    o.amsgrad = amsgrad;
    return o;
}

std::string OptimizerOptions::print() const {
    if (kind == Kind::sgd) {
        return aux_format("SGDOptimizer, Learning Rate: %.2e, Momentum: %.2e", lr, momentum);
    }
    return aux_format("AdamOptimizer, Learning Rate: %.2e, Beta1: %.2e, Beta2: %.2e, Epsilon: "
                      "%.2e, Lambda: %.2e",
                      lr, beta1, beta2, epsilon, lambda);
}

void OptimizerOptions::validate() const {
    // the constructors of nnOptimizer, nnSGDOptimizer and nnAdamOptimizer: scalars >= 0
    const auto check = [](const char *name, double v) {
        if (!(v >= 0.0)) {
            CORA_FAIL(Error::wrong_value,
                      std::string("optim.") + name + " has to be a nonnegative scalar");
        }
    };
    check("lr", lr);
    check("lambda", lambda);
    check("momentum", momentum);
    check("beta1", beta1);
    check("beta2", beta2);
    check("epsilon", epsilon);
    if (beta1 >= 1.0 || beta2 >= 1.0) {
        CORA_FAIL(Error::wrong_value,
                  "optim: the moment decays beta1 and beta2 have to be below 1");
    }
}


// The methods -------------------------------------------------------------------------------------

void validate(const MethodOptions &options) {
    std::visit(
        [](const auto &o) {
            using T = std::decay_t<decltype(o)>;
            aux_check_objective(o.objective);
            if constexpr (!std::is_same_v<T, PointOptions>) {
                aux_check_perturbation(o.perturbation);
            }
            if constexpr (std::is_same_v<T, SetOptions>) {
                if (!(o.tau >= 0.0) || o.tau > 1.0) {
                    aux_wrong("tau", "in [0, 1]");
                }
                aux_count_or_inf("num_approx_err", o.num_approx_err);
                // the generators of the set methods
                aux_count_or_inf("num_init_gens", o.num_init_gens);
                if (o.poly_method != "bounds" && o.poly_method != "singh") {
                    CORA_FAIL(Error::not_supported,
                              "options.nn.train: poly_method '" + o.poly_method +
                                  "' is not supported; use 'bounds' or 'singh' (CORA's 'center' is "
                                  "not ported)");
                }
                if (o.approx_error_order != "sequential" && o.approx_error_order != "length") {
                    CORA_FAIL(Error::not_supported,
                              "options.nn.train: approx_error_order '" + o.approx_error_order +
                                  "' is not supported; use 'sequential' or 'length'");
                }
            }
            // the bound of the interval method
            if constexpr (std::is_same_v<T, GowalOptions>) {
                if (!(o.kappa >= 0.0) || !std::isfinite(o.kappa)) {
                    aux_wrong("kappa", "finite and nonnegative");
                }
            }
            if constexpr (std::is_same_v<T, MadryOptions> || std::is_same_v<T, TradesOptions> ||
                          std::is_same_v<T, SabrOptions>) {
                aux_check_pgd(o.pgd);
            }
            if constexpr (std::is_same_v<T, TradesOptions> || std::is_same_v<T, SabrOptions>) {
                aux_check_lambda(o.lambda);
            }
        },
        options);
}

// the name of a method, by its index
std::string method_name(const MethodOptions &options) {
    static const char *names[] = {"point", "set", "madry", "gowal", "trades", "sabr"};
    return names[options.index()];
}

// the method of a name
MethodOptions method_of(const std::string &name) {
    if (name == "point") {
        return PointOptions{};
    }
    if (name == "set") {
        return SetOptions{};
    }
    if (name == "madry") {
        return MadryOptions{};
    }
    if (name == "gowal") {
        return GowalOptions{};
    }
    if (name == "trades") {
        return TradesOptions{};
    }
    if (name == "sabr") {
        return SabrOptions{};
    }
    CORA_FAIL(Error::wrong_field_value, "options.nn.train.method has to be one of 'point', 'set', "
                                        "'madry', 'gowal', 'trades', 'sabr', got '" +
                                            name + "'");
}
// the trainer's options

VolumeHeuristic volume_heuristic_of(const std::string &name) {
    if (name == "interval") {
        return VolumeHeuristic::interval;
    }
    if (name == "f-radius") {
        return VolumeHeuristic::f_radius;
    }
    CORA_FAIL(Error::wrong_field_value, "options.nn.train.volume_heuristic has to be 'interval' "
                                        "or 'f-radius', got '" +
                                            name + "'");
}

// the starts of the input generators
InitGens init_gens_of(const std::string &name) {
    if (name == "l_inf") {
        return InitGens::l_inf;
    }
    if (name == "random") {
        return InitGens::random;
    }
    if (name == "sensitivity") {
        return InitGens::sensitivity;
    }
    if (name.rfind("fgsm", 0) == 0) {
        CORA_FAIL(Error::not_supported, "options.nn.train.init_gens '" + name + "' is not ported");
    }
    CORA_FAIL(Error::wrong_field_value, "options.nn.train.init_gens has to be 'l_inf', 'random' "
                                        "or 'sensitivity', got '" +
                                            name + "'");
}

Objective objective_of(const std::string &name) {
    if (name == "mse") {
        return Objective::mse();
    }
    if (name == "softmax+log") {
        return Objective::cross_entropy();
    }
    CORA_FAIL(Error::wrong_field_value,
              "options.nn.train.loss has to be 'mse' or 'softmax+log' (or a function), got '" +
                  name + "'");
}


// The trainer -------------------------------------------------------------------------------------

void TrainOptions::validate() const {
    optim.validate();
    aux_nonnegative("lr_decay", lr_decay);
    aux_positive_integers("lr_decay_epoch", lr_decay_epoch);
    aux_positive_integer("max_epoch", max_epoch);
    aux_positive_integer("mini_batch_size", mini_batch_size);
    if (!(early_stop > 0.0) || (!aux_integer(early_stop) && !std::isinf(early_stop))) {
        aux_wrong("early_stop", "a positive integer or inf");
    }
    aux_positive_integer("val_freq", val_freq);
    aux_positive_integer("print_freq", print_freq);
    aux_nonnegative("grad_threshold", grad_threshold);
    if (warm_up < 0 || ramp_up < 0) {
        aux_wrong("warm_up", "a nonnegative integer");
    }
    if (warm_up > ramp_up) {
        CORA_FAIL(Error::wrong_field_value,
                  "options.nn.train.warm_up cannot be greater than options.nn.train.ramp_up");
    }
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
