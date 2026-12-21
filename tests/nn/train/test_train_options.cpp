// test_train_options - the options of training are validated as CORA validates them
//
// A value outside CORA's range is the error CORA:wrongFieldValue (or wrongValue) naming it, a
// method or loss of another name is refused, the defaults are CORA's, the optimizers print as
// CORA's print, and train() on a tensor of a backend without autograd (or without libtorch) is

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA:notSupported. This test builds and runs with and without libtorch.
// CORA: nn/@neuralNetwork/train.m
// CORA: nn/optim/nnOptimizer.m:nnOptimizer
// CORA: nn/optim/nnSGDOptimizer.m:nnSGDOptimizer
// CORA: nn/optim/nnAdamOptimizer.m:nnAdamOptimizer
// CORA: nn/optim/nnOptimizer.m:print
// CORA: nn/optim/nnSGDOptimizer.m:print
// CORA: nn/optim/nnAdamOptimizer.m:print

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/options/gowal_options.h"
#include "cora/nn/train/options/madry_options.h"
#include "cora/nn/train/options/method_options.h"
#include "cora/nn/train/options/objective.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "cora/nn/train/options/point_options.h"
#include "cora/nn/train/options/sabr_options.h"
#include "cora/nn/train/options/set_options.h"
#include "cora/nn/train/options/train_options.h"
#include "cora/nn/train/train.h"
#include "testing.h"

#include <limits>

using namespace cora;
using namespace cora::nn;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const auto field = [](auto set) {
        TrainOptions o;
        set(o);
        return raises([&] { o.validate(); }, Error::wrong_field_value);
    };
    TrainOptions defaults;
    check(!raises([&] { defaults.validate(); }, Error::wrong_field_value),
          "the defaults are valid");
    // the defaults of the options
    check(defaults.max_epoch == 10 && defaults.mini_batch_size == 64 && defaults.val_freq == 50 &&
              defaults.print_freq == 50 && defaults.optim.kind == OptimizerOptions::Kind::adam &&
              defaults.optim.lr == 1e-3,
          "CORA's defaults");
    // the objective of the mean squared error has no loss of its own
    check(Objective::mse().custom == nullptr, "mse has no loss of its own");
    // the library says whether it can train: with libtorch only
#ifdef CORACPP_TORCH
    check(can_train(), "this build trains");
#else
    check(!can_train(), "a build without libtorch cannot train");
#endif
    check(field([](TrainOptions &o) { o.max_epoch = 0; }), "max_epoch is a positive integer");
    check(field([](TrainOptions &o) { o.mini_batch_size = 0; }), "mini_batch_size is positive");
    check(field([](TrainOptions &o) { o.lr_decay = -1; }), "lr_decay is nonnegative");
    check(field([](TrainOptions &o) { o.lr_decay_epoch = {0}; }), "lr_decay_epoch is positive");
    check(field([](TrainOptions &o) { o.early_stop = 0; }), "early_stop is positive");
    // a ramp longer than the warm-up is valid, a shorter one is not
    check(field([](TrainOptions &o) {
              o.warm_up = 3;
              o.ramp_up = 1;
          }),
          "warm_up is at most ramp_up");
    check(raises([] { OptimizerOptions::adam(-1.0).validate(); }, Error::wrong_value),
          "lr is nonnegative");
    check(raises([] { OptimizerOptions::sgd(0.1, -0.5).validate(); }, Error::wrong_value),
          "momentum is nonnegative");

    // the options of the set method
    SetOptions set;
    set.perturbation.noise = -1.0;
    check(raises([&] { validate(set); }, Error::wrong_field_value), "noise is nonnegative");
    set.perturbation.noise = 0.1;
    set.tau = 2.0;
    check(raises([&] { validate(set); }, Error::wrong_field_value), "tau is in [0, 1]");
    set.tau = 0.1;
    set.poly_method = "center";
    check(raises([&] { validate(set); }, Error::not_supported),
          "CORA's poly_method 'center' is not ported");
    set.poly_method = "bounds";
    // the options of the other methods
    set.num_approx_err = 2.5;
    check(raises([&] { validate(set); }, Error::wrong_field_value),
          "num_approx_err is an integer or inf");
    // the order of the approximation errors
    set.num_approx_err = 2.0;
    set.approx_error_order = "random";
    check(raises([&] { validate(set); }, Error::not_supported),
          "approx_error_order is 'sequential' or 'length'");
    MadryOptions madry;
    madry.pgd.iterations = -1;
    check(raises([&] { validate(madry); }, Error::wrong_field_value),
          "pgd_iterations is nonnegative");
    // the step size of the attack and its decay
    madry.pgd.iterations = 2;
    madry.pgd.stepsize = -0.1;
    check(raises([&] { validate(madry); }, Error::wrong_field_value),
          "pgd_stepsize is nonnegative");
    madry.pgd.stepsize = 0.1;
    madry.pgd.decay = std::numeric_limits<double>::infinity();
    check(raises([&] { validate(madry); }, Error::wrong_field_value),
          "pgd_stepsize_decay is finite");
    // the bound of the interval method
    GowalOptions gowal;
    gowal.kappa = -1.0;
    check(raises([&] { validate(gowal); }, Error::wrong_field_value), "kappa is nonnegative");
    SabrOptions sabr;
    sabr.lambda = -0.1;
    check(raises([&] { validate(sabr); }, Error::wrong_field_value), "lambda is nonnegative");
    PointOptions custom;
    custom.objective.kind = Objective::Kind::custom;
    check(raises([&] { validate(custom); }, Error::wrong_field_value),
          "a custom objective needs a function");

    // the names of the methods and the error of an unknown one
    check(method_name(MethodOptions(SabrOptions{})) == "sabr" &&
              method_name(method_of("gowal")) == "gowal",
          "the methods' names are CORA's");
    check(raises([] { method_of("mardy"); }, Error::wrong_field_value),
          "an unknown method is refused");
    // the names of the losses, the volume heuristics and the generators' starts
    check(objective_of("softmax+log").kind == Objective::Kind::cross_entropy,
          "softmax+log is the cross-entropy");
    check(raises([] { objective_of("l1"); }, Error::wrong_field_value),
          "an unknown loss is refused");
    check(volume_heuristic_of("f-radius") == VolumeHeuristic::f_radius,
          "the volume heuristics' names");
    check(raises([] { init_gens_of("fgsm1"); }, Error::not_supported),
          "fgsm generators are not ported");
    check(raises([] { volume_heuristic_of("box"); }, Error::wrong_field_value) &&
              raises([] { init_gens_of("gaussian"); }, Error::wrong_field_value),
          "an unknown volume heuristic or generator start is refused");
    check(OptimizerOptions::sgd(0.01, 0.9).print() ==
              "SGDOptimizer, Learning Rate: 1.00e-02, Momentum: 9.00e-01",
          "SGD prints as CORA's print");
    check(OptimizerOptions::adam().print().rfind(
              "AdamOptimizer, Learning Rate: 1.00e-03, Beta1: 9.00e-01", 0) == 0,
          "Adam prints as CORA's print");

    // the Eigen backend has no autograd: a clear error, with or without libtorch
    const BackendScope eigen("eigen");
    const NeuralNetwork nn({{Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor({0.0, 0.0})}});
    const Tensor x = Tensor({{0.1, 0.2}, {0.3, 0.4}}), t = Tensor({{1.0, 0.0}, {0.0, 1.0}});
    check(raises([&] { train(nn, x, t, Tensor(), Tensor()); }, Error::not_supported),
          "train needs the torch backend");
    return test::finish("train options");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
