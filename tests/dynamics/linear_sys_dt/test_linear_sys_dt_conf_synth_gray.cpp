// test_linear_sys_dt_conf_synth_gray - grey-box conformance synthesis of a parameter of A
//
// The test cases come from the system with A(0, 0) = 0.9 (fixed seeds): the synthesis from 0.6
// finds parameters whose cost is at most that of the true ones, the sets of the result conform to
// the data; wrong parameters are refused.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearSysDT/confSynth_gray.m
// PROPERTY: contDynamics/@linearSysDT/confSynth_gray.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/conform.h"
#include "cora/dynamics/dynamics/algorithms/conform_white.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/conf_synth_gray.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A system of confSynth_dyn: the disturbance enters every state, the noise every output.
LinearSysDT aux_system() {
    return LinearSysDT(Tensor({{0.9, 0.1}, {-0.1, 0.9}}), Tensor({{0.0}, {0.1}}),
                       test::vec({0.0, 0.0}), Tensor({{1.0, 0.0}}), Tensor({{0.0}}),
                       test::vec({0.0}), Tensor::eye(2), Tensor({{1.0}}), 0.1);
}

/// The true sets R0, W and V, without an input set.
ReachProblem<> aux_true_sets() {
    ReachProblem<> P;
    P.initial_set = Zonotope(test::vec({0.0, 0.0}), Tensor({{0.05, 0.0}, {0.0, 0.05}}));
    P.disturbance_set = Zonotope(test::vec({0.0, 0.0}), Tensor({{0.02, 0.0}, {0.0, 0.01}}));
    P.noise_set = Zonotope(test::vec({0.0}), Tensor({{0.01}}));
    return P;
}

/// The sets to scale: the same generators shrunk to a tenth.
ReachProblem<> aux_estimate() {
    ReachProblem<> P = aux_true_sets();
    P.initial_set = Zonotope(P.initial_set->center(), P.initial_set->generators() * 0.1);
    P.disturbance_set =
        Zonotope(P.disturbance_set->center(), P.disturbance_set->generators() * 0.1);
    P.noise_set = Zonotope(P.noise_set->center(), P.noise_set->generators() * 0.1);
    return P;
}

/// M test cases of S realizations of K points from the true sets, nominal initial states zero.
Trajectory aux_suite(Rng &rng, int64_t M, int64_t S, int64_t K) {
    const LinearSysDT sys = aux_system();
    const ReachProblem<> P = aux_true_sets();
    const Tensor u =
        Zonotope(test::vec({0.0}), Tensor({{1.0}})).rand_point(M * K, rng).reshape(Shape{M, K, 1});
    const Tensor x0 = Tensor::zeros(Shape{M, 2});
    std::vector<Tensor> ys;
    for (int64_t s = 0; s < S; ++s) {
        // one realization: a point of every set
        const Trajectory T = sys.simulate(
            x0 + P.initial_set->rand_point(M, rng), double(K - 1) * 0.1, u,
            P.disturbance_set->rand_point(M * (K - 1), rng).reshape(Shape{M, K - 1, 2}),
            P.noise_set->rand_point(M * K, rng).reshape(Shape{M, K, 1}));
        ys.push_back(T.y()->squeeze(1));
    }
    return Trajectory(u, x0.reshape(Shape{M, 1, 1, 2}), Tensor::stack(ys, 1), {}, 0.1);
}

/// The system of the parameter p: A(0, 0).
LinearSysDT aux_of(const std::vector<double> &p) {
    return LinearSysDT(Tensor({{p[0], 0.1}, {-0.1, 0.9}}), Tensor({{0.0}, {0.1}}),
                       test::vec({0.0, 0.0}), Tensor({{1.0, 0.0}}), Tensor({{0.0}}),
                       test::vec({0.0}), Tensor::eye(2), Tensor({{1.0}}), 0.1);
}

/// The synthesis costs at most as the true parameter does, and its sets conform.
void synthesis() {
    Rng rng(21);
    const Trajectory suite = aux_suite(rng, 4, 3, 6);
    const alg::Conform alg = alg::ConformWhite{.constraints = "half"};
    const ConformResult truth = aux_system().conform(suite, aux_estimate(), alg);
    const ConfSynthGray r =
        conf_synth_gray(aux_of, suite, aux_estimate(), {{0.6}, {0}, {0.5}, {1.2}}, alg);
    check(r.result.feasible && r.result.cost.item() <= truth.cost.item() * (1 + 1e-2),
          "the cost is at most that of the true parameter");
    check(r.p[0] >= 0.5 && r.p[0] <= 1.2 && r.evaluations > 1, "a parameter in its bounds");
    check(r.sys.isconform(suite, r.result.sets, 1e-7).conform, "the sets conform");
    const ConfSynthGray once =
        conf_synth_gray(aux_of, suite, aux_estimate(), {{0.6}, {0}, {0.5}, {1.2}, 1}, alg);
    check(once.evaluations == 1 && once.p[0] == 0.6, "one evaluation is the start");
}

/// Wrong parameters are refused.
void refusals() {
    Rng rng(22);
    const Trajectory suite = aux_suite(rng, 2, 1, 4);
    {
        ChecksScope off(false);
        check(conf_synth_gray(aux_of, suite, aux_estimate(), {{0.6}, {0}, {0.5}, {1.2}, 1})
                      .evaluations == 1,
              "the checks off");
    }
    const auto raises = [&](const GrayParameters &p) {
        return test::raises([&] { (void)conf_synth_gray(aux_of, suite, aux_estimate(), p); },
                            Error::wrong_value);
    };
    check(raises({{0.6}, {0}, {0.5}, {INFINITY}}), "an infinite bound");
    check(raises({{0.6}, {1}, {0.5}, {1.2}}), "a free position outside p0");
    check(raises({{0.1}, {0}, {0.5}, {1.2}}), "a start outside the bounds");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    synthesis();
    refusals();
    return test::finish("linearSysDT confSynth_gray");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
