// test_linear_arx_isconform - linearARX isconform: the sets of conform hold the suite, and tightly
//
// On CORA's example and the suite of the MATLAB reference: isconform holds with the sets conform
// returns (with a noise set, an input of the current output) and fails with them shrunk by one
// percent; random convex combinations of the realizations (seeded) are conformant too; an
// infinite horizon is refused.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Laura Luetzow
// CORA: contDynamics/@contDynamics/isconform.m
// PROPERTY: contDynamics/@contDynamics/isconform.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/arx_testing.h"
#include "cont_dynamics/linear_arx/matlab_reference_arx_conform.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

namespace ref = matlab_reference_arx_conform;

/// The suite of the reference: one test case of 3 realizations and 6 time points.
Trajectory aux_suite() {
    return Trajectory(Tensor::from_data(ref::E_u, {1, 6, 1}), std::nullopt,
                      Tensor::from_data(ref::E_y, {1, 3, 6, 2}), {}, 0.1);
}

/// The estimate of the reference: R0 the unit box of windows, U = zonotope([0 1]).
ReachProblem<> aux_estimate() {
    ReachProblem<> P;
    P.initial_set = Zonotope(Tensor::zeros({4}), Tensor::eye(4));
    P.input_set = Zonotope(Tensor::zeros({1}), Tensor::ones({1, 1}));
    return P;
}

/// The result is conformant and tight.
void the_result_is_conformant_and_tight(const std::string &b) {
    const LinearARX sys = test::arx::linear();
    ReachProblem<> P = aux_estimate();
    P.noise_set = Zonotope(Tensor::zeros({2}), Tensor::eye(2) * 0.01);
    const ConformResult r = sys.conform(aux_suite(), P, alg::ConformWhite{.constraints = "gen"});
    check(r.feasible && r.sets.noise_set, b + ": V is scaled");
    check(sys.isconform(aux_suite(), r.sets, 1e-7).conform, b + ": conformant");
    // the sets shrunk by one percent lose a measurement
    ReachProblem<> small = r.sets;
    small.initial_set =
        Zonotope(r.sets.initial_set->center(), r.sets.initial_set->generators() * 0.99);
    small.input_set = Zonotope(r.sets.input_set->center(), r.sets.input_set->generators() * 0.99);
    small.noise_set = Zonotope(r.sets.noise_set->center(), r.sets.noise_set->generators() * 0.99);
    check(!sys.isconform(aux_suite(), small, 1e-9).conform, b + ": tight");
}

/// The suite with `extra` more realizations per test case, random convex combinations of its own
/// (their deviations are convex combinations too: inside every convex set that holds the others).
Trajectory aux_with_combinations(const Trajectory &T, int64_t extra) {
    Rng rng(4);
    const Tensor y = *T.y();
    const int64_t S = y.shape()[1];
    std::vector<Tensor> parts{y};
    for (int64_t e = 0; e < extra; ++e) {
        std::vector<double> w(static_cast<std::size_t>(S));
        rng.uniform(w.data(), w.size(), 0.0, 1.0);
        double sum = 0;
        for (const double v : w) {
            sum += v;
        }
        for (double &v : w) {
            v /= sum;
        }
        parts.push_back(y.multiply(Tensor::like(y, w, {1, S, 1, 1})).sum(1, true));
    }
    return Trajectory(T.u(), T.x(), Tensor::concat(parts, 1), {}, T.time_step());
}

/// Combinations stay inside.
void combinations_stay_inside(const std::string &b) {
    const LinearARX sys = test::arx::linear();
    const ConformResult r = sys.conform(aux_suite(), aux_estimate());
    check(sys.isconform(aux_with_combinations(aux_suite(), 4), r.sets, 1e-7).conform,
          b + ": random convex combinations of the realizations are conformant");
}

/// An infinite horizon is refused; the checks off.
void an_infinite_horizon_is_refused(const std::string &b) {
    ReachProblem<> inf = aux_estimate();
    inf.t_final = std::numeric_limits<double>::infinity();
    check(test::raises([&] { test::arx::linear().isconform(aux_suite(), inf); },
                       Error::not_supported),
          b + ": no infinite horizon");
    // with the checks off a valid call is unchanged
    const LinearARX sys = test::arx::linear();
    const ConformResult r = sys.conform(aux_suite(), aux_estimate());
    const bool on = sys.isconform(aux_suite(), r.sets, 1e-7).conform;
    ChecksScope off(false);
    check(sys.isconform(aux_suite(), r.sets, 1e-7).conform == on, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_result_is_conformant_and_tight(b);
        combinations_stay_inside(b);
        an_infinite_horizon_is_refused(b);
    });
    return test::finish("linearARX isconform");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
