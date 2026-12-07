// test_nonlinear_arx_conform - nonlinearARX conform: a linear model has the cost of linearARX
//
// CORA's linear ARX example written as a nonlinearARX, on the suite of the MATLAB reference: the
// costs of "gen" and "half" are those of linearARX's conform with the centers fixed (CORA moves no
// centers for a nonlinear model); random convex combinations of the realizations (seeded) leave
// the cost; a noise set enters; wrong problems are refused.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Laura Luetzow
// CORA: contDynamics/@contDynamics/conform.m
// PROPERTY: contDynamics/@contDynamics/conform.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/arx_testing.h"
#include "cont_dynamics/linear_arx/matlab_reference_arx_conform.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstddef>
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

/// The nonlinear form has the cost.
void the_nonlinear_form_has_the_cost(const std::string &b) {
    // the centers stay for a nonlinear model: the linear cost with cp_lim = 0
    const NonlinearARX nl = test::arx::linear_as_nonlinear();
    const LinearARX lin = test::arx::linear();
    for (const std::string constraints : {"gen", "half"}) {
        const double a =
            nl.conform(aux_suite(), aux_estimate(), alg::ConformWhite{.constraints = constraints})
                .cost.item();
        const double l = lin.conform(aux_suite(), aux_estimate(),
                                     alg::ConformWhite{.constraints = constraints, .cp_lim = 0})
                             .cost.item();
        check(test::close(a, l, 1e-9), b + " " + constraints + ": the cost of linearARX");
    }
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

/// Combinations cost nothing.
void combinations_cost_nothing(const std::string &b) {
    const NonlinearARX nl = test::arx::linear_as_nonlinear();
    const double plain = nl.conform(aux_suite(), aux_estimate()).cost.item();
    const double more =
        nl.conform(aux_with_combinations(aux_suite(), 4), aux_estimate()).cost.item();
    check(test::close(more, plain, 1e-7 * (1 + plain)), b + ": the same cost");
}

/// A noise set enters, wrong problems are refused, the checks off.
void noise_and_refusals(const std::string &b) {
    const NonlinearARX nl = test::arx::linear_as_nonlinear();
    ReachProblem<> P = aux_estimate();
    P.noise_set = Zonotope(Tensor::zeros({2}), Tensor::eye(2) * 0.01);
    const ConformResult r = nl.conform(aux_suite(), P);
    check(r.feasible && r.sets.noise_set, b + ": V is scaled");
    ReachProblem<> Q = aux_estimate();
    Q.initial_set = Zonotope(Tensor::zeros({2}), Tensor::eye(2));
    check(test::raises([&] { nl.conform(aux_suite(), Q); }, Error::dimension_mismatch),
          b + ": R0 is a set of windows");
    // with the checks off a valid call is unchanged
    const double on = nl.conform(aux_suite(), aux_estimate()).cost.item();
    ChecksScope off(false);
    check(test::close(nl.conform(aux_suite(), aux_estimate()).cost.item(), on, 0),
          b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_nonlinear_form_has_the_cost(b);
        combinations_cost_nothing(b);
        noise_and_refusals(b);
    });
    return test::finish("nonlinearARX conform");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
