// test_linear_arx_conform - linearARX conform: MATLAB CORA and properties
//
// On CORA's example and a suite of the reference: the cost and the factors of "gen" and "half"
// agree with MATLAB CORA; random convex combinations of the realizations (seeded) leave the cost;
// wrong problems are refused, the checks off change nothing.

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
#include <optional>
#include <string>
#include <tuple>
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

/// Matches matlab cora.
void matches_matlab_cora(const std::string &b) {
    const LinearARX sys = test::arx::linear();
    for (const auto &[constraints, fval, p] :
         {std::tuple{"gen", ref::E_gen_fval, ref::E_gen_p},
          std::tuple{"half", ref::E_half_fval, ref::E_half_p}}) {
        const ConformResult r =
            sys.conform(aux_suite(), aux_estimate(), alg::ConformWhite{.constraints = constraints});
        check(test::close(r.cost.item(), fval, 1e-6),
              b + " " + constraints + ": the cost, " + std::to_string(r.cost.item()));
        const std::vector<double> alpha(p.begin(), p.begin() + 5);
        check(test::close(r.scaling, alpha, 1e-6), b + " " + constraints + ": the factors");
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
    const LinearARX sys = test::arx::linear();
    for (const std::string constraints : {"gen", "half"}) {
        const alg::ConformWhite a{.constraints = constraints};
        const double plain = sys.conform(aux_suite(), aux_estimate(), a).cost.item();
        const double more =
            sys.conform(aux_with_combinations(aux_suite(), 4), aux_estimate(), a).cost.item();
        check(test::close(more, plain, 1e-7 * (1 + plain)), b + " " + constraints + ": same cost");
    }
}

/// Wrong problems are refused.
void wrong_problems_are_refused(const std::string &b) {
    const LinearARX sys = test::arx::linear();
    ReachProblem<> P = aux_estimate();
    P.disturbance_set = Zonotope(Tensor::zeros({4}), Tensor::eye(4));
    check(test::raises([&] { sys.conform(aux_suite(), P); }, Error::not_supported),
          b + ": no disturbance");
    ReachProblem<> Q = aux_estimate();
    Q.initial_set = Zonotope(Tensor::zeros({2}), Tensor::eye(2));
    check(test::raises([&] { sys.conform(aux_suite(), Q); }, Error::dimension_mismatch),
          b + ": R0 is a set of windows");
    const double on = sys.conform(aux_suite(), aux_estimate()).cost.item();
    ChecksScope off(false);
    check(test::close(sys.conform(aux_suite(), aux_estimate()).cost.item(), on, 0),
          b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        matches_matlab_cora(b);
        combinations_cost_nothing(b);
        wrong_problems_are_refused(b);
    });
    return test::finish("linearARX conform");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
