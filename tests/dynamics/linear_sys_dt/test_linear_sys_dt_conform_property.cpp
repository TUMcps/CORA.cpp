// test_linear_sys_dt_conform_property - conform on random measurements
//
// Whatever was measured, the conformant sets of conform hold it, with the constraints on the
// generators and on the halfspaces; measurements far off the others are the ones left out when
// outliers are asked for.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Laura Luetzow
// CORA: contDynamics/@contDynamics/private/priv_conform_white.m
// CORA: contDynamics/@contDynamics/private/priv_conform_whiteCon.m
// CORA: contDynamics/@contDynamics/private/priv_conform_iterOD.m
// PROPERTY: contDynamics/@contDynamics/private/priv_conform_white.m
// PROPERTY: contDynamics/@contDynamics/private/priv_conform_whiteCon.m
// PROPERTY: contDynamics/@contDynamics/private/priv_conform_iterOD.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys_dt/conform_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vector = std::vector<double>;

/// M cases of S runs over K steps of the pedestrian from random starts and inputs, with random
/// measurements; the cases in `far` are measured 20 off.
Trajectory aux_suite(Rng &rng, int64_t M, int64_t S, int64_t K, const std::vector<int64_t> &far) {
    const Vector u = rng.uniform(std::size_t(M * K * 2), -0.1, 0.1),
                 x0 = rng.uniform(std::size_t(M * 4), -0.1, 0.1);
    Vector y = rng.uniform(std::size_t(M * S * K * 2), -0.2, 0.2);
    for (const int64_t m : far) {
        for (int64_t i = 0; i < S * K * 2; ++i) {
            y[std::size_t(m * S * K * 2 + i)] += 20.0;
        }
    }
    return Trajectory(Tensor::from_data(u, {M, K, 2}), Tensor::from_data(x0, {M, 1, 1, 4}),
                      Tensor::from_data(y, {M, S, K, 2}), {}, 0.01);
}

/// The conformant sets hold every measurement.
void conformant_sets_hold_the_measurements() {
    const LinearSysDT sys = test::conform::pedestrian();
    Rng rng(95);
    for (int t = 0; t < 4; ++t) {
        const Trajectory suite = aux_suite(rng, 3 + t, 1 + t % 3, 2 + t % 3, {});
        for (const std::string constraints : {"gen", "half"}) {
            const ReachProblem<> estimate = test::conform::estimate(4, 4);
            const ConformResult r =
                sys.conform(suite, estimate, alg::ConformWhite{.constraints = constraints});
            check(r.feasible && r.cost.item() > 0, constraints + ": a solution");
            check(sys.isconform(suite, r.sets, 1e-7).conform,
                  constraints + ": the sets hold the measurements");
            check(!sys.isconform(suite, estimate, 1e-7).conform || r.cost.item() < 1e3,
                  constraints + ": a bounded cost");
        }
    }
}

/// The two cases measured far off are the outliers, the others stay inside.
void the_far_cases_are_the_outliers() {
    const LinearSysDT sys = test::conform::pedestrian();
    Rng rng(96);
    ReachProblem<> estimate;
    estimate.initial_set = Zonotope(Tensor::zeros({4}), Tensor::eye(4));
    estimate.input_set = Zonotope(Tensor::zeros({4}), Tensor::eye(4));
    for (int t = 0; t < 4; ++t) {
        const int64_t first = t, second = 5 + 2 * t;
        const Trajectory suite = aux_suite(rng, 12, 1, 1, {first, second});
        for (const std::string method : {"rmse", "greedy", "search"}) {
            const ConformResult r =
                sys.conform(suite, estimate,
                            alg::ConformWhite{
                                .constraints = "gen", .num_outliers = 2, .outlier_method = method});
            // the outliers are the two far cases, in this order
            check(r.outliers == std::vector<int64_t>({first, second}),
                  method + ": the far cases are left out");
            const Vector inside = sys.isconform(suite, r.sets, 1e-7).inside.data();
            bool others = true;
            for (int64_t m = 0; m < 12; ++m) {
                const bool far = m == first || m == second;
                others = others && (far == !(inside[std::size_t(m)] > 0));
            }
            check(others, method + ": exactly the others are inside");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    conformant_sets_hold_the_measurements();
    the_far_cases_are_the_outliers();
    return test::finish("linearSysDT conform property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
