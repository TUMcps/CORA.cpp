// conform_testing - what the conformance tests of nonlinearSysDT share
//
// The system of the MATLAB reference, its suites and the estimate sets.
//
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

#include "cont_dynamics/nonlinear_sys_dt/matlab_reference_conform.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "testing.h"

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace test::nonlinear_conform {

using namespace cora;

/// The damped pendulum of the reference: f(x, u) = [x1 + 0.1 x2; x2 + 0.1 (-sin(x1) - 0.2 x2 +
/// u)], g(x, u) = [x1; x1 x2], dt 0.1.
inline NonlinearSysDT pendulum() {
    return NonlinearSysDT(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[0] + 0.1 * x[1],
                                     x[1] + 0.1 * (-sin(x[0]) - 0.2 * x[1] + u[0])};
        },
        2, 1, 0.1,
        [](const std::vector<Expr> &x, const std::vector<Expr> &) {
            return std::vector<Expr>{x[0], x[0] * x[1]};
        },
        2);
}

/// The suite of the reference: 2 test cases of 3 realizations and 5 time points.
inline Trajectory suite() {
    namespace ref = matlab_reference_conform;
    return Trajectory(Tensor::from_data(ref::D_suite_u, {2, 5, 1}),
                      Tensor::from_data(ref::D_suite_x0, {2, 1, 1, 2}),
                      Tensor::from_data(ref::D_suite_y, {2, 3, 5, 2}), {}, 0.1);
}

/// A suite of single time points of the reference: N test cases, outputs y (N, 2).
inline Trajectory points(const std::vector<double> &u, const std::vector<double> &x0,
                         const std::vector<double> &y, int64_t N) {
    return Trajectory(Tensor::from_data(u, {N, 1, 1}), Tensor::from_data(x0, {N, 1, 1, 2}),
                      Tensor::from_data(y, {N, 1, 1, 2}), {}, 0.1);
}

/// The estimate of the reference: R0 = zonotope([0 I]), U = zonotope([0 1]).
inline DiscreteProblem estimate() {
    DiscreteProblem P;
    P.initial_set = Zonotope(Tensor::zeros({2}), Tensor::eye(2));
    P.input_set = Zonotope(Tensor::zeros({1}), Tensor::ones({1, 1}));
    return P;
}

} // namespace test::nonlinear_conform

// ---------------------------------------  END OF CODE  ---------------------------------------- //
