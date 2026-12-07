// conform_testing - what the conformance tests of nonlinearSysDT share
//
// The system of the MATLAB reference, its suites and the estimate sets.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys_dt/matlab_reference_conform.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <vector>

namespace test::nonlinear_conform {


/// The damped pendulum of the reference: f(x, u) = [x1 + 0.1 x2; x2 + 0.1 (-sin(x1) - 0.2 x2 +
/// u)], g(x, u) = [x1; x1 x2], dt 0.1.
inline cora::dynamics::NonlinearSysDT pendulum() {
    return cora::dynamics::NonlinearSysDT(
        [](const std::vector<cora::tensor::Expr> &x, const std::vector<cora::tensor::Expr> &u) {
            return std::vector<cora::tensor::Expr>{x[0] + 0.1 * x[1],
                                                   x[1] + 0.1 * (-sin(x[0]) - 0.2 * x[1] + u[0])};
        },
        2, 1, 0.1,
        [](const std::vector<cora::tensor::Expr> &x, const std::vector<cora::tensor::Expr> &) {
            return std::vector<cora::tensor::Expr>{x[0], x[0] * x[1]};
        },
        2);
}

/// The suite of the reference: 2 test cases of 3 realizations and 5 time points.
inline cora::dynamics::Trajectory suite() {
    namespace ref = matlab_reference_conform;
    return cora::dynamics::Trajectory(cora::Tensor::from_data(ref::D_suite_u, {2, 5, 1}),
                                      cora::Tensor::from_data(ref::D_suite_x0, {2, 1, 1, 2}),
                                      cora::Tensor::from_data(ref::D_suite_y, {2, 3, 5, 2}), {},
                                      0.1);
}

/// A suite of single time points of the reference: N test cases, outputs y (N, 2).
inline cora::dynamics::Trajectory points(const std::vector<double> &u,
                                         const std::vector<double> &x0,
                                         const std::vector<double> &y, int64_t N) {
    return cora::dynamics::Trajectory(cora::Tensor::from_data(u, {N, 1, 1}),
                                      cora::Tensor::from_data(x0, {N, 1, 1, 2}),
                                      cora::Tensor::from_data(y, {N, 1, 1, 2}), {}, 0.1);
}

/// The estimate of the reference: R0 = zonotope([0 I]), U = zonotope([0 1]).
inline cora::dynamics::ReachProblem<> estimate() {
    cora::dynamics::ReachProblem<> P;
    P.initial_set = cora::sets::Zonotope(cora::Tensor::zeros({2}), cora::Tensor::eye(2));
    P.input_set = cora::sets::Zonotope(cora::Tensor::zeros({1}), cora::Tensor::ones({1, 1}));
    return P;
}

} // namespace test::nonlinear_conform

// ---------------------------------------  END OF CODE  ---------------------------------------- //
