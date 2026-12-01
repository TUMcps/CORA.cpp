// arx_testing - what the ARX tests share: CORA's example models and the inputs of the MATLAB runs
//
// CORA's linear example, the same model written as a nonlinear one (CORA's
// test_nonlinearARX_computeGO), CORA's nonlinear example and the signals MATLAB ran them with.
//
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

#include "cont_dynamics/linear_arx/matlab_reference_arx.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "testing.h"

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace test::arx {

using namespace cora;

/// CORA's example: A_bar = {[-0.4 0.6; 0.6 -0.4]; [0.1 0; 0.2 -0.5]}, B_bar = {0; [0.3; -0.7];
/// [0.1; 0]}, dt = 0.1.
inline LinearARX linear() {
    return LinearARX(Tensor::from_data({-0.4, 0.6, 0.6, -0.4, 0.1, 0.0, 0.2, -0.5}, {2, 2, 2}),
                     Tensor::from_data({0.0, 0.0, 0.3, -0.7, 0.1, 0.0}, {3, 2, 1}), 0.1);
}

/// The inputs of the MATLAB run of the linear example (10, 1).
inline Tensor linear_inputs() {
    return Tensor::from_data({0.3, -0.2, 0.5, 0.1, -0.4, 0.2, 0.0, 0.6, -0.1, 0.25}, {10, 1});
}

/// The linear example as a nonlinear ARX model, the window and the inputs oldest first.
inline NonlinearARX linear_as_nonlinear() {
    return NonlinearARX(
        [](const std::vector<Expr> &y, const std::vector<Expr> &u) {
            return std::vector<Expr>{
                -0.4 * y[2] + 0.6 * y[3] + 0.1 * y[0] + 0.3 * u[1] + 0.1 * u[0],
                0.6 * y[2] - 0.4 * y[3] + 0.2 * y[0] - 0.5 * y[1] - 0.7 * u[1]};
        },
        2, 1, 2, 0.1);
}

/// CORA's nonlinear example: y(k) = (y1(k-2) + u1(k-2) - y2(k-2), y3(k-2) + u2(k-2) cos y1(k-2),
/// y2(k-1) + u2(k-1) sin y1(k-2)), dt = 0.25.
inline NonlinearARX nonlinear() {
    return NonlinearARX(
        [](const std::vector<Expr> &y, const std::vector<Expr> &u) {
            return std::vector<Expr>{y[0] + u[0] - y[1], y[2] + u[1] * cos(y[0]),
                                     y[4] + u[3] * sin(y[0])};
        },
        3, 2, 2, 0.25);
}

/// The first outputs (2, 3) and the inputs (6, 2) of the MATLAB run of the nonlinear example.
inline Tensor nonlinear_y0() { return Tensor({{1.0, -1.0, 0.3}, {0.5, 2.0, -0.7}}); }
inline Tensor nonlinear_inputs() {
    return Tensor({{0.2, 0.5}, {-0.1, 0.3}, {0.4, -0.2}, {0.0, 0.1}, {-0.3, 0.6}, {0.1, -0.4}});
}

} // namespace test::arx

// ---------------------------------------  END OF CODE  ---------------------------------------- //
