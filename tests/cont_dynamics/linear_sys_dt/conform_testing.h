// conform_testing - what the conformance tests of linearSysDT share
//
// CORA's pedestrian model, the suite of the MATLAB reference and the estimate sets of CORA's tests.
//
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

#include "cont_dynamics/linear_sys_dt/matlab_reference_conform.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "testing.h"

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace test::conform {

using namespace cora;

/// CORA's pedestrian model (loadDynamics): the input is [u; v], D adds the noise v to the output.
inline LinearSysDT pedestrian() {
    const double p1 = 1, p2 = 0.01, p3 = 5e-5, p4 = 0.01;
    return LinearSysDT(Tensor({{p1, 0, p2, 0}, {0, p1, 0, p2}, {0, 0, p1, 0}, {0, 0, 0, p1}}),
                       Tensor({{p3, 0, 0, 0}, {0, p3, 0, 0}, {p4, 0, 0, 0}, {0, p4, 0, 0}}),
                       std::nullopt, Tensor({{1.0, 0, 0, 0}, {0, 1.0, 0, 0}}),
                       Tensor({{0, 0, 1.0, 0}, {0, 0, 0, 1.0}}), std::nullopt, std::nullopt,
                       std::nullopt, 0.01);
}

/// The pedestrian suite of the MATLAB reference (2 test cases, 3 realizations, 4 time points).
inline Trajectory pedestrian_suite() {
    namespace ref = matlab_reference_conform;
    return Trajectory(Tensor::from_data(ref::u, {ref::M, ref::K, 2}),
                      Tensor::from_data(ref::x0, {ref::M, 1, 1, 4}),
                      Tensor::from_data(ref::y, {ref::M, ref::S, ref::K, 2}), {}, 0.01);
}

/// The sets of the estimate: unit generators and a diagonal one (CORA's tests).
inline DiscreteProblem estimate(int64_t n, int64_t m) {
    DiscreteProblem P;
    const auto shape = [](int64_t d) {
        return Zonotope(Tensor::zeros({d}),
                        Tensor::concat({Tensor::eye(d), Tensor::ones({1, d})}, 0));
    };
    P.initial_set = shape(n);
    P.input_set = shape(m);
    return P;
}

} // namespace test::conform

// ---------------------------------------  END OF CODE  ---------------------------------------- //
