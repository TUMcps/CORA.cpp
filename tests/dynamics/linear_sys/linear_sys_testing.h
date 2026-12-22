// linear_sys_testing - what the linear_sys tests share: the reference systems as tensors, the
//
// conversions between host (Eigen) matrices and tensors on the current backend, and the reach
// algorithms by name.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/matlab_reference.h"
#include "dynamics/linear_sys/private/priv_standard_stepper.h"

#include <cstdint>
#include <string>
#include <unsupported/Eigen/MatrixFunctions>
#include <vector>

namespace test::lin {

using matlab_reference::System;

/// The reach algorithms of a linear system, by their names.
inline const std::vector<std::string> kAlgorithms = {"standard", "wrapping_free"};

inline std::string name(const std::string &a) { return a; }

/// The algorithm `a` ("standard" or "wrapping_free") with these options.
inline cora::dynamics::alg::LinearReach algorithm(const std::string &a, double time_step,
                                                  int taylor_terms, int zonotope_order = 50) {
    if (a == "standard") {
        return cora::dynamics::alg::Standard{
            .time_step = time_step, .taylor_terms = taylor_terms, .zonotope_order = zonotope_order};
    }
    return cora::dynamics::alg::WrappingFree{.time_step = time_step, .taylor_terms = taylor_terms};
}

/// The sets of the steps of e^{A dt}, CORA's recurrence: alg::Standard takes them for a batch or a
/// polynomial zonotope, and the steps with sound rounding for one system.
inline cora::dynamics::ReachSet<> matlab_steps(const cora::dynamics::LinearSys &sys,
                                               const cora::dynamics::ReachProblem<> &problem,
                                               const cora::dynamics::alg::Standard &options) {
    cora::dynamics::alg::StandardStepper<cora::sets::Zonotope> steps(sys, problem, options);
    cora::dynamics::ReachSet<> R;
    R.time_step = options.time_step;
    R.time_point.push_back(steps.initial());
    while (auto step = steps.next()) {
        R.time_interval.push_back(*step->time_interval);
        R.time_point.push_back(step->time_point);
    }
    return R;
}

/// The zonotope of MATLAB's exported center and generator columns: the one place they become rows.
inline cora::sets::Zonotope set_of(const System &s) {
    return {cora::Tensor::from_data(s.c, {s.n}),
            cora::Tensor::from_data(s.G, {s.n, s.m}).matrix_transpose()};
}

inline cora::Tensor system_matrix(const System &s) {
    return cora::Tensor::from_data(s.A, {s.n, s.n});
}

inline double support(const cora::sets::Zonotope &Z, const Eigen::VectorXd &d) {
    return Z.support_function(cora::Tensor::from_data({d.data(), d.data() + d.size()}, {d.size()}))
        .data()[0];
}

/// A host matrix as a tensor on the current backend.
inline cora::Tensor tensor_of(const Eigen::MatrixXd &M) {
    const Eigen::Matrix<double, -1, -1, Eigen::RowMajor> rows = M;
    return cora::Tensor::from_data({rows.data(), rows.data() + rows.size()}, {M.rows(), M.cols()});
}

inline Eigen::MatrixXd host_matrix(const std::vector<double> &row_major, Eigen::Index rows,
                                   Eigen::Index cols) {
    return Eigen::Map<const Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>(row_major.data(), rows,
                                                                            cols);
}

inline Eigen::MatrixXd host_of(const cora::Tensor &t) {
    const std::vector<int64_t> s = t.shape();
    const std::vector<double> v = t.data();
    return Eigen::Map<const Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>(v.data(), s[0], s[1]);
}

inline Eigen::MatrixXd oscillator3() {
    Eigen::MatrixXd A(3, 3);
    A << -0.3, 1.0, 0.0, -1.0, -0.2, 0.4, 0.0, -0.5, -0.1;
    return A;
}

} // namespace test::lin

// ---------------------------------------  END OF CODE  ---------------------------------------- //
