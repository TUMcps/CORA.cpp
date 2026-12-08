// linear_sys_steps_testing - what the tests of the step operations of linear_sys share: two
//
// small systems with a known solution and the sets that go with them

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace test::steps {


constexpr double kStep = 0.1;
constexpr int kTerms = 10;

/// A = diag(-1, -2): e^{A t} = diag(e^-t, e^-2t), invertible.
inline cora::Tensor diagonal() { return cora::Tensor({{-1.0, 0.0}, {0.0, -2.0}}); }

/// The double integrator A = [0 1; 0 0]: nilpotent, singular, e^{A t} = I + A t.
inline cora::Tensor integrator() { return cora::Tensor({{0.0, 1.0}, {0.0, 0.0}}); }

/// The initial set of the examples: center (1, 2), generators diag(1, 0.5).
inline cora::sets::Zonotope initial_set() {
    return {test::vec({1.0, 2.0}), cora::Tensor({{1.0, 0.0}, {0.0, 0.5}})};
}

/// The point u as a set.
inline cora::sets::Zonotope point(const std::vector<double> &u) {
    return {test::vec(u), cora::Tensor::zeros({0, int64_t(u.size())})};
}

/// The set {0} of the dimension n.
inline cora::sets::Zonotope origin(int64_t n) { return point(std::vector<double>(n, 0.0)); }

/// The support function of Z along d.
inline double support(const cora::sets::Zonotope &Z, const std::vector<double> &d) {
    return test::support(Z, d);
}

/// The state e^{A t} x0 of x' = A x.
inline cora::Tensor flow(const cora::Tensor &A, double t, const cora::Tensor &x0) {
    return (A * t).expm().matmul(x0);
}

} // namespace test::steps

// ---------------------------------------  END OF CODE  ---------------------------------------- //
