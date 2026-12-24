// cloud_testing - what the tests of priv_contains_points share: clouds against the exact flags
//
// Syntax:
//           int open = test::check_cloud(C, points, "random");
//           Tensor X = test::cloud_near(rng, C, count);
//
// Sets:
//           cloud_near: random points, two of three moved along one coordinate onto a random row of
//           the constraints, up to the rounding: some on it, some a few units beside it
//
// See also: testing.h, polytope_testing.h

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace test {

/// The inequalities A x <= b alone.
inline cora::sets::Polytope::Constraints halfspaces(const cora::Tensor &A, const cora::Tensor &b) {
    return {A, b, A.zeros_like({0, A.size(1)}), A.zeros_like({0})};
}

/// A random matrix with standard normal entries, on the current backend.
inline cora::Tensor normal(cora::Rng &rng, int64_t rows, int64_t cols) {
    std::vector<double> x(std::size_t(rows * cols));
    rng.normal(x.data(), x.size(), 1.0);
    return cora::Tensor::from_data(x, {rows, cols});
}

/// Checks the flags and the states of the points against the exact flags, and where the flags are;
/// the number of open points.
inline int check_cloud(const cora::sets::Polytope::Constraints &C, const cora::Tensor &points,
                       const std::string &what) {
    const std::string where = what + " on " + points.device() + " " + points.backend_name();
    const std::vector<double> exact = cora::sets::priv_contains_exact(
        cora::sets::priv_host_h(C), cora::sets::priv_host_points(points));
    const cora::Tensor flags = cora::sets::priv_contains_points(C, points);
    check(flags.data() == exact, where + ": the exact flags");
    check(flags.shape() == cora::Shape{points.size(0)} && flags.dtype() == points.dtype() &&
              flags.device_id() == points.device_id() &&
              flags.backend_name() == std::string(points.backend_name()) && !flags.requires_grad(),
          where + ": one flag per point, beside the points");
    const std::vector<double> states = cora::sets::priv_point_states(C, points).data();
    int open = 0;
    for (std::size_t k = 0; k < states.size(); ++k) {
        open += states[k] == 2.0 ? 1 : 0;
        check(states[k] == 2.0 || states[k] == exact[k], where + ": a wrong proof");
    }
    return open;
}

/// Random points (count, n), two of three moved onto a row of A x <= b up to the rounding.
inline cora::Tensor cloud_near(cora::Rng &rng, const cora::sets::Polytope::Constraints &C,
                               int64_t count) {
    const cora::sets::HostH H = cora::sets::priv_host_h(C);
    cora::sets::Rows X = cora::sets::priv_host_points(normal(rng, count, H.n) * 0.1);
    for (std::size_t k = 0; k < X.size(); ++k) {
        const std::size_t i = k % H.b.size(), j = k % std::size_t(H.n);
        if (k % 3 != 0 && H.A[i][j] != 0) {
            X[k][j] += (H.b[i] - cora::sets::priv_dot(H.A[i], X[k])) / H.A[i][j];
        }
    }
    return cora::sets::priv_points_tensor(C.A, H.n, X);
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
