// support_vector_testing - checks of the farthest point of a set, for the test of each class
//
// Syntax:
//           test::check_support_vector(S, d, x, what);
//
// See also: ContSet::support_vector

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: shared by the tests of support_vector

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "testing.h"

#include <string>
#include <vector>

namespace test {

/// The point of S along d is x, its value is the one of the support function bit for bit, and the
/// least value along -d has the same point.
inline void check_support_vector(const cora::sets::ContSet &S, const std::vector<double> &d,
                                 const std::vector<double> &x, const std::string &what) {
    const cora::Tensor direction = vec(d);
    const cora::sets::SupportVector best = S.support_vector(direction);
    check(close(best.x, x, 1e-9), what + ": the point");
    check(best.value.data() == S.support_function(direction).data(), what + ": the value");
    double along = 0.0;
    for (std::size_t i = 0; i < d.size(); ++i) {
        along += d[i] * x[i];
    }
    check(close(best.value.item(), along, 1e-9), what + ": attained");
    check(close(S.support_vector(-direction, "lower").x, x, 1e-9), what + ": lower");
}

/// An empty set has no point.
inline void check_no_point(const cora::sets::ContSet &S, const std::string &what) {
    const cora::sets::SupportVector best = S.support_vector(vec({1.0, 0.0}));
    check(best.x.numel() == 2 && best.x.isnan().min().item() != 0.0, what + ": empty");
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
