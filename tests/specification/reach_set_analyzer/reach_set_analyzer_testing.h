// reach_set_analyzer_testing - propositions, sets and branches for the tests of ReachSetAnalyzer

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: helpers of the tests of the reachable-set analyzer

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rsa_test {

/// The halfspace a x <= c in the plane, as a proposition.
inline cora::specification::AtomicProposition halfspace(double a1, double a2, double c) {
    return cora::specification::AtomicProposition(cora::sets::Polytope(
        cora::Tensor::from_data({a1, a2}, {1, 2}), cora::Tensor::from_data({c}, {1})));
}

/// The square [lo, lo + 1]^2.
inline cora::sets::Set square(double lo) {
    return cora::sets::Interval(test::vec({lo, lo}), test::vec({lo + 1, lo + 1}));
}

/// Whether a signal has the cells and values given.
inline bool is(const cora::specification::FiniteSignal<cora::specification::Kleene> &s,
               const std::vector<double> &t, const std::vector<cora::specification::Kleene> &v) {
    return s.time() == t && s.value() == v;
}

/// A branch of squares over uniform steps of 1 from t0, with the given parent.
inline cora::dynamics::ReachSet<cora::sets::Set> branch(const std::vector<double> &lows, double t0,
                                                        int64_t parent) {
    cora::dynamics::ReachSet<cora::sets::Set> R;
    for (std::size_t k = 0; k < lows.size(); ++k) {
        R.time_interval.push_back(square(lows[k]));
        R.time_interval_times.push_back({t0 + static_cast<double>(k), t0 + k + 1.0});
    }
    R.parent = parent;
    return R;
}

} // namespace rsa_test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
