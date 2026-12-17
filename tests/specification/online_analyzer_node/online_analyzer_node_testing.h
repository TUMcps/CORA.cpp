// online_analyzer_node_testing - a proposition and segments on the line for the node tests

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: helpers of the tests of OnlineAnalyzerNode

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/four_valued.h"
#include "testing.h"

namespace node_test {

inline constexpr cora::specification::FourValued T = cora::specification::FourValued::true_;
inline constexpr cora::specification::FourValued F = cora::specification::FourValued::false_;
inline constexpr cora::specification::FourValued U = cora::specification::FourValued::unknown;
inline constexpr cora::specification::FourValued I = cora::specification::FourValued::inconclusive;

/// The proposition x <= 1 on the line.
inline cora::specification::AtomicProposition below_one() {
    return cora::specification::AtomicProposition(cora::sets::Polytope(
        cora::Tensor::from_data({1}, {1, 1}), cora::Tensor::from_data({1}, {1})));
}

/// The interval [a, b] on the line.
inline cora::sets::Interval seg(double a, double b) {
    return cora::sets::Interval(test::vec({a}), test::vec({b}));
}

} // namespace node_test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
