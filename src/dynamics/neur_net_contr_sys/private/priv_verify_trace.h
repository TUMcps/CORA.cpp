// priv_verify_trace - the tests' record of verify's reaches
//
// The record of NeurNetContrSys::verify for its tests: whether each reach verified, in the order
// they run (the reach from the start of a violating run, the whole set, the pieces of the split),
// and the boxes of the pieces. The order is the algorithm's only on one thread
// (VerifySplit::max_threads = 1). Off (nullptr) in production.
//
// Syntax:
//           priv_trace_verify(&trace);
//           priv_trace_verify(nullptr);
//
// See also: verify.cpp

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contDynamics/@neurNetContrSys/verify.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <vector>

namespace cora::dynamics {

/// The record of verify: the verdicts of its reaches and the boxes of its pieces, in order.
struct VerifyTrace {
    /// Whether each reach verified: the confirm, the whole set, the pieces.
    std::vector<bool> verdicts;
    /// The boxes of the pieces of the split.
    std::vector<sets::Interval> pieces;
    /// The dimension each split cuts, in the order they are taken.
    std::vector<int64_t> cuts;
};

/// The tests' hook of verify: from here on into trace (nullptr: none).
void priv_trace_verify(VerifyTrace *trace);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
