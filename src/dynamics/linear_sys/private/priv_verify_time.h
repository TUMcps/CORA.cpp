// priv_verify_time - times where a specification is not yet verified
//
// A sorted sequence of disjoint [lower, upper] pairs from which verified times are removed: in
// doubles, where remainders of the size of the rounding errors are dropped, or exactly, on exact
// times or on the cells of a grid.
//
// Syntax:
//           VerifyTime T({{0, 2}});
//           T.setdiff(t0, t1);
//           priv_verify_setdiff(U, t0, t1);
//
// Inputs:
//           t0 - start of the verified time
//           t1 - end of the verified time
//           U - exact pairs
//
// Outputs:
//           T - the pairs that remain, in its field bounds
//           U - the pairs that remain, nothing dropped
//
// See also: priv_verify_ra_support_function, priv_verify_ra_zonotope

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/global/verify_time

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/exact_time.h"

#include <array>
#include <utility>
#include <vector>

namespace cora::dynamics {

/// The unverified times in doubles.
class VerifyTime {
  public:
    using Bounds = std::vector<std::array<double, 2>>;

    /// The pairs, sorted and disjoint.
    Bounds bounds;

    VerifyTime() = default;
    explicit VerifyTime(Bounds b) : bounds(std::move(b)) {}

    /// Removes [t0, t1] from the intervals and drops the remainders shorter than 1e-14.
    void setdiff(double t0, double t1);
};

/// Exact unverified times: sorted, disjoint [lower, upper] pairs.
using ExactIntervals = std::vector<std::array<ExactTime, 2>>;

/// The removal of the times [t0, t1] from the pairs, nothing dropped: a pair outside of [t0, t1]
/// stays, any other keeps its parts before t0 and after t1.
template <class Time>
void priv_verify_setdiff(std::vector<std::array<Time, 2>> &U, const Time &t0, const Time &t1) {
    std::vector<std::array<Time, 2>> kept;
    for (const std::array<Time, 2> &iv : U) {
        if (t1 <= iv[0] || iv[1] <= t0) {
            kept.push_back(iv);
            continue;
        }
        if (iv[0] < t0) {
            kept.push_back({iv[0], t0});
        }
        if (t1 < iv[1]) {
            kept.push_back({t1, iv[1]});
        }
    }
    U = std::move(kept);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
