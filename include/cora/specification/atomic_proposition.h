// atomic_proposition - a proposition that a point lies in a set, in some locations
//
//           ap(x, loc) = loc in locs and x[dims] in S
//
// The proposition holds at a state x in location loc if loc is one of locs (any location if locs
// is empty) and the dimensions dims of x lie in the set S. can_be_true and can_be_false judge a set
// of states: whether some of it can satisfy the proposition, and whether some of it can violate
// it, by the set's own is_intersecting and contains. Dimensions and locations count from 0.
//
// Syntax:
//           AtomicProposition ap(S);
//           AtomicProposition ap(S, dims);
//           AtomicProposition ap(S, dims, locs);
//
// Inputs:
//           S - the set of the proposition
//           dims - the dimensions of a state it reads (dim(S)); optional, default: 0, ..., dim(S)-1
//           locs - the locations in which it can hold; optional, default: none (all locations)
//
// Outputs:
//           ap - the atomic proposition
//
// See also: specification.h, stl.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/atomicProposition.m
// CORALean: Specification/AtomicProposition/AtomicProposition.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::specification {

/// The proposition that the dimensions dims of a state lie in a set, in the locations locs.
class AtomicProposition {
  public:
    // Construction --------------------------------------------------------------------------------

    /// The proposition of S over the dimensions dims (default: all of S) in the locations locs
    /// (default: all); Error::wrong_input_in_constructor for dims not of dim(S) or a negative
    /// dimension or location.
    explicit AtomicProposition(sets::Set S, std::optional<std::vector<int64_t>> dims = std::nullopt,
                               std::vector<int64_t> locs = {});


    // Basic ---------------------------------------------------------------------------------------

    /// The set of the proposition.
    const sets::Set &set() const noexcept { return set_; }

    /// The dimensions of a state it reads.
    const std::vector<int64_t> &dims() const noexcept { return dims_; }

    /// The locations in which it can hold; empty for all.
    const std::vector<int64_t> &locs() const noexcept { return locs_; }


    // Operations ----------------------------------------------------------------------------------

    /// Whether some state of S in location loc can satisfy the proposition.
    bool can_be_true(const sets::Set &S, int64_t loc = 0) const;

    /// Whether some state of S in location loc can violate the proposition.
    bool can_be_false(const sets::Set &S, int64_t loc = 0) const;

    /// Whether the proposition can hold in location loc.
    bool contains_loc(int64_t loc) const;

    /// Whether the proposition holds at the state x (n) in location loc.
    bool evaluate_point(const Tensor &x, int64_t loc = 0) const;

  private:
    sets::Set set_;
    std::vector<int64_t> dims_;
    std::vector<int64_t> locs_;
};

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
