// atomic_proposition - the constructor of an atomic proposition, checked
//
//           ap(x, loc) = loc in locs and x[dims] in S
//
// The dimensions default to 0, ..., dim(S)-1 and the locations to none, which means all. Dimensions
// that are not dim(S) many or negative, and negative locations, are
// Error::wrong_input_in_constructor.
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
// See also: atomic_proposition.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/atomicProposition.m:atomicProposition
// CORALean: Specification/AtomicProposition/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/atomic_proposition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/set.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of AtomicProposition::AtomicProposition are wrong.
void aux_check_inputs(int64_t n, const std::optional<std::vector<int64_t>> &dims,
                      const std::vector<int64_t> &locs) {
    const auto negative = [](int64_t i) { return i < 0; };
    if (!(!dims || (static_cast<int64_t>(dims->size()) == n &&
                    std::none_of(dims->begin(), dims->end(), negative)))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the dimensions must be dim(S) many and non-negative"));
    }
    if (!(std::none_of(locs.begin(), locs.end(), negative))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the locations must be non-negative"));
    }
}


// Steps -------------------------------------------------------------------------------------------

/// The given dimensions, or 0, ..., n-1.
std::vector<int64_t> aux_dims(int64_t n, std::optional<std::vector<int64_t>> dims) {
    if (dims) {
        return std::move(*dims);
    }
    std::vector<int64_t> all(static_cast<std::size_t>(n));
    std::iota(all.begin(), all.end(), int64_t{0});
    return all;
}

} // namespace


// ===========================================  MAIN  =========================================== //

AtomicProposition::AtomicProposition(sets::Set S, std::optional<std::vector<int64_t>> dims,
                                     std::vector<int64_t> locs)
    : set_(std::move(S)), locs_(std::move(locs)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(set_->dim(), dims, locs_);
    }

    // 1. the dimensions, all of the set by default
    dims_ = aux_dims(set_->dim(), std::move(dims));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
