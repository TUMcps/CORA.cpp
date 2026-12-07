// dimension_set - the base of the sets given by their dimension alone (EmptySet, Fullspace)
//
// It holds the dimension n, answers dim(), checks n >= 0 at construction and tells why a lift
// is refused; the derived class gives everything else.
//
// Syntax:
//           class EmptySet : public detail::DimensionSet { ... };
//
// See also: cont_set/empty_set/empty_set.h, cont_set/fullspace/fullspace.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's emptySet and fullspace each store their dimension themselves.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets::detail {

/// Raises Error::wrong_input_in_constructor if the dimension n of a set of class id is negative.
inline void check_dimension(ClassId id, int64_t n) {
    if (!(n >= 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string(::cora::sets::class_name(id)) +
                      ": the dimension must be a nonnegative integer, got " + std::to_string(n));
    }
}

/// Raises Error::wrong_value if lift(N, dims) of a set of dimension n is refused: it needs N >= n
/// and one position per dimension, each in [0, N). `operation` names it in the message.
void check_lift(int64_t n, int64_t N, const std::vector<int64_t> &dims,
                const char *operation = "lift");

/// The base of the sets that are given by their dimension alone, the empty set and the whole space.
class DimensionSet : public ContSet {
  protected:
    /// A set of class id in n >= 0 dimensions (Error::wrong_input_in_constructor otherwise).
    DimensionSet(ClassId id, int64_t n) : ContSet(id), n_(n) {
        // check inputs
        InputChecks checks;
        if (checks.on()) {
            check_dimension(id, n);
        }
    }

    int64_t dim_impl() const override { return n_; }

    int64_t n_;
};

} // namespace cora::sets::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
