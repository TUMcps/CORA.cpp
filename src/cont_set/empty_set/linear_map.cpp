// linear_map - the image of the empty set under a matrix or a number
//
// The image of the empty set is empty. A matrix with k rows gives the empty set of k dimensions; a
// number, or a 1 x 1 matrix, gives the set itself. An interval matrix is taken by its lower bound
// (only its shape matters). Raises Error::dimension_mismatch if M is not a matrix or has not n
// columns.
//
// Syntax:
//           R = E.linear_map(M);
//           R = M * E;
//           R = s * E;
//
// Inputs:
//           E - the empty set of dimension n
//           M - a matrix (..., k, n), or an interval matrix of that shape
//           s - the factor, a number
//
// Outputs:
//           R - the empty set of k dimensions; for a number, E
//
// See also: lift, Zonotope::linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of EmptySet::linear_map are wrong.
void aux_check_inputs(const Tensor &M, int64_t n) {
    if (!(M.ndim() >= 2)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "linear_map: the matrix must have two dimensions, got the shape " +
                      shape_text(M.shape()));
    }
    // a number leaves the set as it is; a matrix needs the dimension of the set
    if (!(M.shape() == std::vector<int64_t>({1, 1}) || M.size(-1) == n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "linear_map: the matrix needs " + std::to_string(n) +
                      " columns (the dimension of the set), got the shape " +
                      shape_text(M.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

EmptySet EmptySet::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(M, n_);
    }

    // 1. a number leaves it
    if (M.shape() == std::vector<int64_t>({1, 1})) {
        return *this; // a number
    }

    // 2. the empty set of the new dimension
    return EmptySet(M.size(-2));
}

EmptySet EmptySet::linear_map(const Interval &M) const { return linear_map(M.inf()); }

EmptySet EmptySet::linear_map(double) const {
    // check inputs
    InputChecks checks;

    // 1. unchanged
    return *this;
}

Set EmptySet::linear_map_impl(const Tensor &M) const { return linear_map(M); }

/// A translation leaves the empty set empty.
Set EmptySet::translate_impl(const Tensor &) const { return *this; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
