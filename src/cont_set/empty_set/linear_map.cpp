// linear_map - the image of the empty set under a matrix, as CORA's emptySet.mtimes
//
// Syntax:
//           EmptySet R = E.linear_map(M);
//           EmptySet R = M * E;
//           EmptySet R = s * E;
//
// Inputs:
//           M - a matrix (..., k, n), or an interval matrix of such bounds
//           s - a number (or a 1 x 1 matrix)
//
// Outputs:
//           R - the empty set of k dimensions; for a number, E itself
//
// See also: lift, Zonotope::linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of EmptySet::linear_map are wrong.
void aux_check_inputs(const Tensor &M) {
    if (!(M.ndim() >= 2))
        CORA_FAIL(Error::dimension_mismatch,
                  "linear_map: the matrix must have two dimensions, got the shape " +
                      shape_text(M.shape()));
}

/// Raises if the inputs of EmptySet::linear_map are wrong.
void aux_check_late(const Tensor &M, int64_t n) {
    if (!(M.size(-1) == n))
        CORA_FAIL(Error::dimension_mismatch,
                  "linear_map: the matrix needs " + std::to_string(n) +
                      " columns (the dimension of the set), got the shape " +
                      shape_text(M.shape()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

EmptySet EmptySet::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(M);

    if (M.shape() == std::vector<int64_t>({1, 1})) return *this; // a number, as CORA's isscalar

    if (checks.on()) aux_check_late(M, n_);

    return EmptySet(M.size(-2));
}

EmptySet EmptySet::linear_map(const Interval &M) const { return linear_map(M.inf()); }

EmptySet EmptySet::linear_map(double) const {
    // check inputs
    InputChecks checks;

    return *this;
}

Set EmptySet::linear_map_impl(const Tensor &M) const { return linear_map(M); }

/// A translation leaves the empty set empty.
Set EmptySet::translate_impl(const Tensor &) const { return *this; }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
