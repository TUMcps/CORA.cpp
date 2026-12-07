// split - a box cut in two halves at the center of one coordinate, as CORA's interval.split
//
// The center is (inf + sup) / 2, as CORALean's split up to its outward rounding of the midpoint.
//
// Syntax:
//           auto [I1, I2] = I.split(n);
//
// Inputs:
//           n - the coordinate to cut, 0-based; the box is a column (..., n, 1)
//
// Outputs:
//           I1, I2 - the lower half (the center as upper bound in coordinate n) and the upper half
//
// See also: partition, center

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/split.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points x (..., n) with coordinate n replaced by that of c.
Tensor aux_replace(const Tensor &x, const Tensor &c, int64_t n) {
    const Tensor head = x.slice(-1, 0, n), tail = x.slice(-1, n + 1, x.size(-1));
    return Tensor::concat({head, c.slice(-1, n, n + 1), tail}, -1);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::split are wrong.
void aux_check_inputs(const Interval &self, int elem_rank, const Tensor &inf, int64_t n) {
    if (!(elem_rank == 1)) {
        CORA_FAIL(Error::wrong_value,
                  "split: the interval must not be an n-d array with n > 1, got the shape " +
                      shape_text(inf.shape()));
    }
    if (!(n >= 0 && n < self.dim())) {
        CORA_FAIL(Error::wrong_value, "split: the coordinate must be in [0, " +
                                          std::to_string(self.dim()) + "), got " +
                                          std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Interval, Interval> Interval::split(int64_t n) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, elem_rank_, inf_, n);
    }

    // 1. the center
    const Tensor m = center();
    // 2. the two halves
    return {with(inf_, aux_replace(sup_, m, n)), with(aux_replace(inf_, m, n), sup_)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
