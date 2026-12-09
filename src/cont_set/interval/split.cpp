// split - an interval cut into two halves at the center of one coordinate
//
// The coordinate n is cut at its center (inf + sup) / 2: the lower half has the center as upper
// bound there, the upper half as lower bound. The other coordinates stay. The interval must be an
// interval, not an interval matrix (Error::wrong_value), and n a coordinate of it
// (Error::wrong_value) with finite bounds (Error::wrong_value): a coordinate with an infinite bound
// has no center.
//
// Syntax:
//           [I1, I2] = I.split(n);
//
// Inputs:
//           I - an interval of dimension d with bounds (batch..., d)
//           n - the coordinate to cut, 0-based, in 0..d-1
//
// Outputs:
//           I1 - the lower half, with bounds (batch..., d)
//           I2 - the upper half, with bounds (batch..., d)
//
// See also: partition, center

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/split.m
// CORALean: ContSet/Interval/Float/Operations/SplitAt.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_present.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <utility>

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
void aux_check_inputs(const Interval &self, int elem_rank, const Tensor &inf, const Tensor &sup,
                      int64_t n) {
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
    const Tensor infinite =
        inf.slice(-1, n, n + 1).isinf().maximum(sup.slice(-1, n, n + 1).isinf());
    if (infinite.multiply(priv_present(self).expand_dims(-1)).sum().item() > 0) {
        CORA_FAIL(Error::wrong_value, "split: coordinate " + std::to_string(n) +
                                          " has an infinite bound, so it has no center to cut at");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Interval, Interval> Interval::split(int64_t n) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, elem_rank_, inf_, sup_, n);
    }

    // 1. the center
    const Tensor m = center();
    // 2. the two halves
    return {with(inf_, aux_replace(sup_, m, n)), with(aux_replace(inf_, m, n), sup_)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
