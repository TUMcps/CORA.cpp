// plus - the Minkowski sum of two intervals, as CORA's interval.plus
//
// Syntax:
//           Ires = I.plus(I2);   Ires = I + I2;
//
// Inputs:
//           I2 - interval of the shape of I
//
// Outputs:
//           Ires - the interval of the summed bounds
//
// See also: linear_map, Zonotope::plus

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/plus.m
// CORA: matrixSet/@intervalMatrix/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

#include <algorithm>

namespace cora {


// ===========================================  MAIN  =========================================== //

Interval Interval::plus(const Interval &I2) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(I2.dim() == dim(), Error::dimension_mismatch, [&] {
        return "plus: the intervals differ in dimension, " + std::to_string(dim()) + " and " +
               std::to_string(I2.dim());
    });
    // end of input checks ---

    return {inf_ + I2.inf(), sup_ + I2.sup(), std::max(elem_rank_, I2.elem_rank_),
            empty_.either(I2.empty_)};
}

Set Interval::translate_impl(const Tensor &v) const { return with(inf_ + v, sup_ + v); }


} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
