// less_equal - whether a box lies in another, as CORA's interval.le
//
// For a batch, true if all members do.
//
// Syntax:
//           bool b = I.less_equal(I2);   bool b = I <= I2;
//
// Inputs:
//           I2 - interval of the dimension of I
//
// Outputs:
//           b - true if inf2 <= inf and sup <= sup2 in every coordinate (I is a subset of I2)
//
// See also: less, isequal, contains

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/le.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

bool Interval::less_equal(const Interval &I2) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(I2.dim() == dim(), Error::dimension_mismatch, [&] {
        return "less_equal: the intervals differ in dimension, " + std::to_string(dim()) + " and " +
               std::to_string(I2.dim());
    });
    // end of input checks ---

    if (is_empty() || inf_.numel() == 0) return true;
    return !I2.is_empty() &&
           I2.inf().less_equal(inf_).minimum(sup_.less_equal(I2.sup())).min().item() != 0;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
