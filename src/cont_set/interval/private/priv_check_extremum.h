// priv_check_extremum - why the other operand of min or max is refused
//
// Syntax:
//           priv_check_extremum(I, Y, "min");
//
// Inputs:
//           I - interval
//           Y - the other operand: a set of the dimension of I, or an array that is a number or a
//               point of the shape of I
//           operation - "min" or "max", for the message
//
// See also: Interval::min, Interval::max

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {

void priv_check_extremum(const Interval &I, const ContSet &Y, const char *operation);

void priv_check_extremum(const Interval &I, const Tensor &Y, const char *operation);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
