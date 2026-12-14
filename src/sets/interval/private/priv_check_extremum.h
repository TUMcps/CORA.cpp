// priv_check_extremum - why the other operand of min or max is refused
//
// Syntax:
//           priv_check_extremum(I, Y);
//
// Inputs:
//           I - interval
//           Y - the other operand: a set of the dimension of I, or an array that is a number or a
//               point of the shape of I
//
// See also: Interval::min, Interval::max

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"

namespace cora::sets {

void priv_check_extremum(const Interval &I, const ContSet &Y);

void priv_check_extremum(const Interval &I, const Tensor &Y);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
