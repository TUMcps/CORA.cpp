// priv_operand - a number or an interval as an operand of a zoo
//
// A number is the interval of one point; an interval operand must be one bounded interval of
// dimension 1. In both cases the operation of the zoo treats it as a value without dependency on
// the variables.
//
// Syntax:
//           Interval J = priv_point(Z, s);
//           priv_check_operand(I);
//
// Inputs:
//           Z - the zoo of the operation: the interval is on the backend of its interval member
//           s - the value of the operand, a number
//           I - the operand to check, an interval
//
// Outputs:
//           J - the interval [s, s]
//           priv_check_operand - raises Error::wrong_value unless I is one bounded interval of
//             dimension 1
//
// See also: cora/sets/zoo/zoo.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA hands a number or an interval to the operation of every object

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/sets/zoo/zoo.h"

namespace cora::sets {

/// The interval [s, s] of dimension 1.
Interval priv_point(const Zoo &Z, double s);

/// Raises unless I is one bounded interval of dimension 1.
void priv_check_operand(const Interval &I);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
