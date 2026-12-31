// priv_check_flags - the check of what an own containment method returned
//
// Syntax:
//           priv_check_flags(name, flags, p, lower, upper, tol);
//           priv_check_flags(name, flags, inner, lower, upper, tol);
//           priv_check_operand_flags(name, flags, S, box, tol);
//
// Inputs:
//           name - any string: the name of the own method
//           flags - what it returned, one flag per point or one for a set
//           lower - the lower corner of a box around the set (n); undefined if none is at hand
//           upper - the upper corner (n)
//           p - the points (..., n)
//           inner - a box of the set that is asked about
//           S - what is asked about: points, a zonotope or an interval
//           box - the box around the set
//           tol - the tolerance of the call
//
// See also: priv_check_flags.cpp

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its methods by fixed strings.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/zonotope/zonotope.h"

#include <string>
#include <variant>

namespace cora::sets {

/// Raises unless there is one flag per point, and every point that is said to be inside lies in the
/// box [lower, upper] of the set.
void priv_check_flags(const std::string &name, const Mask &flags, const Tensor &p,
                      const Tensor &lower, const Tensor &upper, double tol);

/// Raises unless there is one flag, and a set that is said to be inside has its box `inner` in the
/// box [lower, upper] of the set.
void priv_check_flags(const std::string &name, const Mask &flags, const Interval &inner,
                      const Tensor &lower, const Tensor &upper, double tol);

/// The same for an operand that is points, a zonotope or an interval, against the box of the set.
void priv_check_operand_flags(
    const std::string &name, const Mask &flags,
    const std::variant<const Tensor *, const Zonotope *, const Interval *> &S, const Interval &box,
    double tol);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
