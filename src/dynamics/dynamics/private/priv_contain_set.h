// priv_contain_set - the rows that keep a point, affine in the variables, in a set
//
// With a binary scale s the point lies in s S: in S for s = 1, at 0 for s = 0 (a bounded S), the
// convex-hull form of a choice between sets.
//
// Syntax:
//           priv_contain_set(B, S, point);
//           priv_contain_set(B, S, point, s);
//
// Inputs:
//           B - the program that receives the factors and rows
//           S - an Interval, Zonotope, Polytope, ConZonotope or ZonoBundle
//           point - the coordinates of the point, affine in the variables of B
//           s - optional: the variable that scales the set
//
// Outputs:
//           B - with the rows
//
// See also: falsify, dynamics_encoding_milp

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: global/functions/helper/dynamics/falsify/setContainmentEncoding.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/sets/set.h"
#include "global/priv_milp_builder.h"

#include <vector>

namespace cora::dynamics {

/// Adds the rows of point in S, or in scale S for a binary variable scale.
void priv_contain_set(cora::detail::MilpBuilder &B, const sets::Set &S,
                      const std::vector<cora::detail::MilpAffine> &point, int scale = -1);

/// The point whose coordinates are the variables first, ..., first + count - 1.
std::vector<cora::detail::MilpAffine> priv_variable_point(int first, int count);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
