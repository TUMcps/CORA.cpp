// priv_check_set - the check of the set that an own method returned
//
// Syntax:
//           priv_check_set(name, R, n);
//           priv_check_set_holds(name, R, inner);
//
// Inputs:
//           name - any string: the name of the own method
//           R - the set it returned
//           n - the dimension it has to have
//           inner - a box that R has to hold (n)
//
// See also: priv_check_set.cpp

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its methods by fixed strings.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <string>

namespace cora::sets {

/// Raises unless the set has the dimension n and no NaN.
void priv_check_set(const std::string &name, const Zonotope &R, int64_t n);
/// The same for a constrained zonotope.
void priv_check_set(const std::string &name, const ConZonotope &R, int64_t n);
/// The same for an ellipsoid.
void priv_check_set(const std::string &name, const Ellipsoid &R, int64_t n);
/// The same for a polytope.
void priv_check_set(const std::string &name, const Polytope &R, int64_t n);

/// Raises unless the box of the zonotope R holds the box `inner`, up to rounding.
void priv_check_set_holds(const std::string &name, const Zonotope &R, const Interval &inner);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
