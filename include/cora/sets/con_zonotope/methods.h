// methods - the methods of the operations of a constrained zonotope that are chosen by name
//
// One table per operation (cora/global/methods.h): the operation calls the method of the given name
// from it, and an own method is added to it.
//
// Syntax:
//           methods::con_zonotope_<operation>().add(name, f);
//
// Inputs:
//           name - the name of the method: letters, digits, '_', '-' and '.'
//           f - the method, with the arguments of the table or the first of them
//
// See also: cora/global/methods.h, cora::help("register")

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its methods by fixed strings.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/methods.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/zonotope/zonotope.h"
#include <variant>

namespace cora::sets::methods {

/// What ConZonotope::contains is asked about.
using ConZonotopeOperand = std::variant<const Tensor *, const Zonotope *, const Interval *>;

/// The methods of ConZonotope::contains. Of an own one the number of flags and, where it says yes,
/// the box are checked, not the answer itself.
Methods<Mask(const ConZonotope &cz, const ConZonotopeOperand &S, double tol)> &
con_zonotope_contains();

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
