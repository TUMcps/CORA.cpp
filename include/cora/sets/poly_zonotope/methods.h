// methods - the methods of the operations of a polynomial zonotope that are chosen by name
//
// One table per operation (cora/global/methods.h): the operation calls the method of the given name
// from it, and an own method is added to it.
//
// Syntax:
//           methods::poly_zonotope_<operation>().add(name, f);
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
#include "cora/sets/poly_zonotope/poly_zonotope.h"

namespace cora::sets::methods {

/// The upper bounds that PolyZonotope::support_function, PolyZonotope::ellipsoid and
/// ConPolyZono::ellipsoid choose among: one of d'x over S. Of an own one it is checked that it is
/// not below the value at the factors 0: what is built with it is as good as the bound.
Methods<double(const PolyZonotope &S, const Tensor &d, int splits)> &
poly_zonotope_support_function();

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
