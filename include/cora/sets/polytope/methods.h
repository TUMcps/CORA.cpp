// methods - the methods of the operations of a polytope that are chosen by name
//
// One table per operation (cora/global/methods.h): the operation calls the method of the given name
// from it, and an own method is added to it.
//
// Syntax:
//           methods::polytope_<operation>().add(name, f);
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
#include "cora/global/rng.h"
#include "cora/sets/polytope/polytope.h"

namespace cora::sets::methods {

/// The methods of Polytope::reduce: a polytope that contains P, of the size of `order`. Of an own
/// one the dimension and NaN are checked, not that it contains P.
Methods<Polytope(const Polytope &P, int order, Rng *rng)> &polytope_reduce();

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
