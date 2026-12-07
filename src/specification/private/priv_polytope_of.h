// priv_polytope_of - the set of a specification as a polytope (CORA's polytope(S))
//
// Syntax:
//           Polytope P = priv_polytope_of(S);
//
// Inputs:
//           S - a set of a class with a polytope constructor, else Error::noops
//
// Outputs:
//           P - the same set as a polytope
//
// See also: Polytope

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's polytope constructor accepts a contSet and dispatches on its class

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"

namespace cora::specification {

sets::Polytope priv_polytope_of(const sets::Set &S);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
