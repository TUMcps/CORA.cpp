// priv_is_empty_set - whether a set of any class has no point
//
// An empty set of any class is recognised by this test, for the classes that exist.
//
// Syntax:
//           bool empty = priv_is_empty_set(S);
//
// Inputs:
//           S - a set
//
// Outputs:
//           empty - true if the set is empty: its empty mask says so, or (capsule, constrained
//             zonotope, bundle) its center is NaN
//
// See also: contains, isequal

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/cont_set/cont_set.h"

namespace cora::sets {

bool priv_is_empty_set(const ContSet &S);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
