// compact - the whole space is its own compact form, as CORA's contSet.compact does for it
//
// Syntax:
//           Set R = S.compact();
//           Set R = S.compact(method);
//           Set R = S.compact(method, tol);
//
// Inputs:
//           method - a string; optional
//           tol - a tolerance; optional
//
// Outputs:
//           R - the set itself; method and tol are ignored, as CORA returns before reading them
//
// See also: ContSet::compact

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/compact.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/set.h"
#include "cora/global/tensor/tolerance.h"

#include <optional>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set Fullspace::compact_impl(const std::optional<std::string> &, Tol) const { return *this; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
