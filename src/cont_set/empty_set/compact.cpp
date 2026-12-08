// compact - the minimal representation of the empty set
//
// The empty set has no redundant data: the result is the set itself, and the arguments are not
// read.
//
// Syntax:
//           R = E.compact();
//           R = E.compact(method);
//           R = E.compact(method, tol);
//
// Inputs:
//           E - the empty set
//           method - any string; ignored; optional
//           tol - a tolerance; ignored; optional
//
// Outputs:
//           R - the set E
//
// See also: ContSet::compact

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/compact.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/tensor/tolerance.h"

#include <optional>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set EmptySet::compact_impl(const std::optional<std::string> &, Tol) const { return *this; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
