// is_empty - whether a list of specifications holds none
//
// A specification always has a set, a predicate or a formula, so only a list of length 0 is empty.
//
// Syntax:
//           res = is_empty(specs);
//
// Inputs:
//           specs - a list of specifications
//
// Outputs:
//           res - true if the list has no specification
//
// See also: add

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/isempty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/specification.h"

#include <vector>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// CORA also asks for a set that is the empty matrix [], which a Specification never holds.
bool is_empty(const std::vector<Specification> &specs) {
    // check inputs
    InputChecks checks;

    // 1. empty if there is no specification
    return specs.empty();
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
