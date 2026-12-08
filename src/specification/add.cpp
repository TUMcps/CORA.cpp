// add - the specifications of two lists in one list
//
// The list is the first list followed by the second; nothing is merged or removed.
//
// Syntax:
//           all = add(specs1, specs2);
//
// Inputs:
//           specs1 - a list of specifications
//           specs2 - a list of specifications
//
// Outputs:
//           all - the specifications of specs1, then those of specs2
//
// See also: is_empty, inverse

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/add.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/specification.h"

#include <vector>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

std::vector<Specification> add(const std::vector<Specification> &specs1,
                               const std::vector<Specification> &specs2) {
    // check inputs
    InputChecks checks;

    // 1. the first list
    std::vector<Specification> all = specs1;
    // 2. followed by the second
    all.insert(all.end(), specs2.begin(), specs2.end());
    // 3. both lists
    return all;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
