// display - the text that describes a set, as CORA's contSet.display
//
// Syntax:
//           text = S.display();
//           std::cout << S;
//
// Inputs:
//           S - set
//
// Outputs:
//           text - its class, dimension and parameters (a batch: only their shape)
//
// See also: Zonotope::display_impl, Interval::display_impl

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Victor Gassmann
// CORA: contSet/@contSet/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "global/format.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::string ContSet::display() const {
    // check inputs
    InputChecks checks;

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return display_impl();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
