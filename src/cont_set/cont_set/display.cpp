// display - the text that describes a set
//
// Each class writes its name, its dimension and its data: a zonotope its center and generators, an
// interval its bounds per coordinate, an interval matrix both bound matrices. The operator << of a
// stream prints this text.
//
// Syntax:
//           text = S.display();
//           std::cout << S;
//
// Inputs:
//           S - a set
//
// Outputs:
//           text - the class, the dimension and the data of the set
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
#include "cora/global/settings.h"

#include <string>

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
