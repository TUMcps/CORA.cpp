// display - the text that describes a set, as CORA's contSet.display
//
// Syntax:
//           text = S.display();   std::cout << S;
//
// Inputs:
//           S - set
//
// Outputs:
//           text - its class, dimension and parameters (a batch: only their shape)
//
// See also: Zonotope::display_impl, Interval::display_impl

// Authors:       Tobias Ladner
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Victor Gassmann
// CORA: contSet/@contSet/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

std::string ContSet::display() const {
    detail::InputChecks checks; // ---
    checks.hand_over();
    // end of input checks ---

    return display_impl();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
