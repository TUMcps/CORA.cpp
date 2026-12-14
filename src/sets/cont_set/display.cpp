// display - the block that shows a set: its class, a summary and its fields
//
// Each class lists its fields once, in record() (its file display.cpp): a zonotope its center and
// generators, an interval its bounds. The block, its JSON object and the code that builds the set
// again are all made from that list (cora/global/display.h). The operator << of a stream prints
// the block; with OutputFormat::json the JSON object.
//
// Syntax:
//           std::string text = S.display();
//           std::cout << S;
//
// Inputs:
//           S - a set
//
// Outputs:
//           text - the block: "Zonotope (dimension 2, 3 generators):" and one line per field, in
//             the style of standard output; the JSON object with OutputFormat::json
//
// See also: Zonotope::record_impl, cora/global/display.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Victor Gassmann, Tobias Ladner
// CORA: contSet/@contSet/display.m
// CORA: contSet/@contSet/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::string ContSet::display() const {
    // check inputs
    InputChecks checks;

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the block of the fields of the class
    return cora::display(*this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
