// display - the text that describes the whole space
//
// Syntax:
//           text = F.display();
//           std::cout << F;
//
// Inputs:
//           F - the whole space of dimension n
//
// Outputs:
//           text - the class name and the dimension, "fullspace\n- dimension: n\n"
//
// See also: EmptySet::display, Interval::display

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::string Fullspace::display_impl() const {
    // 1. the text
    return "fullspace\n- dimension: " + std::to_string(n_) + "\n";
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
