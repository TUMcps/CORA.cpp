// display - the text that describes the empty set, as CORA's emptySet.display
//
// Syntax:
//           std::string text = E.display();
//           std::cout << E;
//
// Inputs:
//           -
//
// Outputs:
//           text - its class and dimension, "n-dimensional empty set"
//
// See also: Interval::display

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::string EmptySet::display_impl() const {
    // 1. the text
    return "emptySet\n  " + std::to_string(n_) + "-dimensional empty set\n";
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
