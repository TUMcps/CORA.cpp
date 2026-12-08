// display - the text that describes the empty set
//
// Syntax:
//           text = E.display();
//           std::cout << E;
//
// Inputs:
//           E - the empty set of dimension n
//
// Outputs:
//           text - the class name and the dimension, "emptySet\n  n-dimensional empty set\n"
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
