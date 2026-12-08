// display - the text that describes an ellipsoid
//
// The text has the dimension, the center and the shape matrix. For a batch only the shapes are
// shown.
//
// Syntax:
//           text = E.display();
//           std::cout << E;
//
// Inputs:
//           E - ellipsoid
//
// Outputs:
//           text - the description
//
// See also: Zonotope::display, src/global/format.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "global/format.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::string Ellipsoid::display_impl() const {
    // 1. title
    std::string text = "ellipsoid\n";
    // 2. dimension
    text += "- dimension: " + std::to_string(dim()) + "\n";
    // 3. center
    text += "- center:\n" + format_matrix(q_.expand_dims(-1), "    ");
    // 4. shape matrix
    return text + "- shape matrix Q:\n" + format_matrix(Q_, "    ");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
