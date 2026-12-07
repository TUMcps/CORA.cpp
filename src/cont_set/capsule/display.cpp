// display - the text that describes a capsule
//
// Syntax:
//           std::string text = C.display();
//           std::cout << C;
//
// Inputs:
//           C - a capsule of dimension n
//
// Outputs:
//           text - the dimension, the center, the generator and the radius; of a batch only the
//             shapes
//
// See also: ConZonotope display, src/global/format.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "global/format.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::string Capsule::display_impl() const {
    // 1. header
    std::string text = "capsule\n";
    // 2. dimension
    text += "- dimension: " + std::to_string(dim()) + "\n";
    // 3. center
    text += "- center:\n" + format_matrix(cc(), "    ");
    // 4. generator
    text += "- generator:\n" + format_matrix(gc(), "    ");
    // 5. radius
    return text + "- radius:\n" + format_matrix(rc(), "    ");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
