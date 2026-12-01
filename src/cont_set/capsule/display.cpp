// display - the text that describes a capsule, as CORA's capsule.display
//
// Syntax:
//           std::string text = C.display();   std::cout << C;
//
// Inputs:
//           C - capsule
//
// Outputs:
//           text - its dimension, center, generator and radius (a batch: only the shapes)
//
// See also: ConZonotope display, src/global/format.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       06-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

std::string Capsule::display_impl() const {
    std::string text = "capsule\n";
    text += "- dimension: " + std::to_string(dim()) + "\n";
    text += "- center:\n" + format_matrix(cc(), "    ");
    text += "- generator:\n" + format_matrix(gc(), "    ");
    return text + "- radius:\n" + format_matrix(rc(), "    ");
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
