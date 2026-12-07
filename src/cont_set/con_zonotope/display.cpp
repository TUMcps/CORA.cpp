// display - the text that describes a constrained zonotope
//
// The text has the dimension, the center, the generators, the constraint matrix and the constraint
// offset. For a batch only the shapes are shown.
//
// Syntax:
//           text = cz.display();
//           std::cout << cz;
//
// Inputs:
//           cz - constrained zonotope
//
// Outputs:
//           text - the description
//
// See also: Zonotope::display, src/global/format.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Mark Wetzlinger
// CORA: contSet/@conZonotope/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "global/format.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::string ConZonotope::display_impl() const {
    // 1. title
    std::string text = "constrained zonotope\n";
    // 2. dimension
    text += "- dimension: " + std::to_string(dim()) + "\n";
    // 3. center
    text += "- center:\n" + format_matrix(c_.expand_dims(-1), "    ");
    // 4. generators
    text += "- generators (" + std::to_string(G_.size(-2)) + "):\n" +
            format_matrix(G_.matrix_transpose(), "    ");
    // 5. constraint matrix title
    text += "- constraint matrix A (" + std::to_string(A().shape()[A().ndim() - 2]) + " rows):\n";
    // 6. constraint matrix
    text += format_matrix(A(), "    ");
    // 7. constraint offset
    return text + "- constraint offset b:\n" + format_matrix(priv_b_column(*this), "    ");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
