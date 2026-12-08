// display - the text that describes a zonotope
//
// Syntax:
//           std::string text = Z.display();
//           std::cout << Z;
//
// Inputs:
//           Z - a zonotope
//
// Outputs:
//           text - its dimension, center and generators; a vector zonotope shows them as columns, a
//             matrix zonotope as matrices, and a batch only its shape
//
// See also: Interval display, src/global/format.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "global/format.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::string Zonotope::display_impl() const {
    // 1. header
    std::string text = "zonotope\n";
    // 2. dimension
    text += "- dimension: " + std::to_string(dim()) + "\n";
    // 3. a vector zonotope shows columns, a matrix zonotope its matrices
    const bool vector = elem_rank_ == 1;
    // 4. center
    text += "- center:\n" + format_matrix(vector ? c_.expand_dims(-1) : c_, "    ");
    // 5. generators
    text += "- generators (" + std::to_string(nr_generators()) + "):\n" +
            format_matrix(vector ? G_.matrix_transpose() : G_, "    ");
    // 6. text
    return text;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
