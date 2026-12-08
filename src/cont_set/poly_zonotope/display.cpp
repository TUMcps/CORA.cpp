// display - the text that shows a polynomial zonotope
//
// The text has the dimension, the center c as a column, the generators G and GI as columns, the
// exponents with one row per dependent generator, and the identifiers of the factors.
//
// Syntax:
//           text = pZ.display();
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//
// Outputs:
//           text - the lines "polyZonotope", "- dimension", "- c", "- G", "- GI", "- E" and "- id"
//
// See also: center

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::string PolyZonotope::display_impl() const {
    // 1. header
    std::string text = "polyZonotope\n- dimension: " + std::to_string(dim()) + "\n";
    // 2. the center and the generators as columns
    text += "- c:\n" + format_matrix(c_.expand_dims(-1), "    ");
    // 3. dependent generators
    text += "- G:\n" + format_matrix(G_.matrix_transpose(), "    ");
    // 4. independent generators
    text += "- GI:\n" + format_matrix(GI_.matrix_transpose(), "    ");
    // 5. exponents title
    text += "- E (one row per generator):\n";
    // 6. one row per generator
    for (const std::vector<int> &col : E_) {
        text += "    ";
        for (const int e : col) {
            text += std::to_string(e) + " ";
        }
        text += "\n";
    }
    // 7. identifiers title
    text += "- id:";
    // 8. identifiers
    for (const int64_t v : id_) {
        text += " " + std::to_string(v);
    }
    // 9. the text
    return text + "\n";
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
