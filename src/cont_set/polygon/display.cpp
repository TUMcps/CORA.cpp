// display - the text that describes a polygon
//
// The dimension, the number of pieces and the vertices of each piece.
//
// Syntax:
//           text = pgon.display();
//           std::cout << pgon;
//
// Inputs:
//           pgon - a polygon
//
// Outputs:
//           text - the class name, the dimension 2, the number of pieces and the vertices of each
//
// See also: pieces

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polygon/polygon.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::string Polygon::display_impl() const {
    // 1. the header
    std::string text = "polygon\n- dimension: 2\n- pieces: " + std::to_string(num_pieces()) + "\n";
    // 2. one per piece
    for (std::size_t i = 0; i < pieces_.size(); ++i) {
        // the vertices of the piece, one per line
        text += "- piece " + std::to_string(i + 1) + ":\n";
        const std::vector<double> v = pieces_[i].V().data();
        for (std::size_t l = 0; 2 * l < v.size(); ++l) {
            text += "    " + std::to_string(v[2 * l]) + "  " + std::to_string(v[2 * l + 1]) + "\n";
        }
    }
    // 3. the text
    return text;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
