// priv_rings - the rings of the outline of a polygon
//
// The vertices of Polygon::vertices, one list per region or hole; a row of NaN ends a ring.
//
// Syntax:
//           std::vector<Ring> rings = priv_rings(V);
//
// Inputs:
//           V - (N, 2) on the host, row-major
//
// Outputs:
//           rings - the vertices of every ring
//
// See also: Polygon::vertices

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB's polyshape keeps the rings itself

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/polygon/private/priv.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::vector<Ring> priv_rings(const std::vector<double> &V) {
    // 1. one ring to start with
    std::vector<Ring> rings(1);
    // 2. every point to the last ring, a NaN row starts the next
    for (std::size_t i = 0; i + 1 < V.size(); i += 2) {
        // a NaN row is the end of a ring
        if (std::isnan(V[i])) {
            rings.emplace_back();
        } else {
            rings.back().push_back({V[i], V[i + 1]});
        }
    }
    // 3. the rings
    return rings;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
