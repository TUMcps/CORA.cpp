// vertices_3d - the eight corners of a three-dimensional box, as CORA's interval.vertices
//
// Syntax:
//           V = I.vertices_3d();
//
// Inputs:
//           -
//
// Outputs:
//           V - one list of eight points per batch member
//
// See also: vertices, Zonotope::vertices_3d

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@interval/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<Point3>> Interval::vertices_3d_impl() const {
    // 1. the bounds
    const std::vector<double> lo = inf_.data(), hi = sup_.data();
    // 2. the empty members
    const std::vector<uint8_t> empty = empty_.flags(batch_shape());
    // 3. the solids
    std::vector<std::vector<Point3>> out;
    // 4. one per member
    for (std::size_t b = 0; b + 2 < lo.size(); b += 3) { // (x, y, z) of each batch member
        if (empty[b / 3]) continue;
        std::vector<Point3> corners;
        corners.reserve(8);
        for (int k = 0; k < 8; ++k) // bit i of k picks the upper bound of coordinate i
            corners.push_back(
                {(k & 1 ? hi : lo)[b], (k & 2 ? hi : lo)[b + 1], (k & 4 ? hi : lo)[b + 2]});
        out.push_back(corners);
    }
    // 5. the solids
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
