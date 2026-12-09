// vertices_3d - the eight corners of a three-dimensional interval
//
// Corner k takes the upper bound in x if bit 0 of k is set, in y for bit 1 and in z for bit 2.
//
// Syntax:
//           V = I.vertices_3d();
//
// Inputs:
//           I - an interval of dimension 3 with bounds (batch..., 3)
//
// Outputs:
//           V - one list of the eight corners (x, y, z) per member of the batch that is not empty
//
// See also: vertices, Zonotope::vertices_3d

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@interval/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The 8 corners of the interval number b (x, y, z at the position b of the bounds); bit i of k
/// picks the upper bound of coordinate i.
std::vector<Point3> aux_corners(const std::vector<double> &lo, const std::vector<double> &hi,
                                std::size_t b) {
    std::vector<Point3> corners;
    corners.reserve(8);
    for (int k = 0; k < 8; ++k) {
        corners.push_back(
            {(k & 1 ? hi : lo)[b], (k & 2 ? hi : lo)[b + 1], (k & 4 ? hi : lo)[b + 2]});
    }
    return corners;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<Point3>> Interval::vertices_3d_impl() const {
    // 1. the bounds
    const std::vector<double> lo = inf_.data(), hi = sup_.data();
    // 2. the empty members
    const std::vector<uint8_t> empty = empty_.flags(batch_shape());
    // 3. the solids
    std::vector<std::vector<Point3>> out;
    // 4. one per member that is not empty
    for (std::size_t b = 0; b + 2 < lo.size(); b += 3) { // (x, y, z) of each batch member
        if (!empty[b / 3]) {
            out.push_back(aux_corners(lo, hi, b));
        }
    }
    // 5. the solids
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
