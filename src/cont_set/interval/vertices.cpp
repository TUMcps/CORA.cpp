// vertices - the corners of a two-dimensional interval
//
// Syntax:
//           V = I.vertices();
//
// Inputs:
//           I - an interval of dimension 2 with bounds (batch..., 2)
//
// Outputs:
//           V - one polygon per member of the batch that is not empty, with the corners (x, y) in
//             the order lower left, lower right, upper right, upper left
//
// See also: project, Zonotope::vertices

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


// ===========================================  MAIN  =========================================== //

std::vector<Outline> Interval::vertices_impl() const {
    // 1. the bounds
    const std::vector<double> lo = inf_.data(), hi = sup_.data();
    // 2. the empty members
    const std::vector<uint8_t> empty = empty_.flags(batch_shape());
    // 3. the outlines
    std::vector<Outline> out;
    // 4. one per member
    for (std::size_t b = 0; b + 1 < lo.size(); b += 2) { // (x, y) of each batch member
        if (!empty[b / 2]) {
            out.push_back(
                {{lo[b], lo[b + 1]}, {hi[b], lo[b + 1]}, {hi[b], hi[b + 1]}, {lo[b], hi[b + 1]}});
        }
    }
    // 5. the outlines
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
