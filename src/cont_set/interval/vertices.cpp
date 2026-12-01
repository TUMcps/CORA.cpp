// vertices - the corners of a two-dimensional box, as CORA's interval.vertices
//
// Syntax:
//           V = I.vertices();
//
// Inputs:
//           -
//
// Outputs:
//           V - one polygon per batch member: lower left, lower right, upper right, upper left
//
// See also: project, Zonotope::vertices

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@interval/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

std::vector<Outline> Interval::vertices_impl() const {
    const std::vector<double> lo = inf_.data(), hi = sup_.data();
    const std::vector<uint8_t> empty = empty_.flags(batch_shape());
    std::vector<Outline> out;
    for (std::size_t b = 0; b + 1 < lo.size(); b += 2) // (x, y) of each batch member
        if (!empty[b / 2])
            out.push_back(
                {{lo[b], lo[b + 1]}, {hi[b], lo[b + 1]}, {hi[b], hi[b + 1]}, {lo[b], hi[b + 1]}});
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
