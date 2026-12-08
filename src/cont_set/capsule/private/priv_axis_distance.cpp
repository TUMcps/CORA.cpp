// priv_axis_distance - the distance of points from the axis of a capsule
//
// The foot of the perpendicular, c + t g with t = (p - c)'g / g'g, is clipped to t in [-1, 1]: the
// distance is that to the axis or to the nearer end; a zero generator gives t = 0.
//
// Syntax:
//           Tensor dist = priv_axis_distance(c, g, p);
//
// Inputs:
//           c - the center (..., n, 1)
//           g - the generator (..., n, 1)
//           p - the points (..., n, N)
//
// Outputs:
//           dist - (..., 1, N): the distance of each point from the segment c - g to c + g
//
// See also: priv_at_most, Capsule::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@capsule/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor priv_axis_distance(const Tensor &c, const Tensor &g, const Tensor &p) {
    // 1. the parameter t of the point c + t g of the axis nearest to each point
    const Tensor t = priv_axis_parameter(g, p.subtract(c));
    // 2. the length of the vector from each point to that point of the axis
    return priv_norm(c.add(t.multiply(g)).subtract(p));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
