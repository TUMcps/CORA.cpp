// priv_zonotope_of_point - the zonotope of a point
//
// Syntax:
//           Zonotope Z = priv_zonotope_of_point(p);
//
// Inputs:
//           p - a point (..., n)
//
// Outputs:
//           Z - center p and the (n, 0) generator matrix
//
// See also: Zonotope::convex_hull

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@zonotope/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Zonotope priv_zonotope_of_point(const Tensor &p) {
    // 1. the shape of the point (..., n)
    Shape shape = p.shape();
    // 2. the shape of no generator rows (..., 0, n)
    shape.back() = 0;
    shape.push_back(p.size(-1));
    // 3. the point as the center, without generators
    return {p, p.zeros_like(shape)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
