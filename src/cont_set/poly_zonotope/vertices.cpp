// vertices - the vertices of a polynomial zonotope, which are not available
//
// A polynomial zonotope has no vertices here; zonotope() gives an enclosure that can be plotted.
// Both calls raise Error::not_supported.
//
// Syntax:
//           V = pZ.vertices();
//           V = pZ.vertices_3d();
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//
// Outputs:
//           V - never returned: Error::not_supported
//
// See also: zonotope

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/polygon.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"

#include <vector>


namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::vector<Outline> PolyZonotope::vertices_impl() const {
    // 1. not supported
    CORA_FAIL(
        Error::not_supported,
        "vertices: a polynomial zonotope has no vertices; use zonotope() to plot an enclosure");
}

std::vector<std::vector<Point3>> PolyZonotope::vertices_3d_impl() const {
    // 1. not supported
    CORA_FAIL(
        Error::not_supported,
        "vertices_3d: a polynomial zonotope has no vertices; use zonotope() for an enclosure");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
