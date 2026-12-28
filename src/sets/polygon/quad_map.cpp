// quad_map - the quadratic map of polygons
//
// The set {(x' Q_1 x, x' Q_2 x) : x in the polygon}, and for two polygons {(x1' Q_i x2) : x1 in
// the first, x2 in the second}. Every triangle of the triangulation (every pair of triangles) is
// turned into a polynomial zonotope, mapped by its quadratic map and outlined (PolyZonotope::
// vertices); the pieces of all outlines form the result. The two arguments vary independently.
//
// Syntax:
//           Polygon image = pgon.quad_map(Q);
//           Polygon image = pgon.quad_map(S, Q);
//
// Inputs:
//           pgon - a polygon
//           S - a second polygon, optional; default the first
//           Q - two matrices (2, 2)
//
// Outputs:
//           image - a polygon that contains the set
//
// Guarantee: outer
//
// See also: PolyZonotope::quad_map, triangulation

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Pieces ------------------------------------------------------------------------------------------

/// The polynomial zonotope of every triangle of the triangulation.
std::vector<PolyZonotope> aux_triangles(const Polygon &pgon) {
    std::vector<PolyZonotope> out;
    for (const Polytope &triangle : pgon.triangulation()) {
        out.emplace_back(triangle);
    }
    return out;
}

/// The pieces of the outline around pZ, appended.
void aux_add_outline(std::vector<Polytope> &pieces, const PolyZonotope &pz) {
    const Polygon outline(pz.vertices());
    pieces.insert(pieces.end(), outline.pieces().begin(), outline.pieces().end());
}

/// The matrices [0 Q_i; 0 0], whose quadratic map of (x1, x2) is x1' Q_i x2.
std::vector<Tensor> aux_mixed(const std::vector<Tensor> &Q) {
    std::vector<Tensor> out;
    out.reserve(Q.size());
    for (const Tensor &Qi : Q) {
        const Tensor zero = Qi.zeros_like({2, 2});
        out.push_back(
            Tensor::concat({Tensor::concat({zero, Qi}, -1), Tensor::concat({zero, zero}, -1)}, -2));
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if Q is not two matrices (2, 2).
void aux_check_inputs(const std::vector<Tensor> &Q) {
    bool square = Q.size() == 2;
    for (const Tensor &Qi : Q) {
        square = square && Qi.ndim() == 2 && Qi.size(0) == 2 && Qi.size(1) == 2;
    }
    if (!square) {
        CORA_FAIL(Error::wrong_value, std::string("Q must be two matrices (2, 2)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polygon Polygon::quad_map(const std::vector<Tensor> &Q) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Q);
    }

    // 1. the image of every triangle, outlined
    std::vector<Polytope> pieces;
    // 2. triangle by triangle
    for (const PolyZonotope &pz : aux_triangles(*this)) {
        aux_add_outline(pieces, pz.quad_map(Q));
    }
    // 3. their union
    return pieces.empty() ? Polygon::empty() : Polygon(pieces);
}

Polygon Polygon::quad_map(const Polygon &S, const std::vector<Tensor> &Q) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Q);
    }

    // 1. the maps of the stacked pair (x1, x2)
    const std::vector<Tensor> mixed = aux_mixed(Q);
    // 2. where x1 and x2 stand in it
    const Tensor one = like_.eye_like(2), none = one.zeros_like({2, 2});
    const Tensor low = Tensor::concat({one, none}, 0), high = Tensor::concat({none, one}, 0);
    // 3. the pieces of the second polygon
    const std::vector<PolyZonotope> second = aux_triangles(S);
    std::vector<Polytope> pieces;
    // 4. the image of every pair of triangles, outlined; plus keeps their factors apart
    for (const PolyZonotope &first : aux_triangles(*this)) {
        for (const PolyZonotope &other : second) {
            const PolyZonotope pair = first.linear_map(low).plus(other.linear_map(high));
            aux_add_outline(pieces, pair.quad_map(mixed));
        }
    }
    // 5. their union
    return pieces.empty() ? Polygon::empty() : Polygon(pieces);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
