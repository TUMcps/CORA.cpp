// vertices - points whose convex hull contains a constrained polynomial zonotope (an enclosure)
//
// In the plane the set is split along its longest generators (split_longest_gen) four times; a
// piece whose constraint cannot hold (the interval enclosure of the rows' polynomial,
// PolyLevelSet::lhs, misses 0) is dropped, and the hull (priv_plane_hull) of the vertices of the
// zonotopes of the other pieces is the polygon around the set, counter-clockwise. In any other
// dimension the vertices of the zonotope zonotope(). The points need not lie on the boundary, and
// a set whose pieces all drop gives none (p = 0). CORA plots the union of the split pieces.
//
// Syntax:
//           V = cPZ.vertices();
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//
// Outputs:
//           V - points (p, n) whose convex hull contains cPZ, counter-clockwise in the plane
//
// See also: ContSet::vertices, zonotope, split_longest_gen

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_plane_hull.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the rows of the set can hold: 0 lies in the interval enclosure of every row's
/// polynomial.
bool aux_feasible(const ConPolyZono &S) {
    if (S.constraints().num_rows() == 0) {
        return true;
    }
    const Interval box = S.constraints().lhs(S.ids()).interval();
    const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
    for (std::size_t i = 0; i < lo.size(); ++i) {
        if (lo[i] > 0 || hi[i] < 0) {
            return false;
        }
    }
    return true;
}

/// The pieces after one round of halving: the halves whose rows can hold, compact; a set without
/// factors stays.
std::vector<ConPolyZono> aux_halve(const std::vector<ConPolyZono> &pieces) {
    std::vector<ConPolyZono> next;
    for (const ConPolyZono &S : pieces) {
        if (S.ids().empty()) {
            next.push_back(S);
            continue;
        }
        auto [a, b] = S.split_longest_gen();
        if (aux_feasible(a)) {
            next.push_back(a.compact());
        }
        if (aux_feasible(b)) {
            next.push_back(b.compact());
        }
    }
    return next;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ConPolyZono::vertices_impl() const {
    // 1. elsewhere than the plane: the vertices of the zonotope
    if (dim() != 2) {
        return zonotope().vertices();
    }
    // 2. start with the set
    std::vector<ConPolyZono> pieces = {*this};
    // 3. four rounds of halving, the pieces that cannot hold dropped
    for (int round = 0; round < 4; ++round) {
        pieces = aux_halve(pieces);
    }
    // 4. no points yet, room for those of every piece
    std::vector<Tensor> points;
    points.reserve(pieces.size());
    // 5. the vertices of the zonotope of each piece
    for (const ConPolyZono &S : pieces) {
        points.push_back(S.zonotope("drop").vertices());
    }
    // 6. their hull, counter-clockwise
    return priv_plane_hull(points, poly_.center());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
