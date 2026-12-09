// vertices - polygons that enclose a constrained polynomial zonotope, for plotting
//
// The set is split along its longest generators (split_longest_gen) four times; a piece whose
// constraint cannot hold (the interval enclosure of the rows' polynomial, PolyLevelSet::lhs, misses
// 0) is dropped, and each other piece is drawn as its zonotope (zonotope("drop")). CORA plots the
// union of the constrained zonotopes of the split pieces; this outer enclosure plots the same way.
//
// Syntax:
//           V = cPZ.vertices();
//
// Inputs:
//           -
//
// Outputs:
//           V - one polygon per piece
//
// See also: con_poly_zono.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"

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

std::vector<Outline> ConPolyZono::vertices_impl() const {
    // 1. start with the set
    std::vector<ConPolyZono> pieces = {*this};
    // 2. four rounds of halving, the pieces that cannot hold dropped
    for (int round = 0; round < 4; ++round) {
        pieces = aux_halve(pieces);
    }
    // 3. the outlines
    std::vector<Outline> out;
    // 4. each piece drawn as its zonotope
    for (const ConPolyZono &S : pieces) {
        for (Outline &P : S.zonotope("drop").vertices()) {
            out.push_back(std::move(P));
        }
    }
    // 5. the outlines
    return out;
}

std::vector<std::vector<Point3>> ConPolyZono::vertices_3d_impl() const {
    // 1. a 3-D plot is not available
    CORA_FAIL(
        Error::not_supported,
        "vertices_3d: a constrained polynomial zonotope has no 3-D plot (CORA's plot3D splits "
        "it into constrained zonotopes); plot zonotope() instead");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
