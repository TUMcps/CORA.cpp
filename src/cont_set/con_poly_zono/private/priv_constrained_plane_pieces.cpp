// priv_constrained_plane_pieces - the zonotopes of the pieces of a planar conPolyZono
//
// The set is split along its longest generators (split_longest_gen) four times; a piece whose
// constraint cannot hold (the interval enclosure of the rows' polynomial, PolyLevelSet::lhs, misses
// 0) is dropped, and each other piece is enclosed by its zonotope (zonotope("drop")). Their union
// contains the set and keeps its shape; their hull is vertices() in the plane.
//
// Syntax:
//           std::vector<Tensor> V = priv_constrained_plane_pieces(set);
//
// Inputs:
//           set - a constrained polynomial zonotope of dimension 2
//
// Outputs:
//           V - the vertices (p, 2) of the zonotope of every piece kept, counter-clockwise
//
// See also: priv.h, ConPolyZono::vertices, Polygon

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_poly_zono/private/priv.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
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

std::vector<Tensor> priv_constrained_plane_pieces(const ConPolyZono &set) {
    // 1. start with the set
    std::vector<ConPolyZono> pieces = {set};
    // 2. four rounds of halving, the pieces that cannot hold dropped
    for (int round = 0; round < 4; ++round) {
        pieces = aux_halve(pieces);
    }
    // 3. no vertices yet, room for those of every piece
    std::vector<Tensor> out;
    out.reserve(pieces.size());
    // 4. the vertices of the zonotope of each piece
    for (const ConPolyZono &S : pieces) {
        out.push_back(S.zonotope("drop").vertices());
    }
    // 5. as the list
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
