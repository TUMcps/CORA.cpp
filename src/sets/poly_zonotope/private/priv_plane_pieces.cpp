// priv_plane_pieces - the zonotopes of the pieces of a planar polynomial zonotope, as vertices
//
// The set is halved four times along its longest generator (split_longest_gen); a piece without
// dependent generators stays. The vertices of the zonotope of each of the (at most 16) pieces are
// returned: their union contains the set and keeps its shape, their hull is vertices() in the
// plane.
//
// Syntax:
//           std::vector<Tensor> V = priv_plane_pieces(S);
//
// Inputs:
//           S - a polynomial zonotope of dimension 2
//
// Outputs:
//           V - the vertices (p, 2) of the zonotope of every piece, counter-clockwise
//
// See also: priv.h, PolyZonotope::vertices, Polygon

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       10-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/polygon.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of halvings.
constexpr int kRounds = 4;

/// The pieces after one round of halving; a set without dependent generators stays.
std::vector<PolyZonotope> aux_halve(const std::vector<PolyZonotope> &pieces) {
    std::vector<PolyZonotope> next;
    for (const PolyZonotope &S : pieces) {
        if (S.ids().empty() || S.generators().size(-2) == 0) {
            next.push_back(S);
            continue;
        }
        auto [a, b] = S.split_longest_gen();
        next.push_back(std::move(a));
        next.push_back(std::move(b));
    }
    return next;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Tensor> priv_plane_pieces(const PolyZonotope &S) {
    // 1. start with the set
    std::vector<PolyZonotope> pieces = {S};
    // 2. kRounds rounds of halving
    for (int round = 0; round < kRounds; ++round) {
        pieces = aux_halve(pieces);
    }
    // 3. no vertices yet, room for those of every piece
    std::vector<Tensor> out;
    out.reserve(pieces.size());
    // 4. the vertices of the zonotope of each piece
    for (const PolyZonotope &P : pieces) {
        out.push_back(priv_zonotope(P).vertices());
    }
    // 5. as the list
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
