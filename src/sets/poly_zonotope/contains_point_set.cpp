// contains_point_set - whether points lie in a tight enclosure of a polynomial zonotope
//
// The set is halved `splits` times, every piece along its longest dependent generator
// (split_longest_gen), or along its longest independent generator g (centers c -+ g/2, g halved)
// when it has no dependent one, which gives 2^splits pieces that cover the set. Each piece is
// enclosed by its zonotope reduced to `order` (Girard), and the answer is whether every point lies
// in one of these zonotopes (Zonotope::contains, tolerance tol). The union of the enclosures
// contains the set, so false is certain: a point outside it is not in the set; true means only
// that every point lies in the enclosure.
//
// Syntax:
//           res = pZ.contains_point_set(points);
//           res = pZ.contains_point_set(points, splits);
//           res = pZ.contains_point_set(points, splits, order);
//           res = pZ.contains_point_set(points, splits, order, tol);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           points - the points (N, n), one per row
//           splits - the number of halvings, nonnegative; optional, default 4
//           order - the zonotope order of the enclosures, at least 1; optional, default 10
//           tol - how far a point may lie outside an enclosure; optional, default: the
//             repository tolerance (docs/architecture.md)
//
// Outputs:
//           res - whether every point lies in the union of the enclosures
//
// See also: split_longest_gen, zonotope, contains

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/containsPointSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/mask.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The halves of a piece: along the longest dependent generator, else the longest independent one.
std::pair<PolyZonotope, PolyZonotope> aux_halves(const PolyZonotope &S) {
    // a dependent generator is split first
    if (S.num_dependent() > 0) {
        return S.split_longest_gen();
    }
    // the longest independent generator g, halved in place, and the centers c -+ g/2
    const auto n = std::size_t(S.dim());
    std::vector<double> GI = S.independent_generators().data();
    if (GI.empty()) {
        return {S, S};
    }
    // the index k of the longest row
    std::size_t k = 0;
    double longest = -1.0;
    for (std::size_t l = 0; l * n < GI.size(); ++l) {
        double len = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            len += GI[l * n + i] * GI[l * n + i];
        }
        if (len > longest) {
            longest = len;
            k = l;
        }
    }
    std::vector<double> g(GI.begin() + std::ptrdiff_t(k * n),
                          GI.begin() + std::ptrdiff_t(k * n + n));
    for (std::size_t i = 0; i < n; ++i) {
        g[i] *= 0.5;
        GI[k * n + i] = g[i];
    }
    const Tensor shift = Tensor::like(S.center(), g, {S.dim()});
    const Tensor GIh = Tensor::like(S.center(), GI, S.independent_generators().shape());
    return {PolyZonotope(S.center() + shift, S.generators(), GIh, S.exponents(), S.ids()),
            PolyZonotope(S.center() - shift, S.generators(), GIh, S.exponents(), S.ids())};
}

/// The pieces after `splits` rounds of halving every piece.
std::vector<PolyZonotope> aux_pieces(const PolyZonotope &S, int splits) {
    std::vector<PolyZonotope> pieces = {S};
    for (int round = 0; round < splits; ++round) {
        std::vector<PolyZonotope> next;
        for (const PolyZonotope &P : pieces) {
            auto [P1, P2] = aux_halves(P);
            next.push_back(std::move(P1));
            next.push_back(std::move(P2));
        }
        pieces = std::move(next);
    }
    return pieces;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the points, the counts or tol of contains_point_set are wrong.
void aux_check_inputs(const PolyZonotope &S, const Tensor &points, int splits, int order, Tol tol) {
    if (!(points.ndim() == 2 && points.shape()[1] == S.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the points must be rows (N, n) of the dimension");
    }
    if (!(splits >= 0 && order >= 1)) {
        CORA_FAIL(Error::wrong_value, "splits must be nonnegative and order at least 1");
    }
    check_tol(tol, S.center().dtype());
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool PolyZonotope::contains_point_set(const Tensor &points, int splits, int order, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, points, splits, order, tol);
    }

    // 1. the pieces that cover the set
    const std::vector<PolyZonotope> pieces = aux_pieces(*this, splits);
    // 2. no point is known inside yet
    Tensor inside = points.zeros_like({points.shape()[0]});
    // 3. which points lie in the reduced zonotope of some piece
    for (const PolyZonotope &P : pieces) {
        inside = inside.maximum(P.zonotope().reduce(order).contains(points, "exact", tol).tensor());
    }
    // 4. every point in some enclosure
    return Mask(inside).all();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
