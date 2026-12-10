// polygon - the class of polygons, possibly non-convex regions of the plane
//
//           G = P_1 u ... u P_k,  P_i convex polygons in R^2
//
// A list of convex pieces, each a Polytope in vertex form (p, 2), whose union is the region. A
// boundary is cut into convex pieces. The maps, sums and predicates act on the pieces and are
// conservative where noted (convexity, equality); the Boolean operations, the area and the centroid
// clip the pieces exactly up to rounding. Immutable and not a batch. Holes are not available (a
// region inside another is refused), nor compact, removeCollinearPoints, minkDiff, quadMap,
// hausdorffDist, enclosePoints, expandBoundaries and generateRandom.
//
// Syntax:
//           Polygon pgon(pieces);
//           Polygon pgon(V);
//           Polygon pgon(S);
//           Polygon pgon = Polygon::empty();
//           Polygon pgon = Polygon::empty(n);
//
// Inputs:
//           pieces - convex polytopes of two dimensions, bounded, none a batch; a halfspace
//             polytope is kept by its vertices; none: the empty polygon
//           V - the boundary (p, 2), one vertex per row, in either orientation; NaN rows separate
//             regions; a convex boundary is one piece, a simple non-convex one is cut into convex
//             pieces (ear clipping, merged greedily)
//           S - a set of dimension 2, bounded, not a batch
//           n - the dimension, 2
//
// Outputs:
//           pgon - the union of the pieces; the region inside the boundary; the convex hull of the
//             vertices of S (S if it is polytopic, an enclosure if curved); the empty polygon (no
//             piece)
//
// See also: cora/cont_set/polytope/polytope.h, cora/cont_set/cont_set.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@polygon/polygon.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polygon/polygon.h"
#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The (0, 2) tensor like the first piece, or like V.
Tensor aux_like(const Tensor &t) { return t.zeros_like({0, 2}); }

/// The convex hull of the vertex rows V (..., 2), NaN rows (an empty set) left out,
/// counter-clockwise.
Piece aux_hull(const Tensor &V) {
    const std::vector<double> v = V.data();
    std::vector<Point> points;
    for (std::size_t k = 0; k + 1 < v.size(); k += 2) {
        if (!std::isnan(v[k]) && !std::isnan(v[k + 1])) {
            points.push_back({v[k], v[k + 1]});
        }
    }
    const Outline hull = planar_hull(points);
    return Piece(hull.begin(), hull.end());
}

/// The piece as a vertex polytope of two dimensions (a halfspace one by its vertices).
Polytope aux_vertex_piece(const Polytope &P) {
    if (P.is_v_rep()) {
        return P;
    }
    return priv_piece(aux_hull(P.vertices()), P.A());
}

/// The regions of the boundary rows: the runs between NaN rows.
std::vector<Piece> aux_regions(const std::vector<double> &data) {
    std::vector<Piece> regions(1);
    for (std::size_t r = 0; 2 * r < data.size(); ++r) {
        const Point x = {data[2 * r], data[2 * r + 1]};
        if (std::isnan(x[0]) || std::isnan(x[1])) {
            if (!regions.back().empty()) {
                regions.emplace_back();
            }
        } else {
            regions.back().push_back(x);
        }
    }
    if (regions.back().empty()) {
        regions.pop_back();
    }
    return regions;
}

/// Whether every vertex of the region lies in one of the pieces.
bool aux_inside(const Piece &region, const std::vector<Piece> &pieces) {
    for (const Point &x : region) {
        bool held = false;
        for (const Piece &p : pieces) {
            held = held || priv_piece_holds(p, x);
        }
        if (!held) {
            return false;
        }
    }
    return true;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::Polygon are wrong.
void aux_check_inputs(const std::vector<Polytope> &pieces) {
    for (const Polytope &P : pieces) {
        if (!(P.dim() == 2)) {
            CORA_FAIL(Error::dimension_mismatch,
                      "polygon: every piece must be two-dimensional, got one of dimension " +
                          std::to_string(P.dim()));
        }
        if (!((P.is_v_rep() ? P.V() : P.A()).ndim() == 2)) {
            CORA_FAIL(Error::not_supported,
                      std::string("polygon: a piece must be a single polytope, not a batch"));
        }
        if (!(P.is_bounded())) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      std::string("polygon: every piece must be bounded"));
        }
    }
}

/// Raises if the inputs of Polygon::Polygon are wrong.
void aux_check_inputs(const ContSet &S) {
    if (!(S.dim() == 2)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "polygon: a polygon is two-dimensional, the set has dimension " +
                      std::to_string(S.dim()));
    }
}

/// Raises if the inputs of Polygon::Polygon are wrong.
void aux_check_inputs(const Tensor &V) {
    if (!(V.defined() && V.ndim() == 2 && V.size(-1) == 2)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "polygon: the boundary must be a matrix (p, 2), one vertex per row");
    }
    for (const double x : V.data()) {
        if (!(std::isfinite(x) || std::isnan(x))) {
            CORA_FAIL(
                Error::wrong_input_in_constructor,
                std::string("polygon: the boundary must be finite (NaN rows separate regions)"));
        }
    }
}

/// The convex parts of every region of the boundary rows. A region inside another is a hole in
/// CORA, which is not ported; an algorithm that cannot go on fails, checks or not.
std::vector<std::vector<Piece>> aux_convex_regions(const std::vector<double> &data) {
    const std::vector<Piece> regions = aux_regions(data);
    std::vector<std::vector<Piece>> split;
    split.reserve(regions.size());
    for (const Piece &region : regions) {
        split.push_back(priv_convex_split(region));
    }
    for (std::size_t i = 0; i < split.size(); ++i) {
        for (std::size_t j = 0; j < regions.size(); ++j) {
            if (!(i == j || !aux_inside(regions[j], split[i]))) {
                CORA_FAIL(
                    Error::not_supported,
                    std::string("polygon: a region inside another (a hole) is not supported"));
            }
        }
    }
    return split;
}

/// The hull of the vertices of the set; a batch of sets fails, checks or not, as the algorithm
/// cannot go on.
Piece aux_single_hull(const ContSet &S) {
    const Tensor V = S.vertices();
    if (!(V.ndim() <= 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("polygon: the set must be a single set, not a batch"));
    }
    return aux_hull(V);
}

/// The polygon of the convex hull of the vertices of S: S itself if it is polytopic, an
/// enclosure if it is curved.
Polygon aux_polygon_of_set(const ContSet &S) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S);
    }

    // 1. a polygon already
    if (S.class_id() == Polygon::kClassId) {
        return static_cast<const Polygon &>(S);
    }
    // 2. the hull of its vertices, counter-clockwise
    const Piece hull = aux_single_hull(S);

    // 3. the tensors are made like the bounds of the set
    const Tensor like = S.interval().inf().zeros_like({0, 2});
    // 4. the pieces of the hull, none for the empty set
    std::vector<Piece> pieces;
    if (!hull.empty()) {
        pieces = priv_convex_split(hull);
    }
    // 5. the polygon
    return priv_polygon_of(pieces, like);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Constructors ------------------------------------------------------------------------------------

Polygon::Polygon(Unchecked, std::vector<Polytope> pieces, Tensor like)
    : ContSet(kClassId), pieces_(std::move(pieces)), like_(std::move(like)) {}

Polygon::Polygon(const std::vector<Polytope> &pieces) : ContSet(kClassId) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(pieces);
    }

    // 1. the pieces in vertex form
    pieces_.reserve(pieces.size());
    // 2. each in vertex form
    for (const Polytope &P : pieces) {
        pieces_.push_back(aux_vertex_piece(P));
    }
    // 3. the backend
    like_ =
        pieces_.empty() ? Polytope::empty(2).A().zeros_like({0, 2}) : aux_like(pieces_.front().V());
}

Polygon::Polygon(const Tensor &V) : ContSet(kClassId) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(V);
    }

    // 1. the backend
    like_ = aux_like(V);
    // 2. the convex parts of every region
    const std::vector<std::vector<Piece>> split = aux_convex_regions(V.data());
    // 3. the pieces
    for (const std::vector<Piece> &pieces : split) {
        for (const Piece &piece : pieces) {
            pieces_.push_back(priv_piece(piece, like_));
        }
    }
}

Polygon::Polygon(const ContSet &S) : Polygon(aux_polygon_of_set(S)) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
