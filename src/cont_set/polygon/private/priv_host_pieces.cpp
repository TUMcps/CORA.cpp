// priv_host_pieces - the pieces on the host and the tests of them, rounded as the oracle rounds
//
// The float definitions at nearest: sums nest to the right and end with + 0 (which turns a -0
// into +0), a maximum over a list starts at the last element, a strict test is the machine's <.
// Compiled without fused multiply-add (CMakeLists.txt), as every product rounds.
//
// Syntax:
//           double o = priv_orient(p, q, r);
//           bool b = priv_piece_holds(v, x);
//
// See also: priv.h, contains.cpp, is_intersecting.cpp, isequal.cpp

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the helpers of polygon's operations, after CORALean's Polygon float definitions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// Crossing ----------------------------------------------------------------------------------------

Piece priv_host(const Polytope &P) {
    // 1. the vertex coordinates, row by row
    const std::vector<double> data = P.V().data();
    // 2. one point per vertex
    Piece v(data.size() / 2);
    // 3. the coordinates of each vertex
    for (std::size_t l = 0; l < v.size(); ++l) {
        v[l] = {data[2 * l], data[2 * l + 1]};
    }
    // 4. the piece
    return v;
}

std::vector<Piece> priv_hosts(const Polygon &pgon) {
    // 1. the pieces, with room for all of them
    std::vector<Piece> out;
    out.reserve(pgon.pieces().size());
    // 2. each piece of the polygon on the host
    for (const Polytope &P : pgon.pieces()) {
        out.push_back(priv_host(P));
    }
    // 3. the pieces
    return out;
}

Polytope priv_piece(const Piece &v, const Tensor &like) {
    // 1. the coordinates, with room for all of them
    std::vector<double> data;
    data.reserve(2 * v.size());
    // 2. the vertices as rows (p, 2)
    for (const Point &x : v) {
        data.insert(data.end(), {x[0], x[1]});
    }
    // 3. the polytope of the vertices, made like `like`
    return Polytope(Tensor::like(like, data, {int64_t(v.size()), 2}));
}

Polygon priv_polygon_of(const std::vector<Piece> &pieces, const Tensor &like) {
    // 1. the polytopes, with room for all of them
    std::vector<Polytope> out;
    out.reserve(pieces.size());
    // 2. the polytope of each piece
    for (const Piece &v : pieces) {
        out.push_back(priv_piece(v, like));
    }
    // 3. the polygon of them
    return priv_polygon(std::move(out), like);
}


// The float definitions at nearest ------------------------------------------------------------

double priv_maximum(double a, double b) { return a <= b ? b : (b < a ? a : a + b); }

double priv_minimum(double a, double b) { return a <= b ? a : (b < a ? b : a + b); }

double priv_orient(Point p, Point q, Point r) {
    // 1. the six products of the orientation, as the oracle lists them
    const double t[6] = {q[0] * r[1],    p[0] * q[1],    r[0] * p[1],
                         -(q[0] * p[1]), -(p[0] * r[1]), -(r[0] * q[1])};
    // 2. the sum 0
    double sum = 0.0;
    // 3. the products summed from the last: t0 + (t1 + (... + (t5 + 0)))
    for (int i = 5; i >= 0; --i) {
        sum = t[i] + sum;
    }
    // 4. the orientation
    return sum;
}

bool priv_distinct(Point a, Point b, Point c) {
    // 1. two points agree when each coordinate is <= the other's
    const auto same = [](Point p, Point q) {
        return p[0] <= q[0] && q[0] <= p[0] && p[1] <= q[1] && q[1] <= p[1];
    };
    // 2. no two of the three agree
    return !same(a, b) && !same(b, c) && !same(c, a);
}

bool priv_piece_holds(const Piece &p, Point x) {
    // 1. x is held if some ordered triple of vertices turns left and x lies inside each edge
    for (const Point &a : p) {
        for (const Point &b : p) {
            for (const Point &c : p) {
                if (priv_distinct(a, b, c) && 0.0 < priv_orient(a, b, c) &&
                    0.0 <= priv_orient(b, c, x) && 0.0 <= priv_orient(c, a, x) &&
                    0.0 <= priv_orient(a, b, x)) {
                    return true;
                }
            }
        }
    }
    // 2. else it is not
    return false;
}

bool priv_piece_subset(const Piece &p, const Piece &q) {
    // 1. every vertex of p must be held by q
    for (const Point &x : p) {
        if (!priv_piece_holds(q, x)) {
            return false;
        }
    }
    // 2. all are
    return true;
}

double priv_bound_dot(const Piece &p, Point a) {
    // 1. the bound of the empty piece is +0
    if (p.empty()) {
        return 0.0 + 0.0;
    }
    // 2. the dot product of the last vertex
    double best = a[0] * p.back()[0] + (a[1] * p.back()[1] + 0.0);
    // 3. the largest dot product, from the last vertex on
    for (std::size_t l = p.size() - 1; l-- > 0;) {
        best = priv_maximum(a[0] * p[l][0] + (a[1] * p[l][1] + 0.0), best);
    }
    // 4. the bound, a -0 made +0
    return best + 0.0;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
