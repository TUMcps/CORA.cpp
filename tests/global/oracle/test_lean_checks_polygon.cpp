// test_lean_checks_polygon - the answers of polygon and of a polytope difference CORALean checks
//
// and, subtract, minkDiff, compact, removeCollinearPoints, expandBoundaries, hausdorffDist,
// getHoles and triangulation: CORA.cpp clips, sweeps and unites pieces with its own algorithms;
// the oracle's check of the answer, exact over the rationals, says yes on it and no on a wrong
// one. mldivide of polytopes: every piece is implied to lie in the minuend and beyond a row of the
// subtrahend.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polygon/and_.m [one-sided]
// ORACLE: contSet/@polygon/subtract.m [one-sided]
// ORACLE: contSet/@polygon/mldivide.m [one-sided]
// ORACLE: contSet/@polygon/minkDiff.m [one-sided]
// ORACLE: contSet/@polygon/compact_.m [checked]
// ORACLE: contSet/@polygon/removeCollinearPoints.m [checked]
// ORACLE: contSet/@polygon/expandBoundaries.m [one-sided]
// ORACLE: contSet/@polygon/hausdorffDist.m [checked]
// ORACLE: contSet/@polygon/getHoles.m [one-sided]
// ORACLE: contSet/@polygon/triangulation.m [one-sided]
// ORACLE: contSet/@polytope/mldivide.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "check_testing.h"
#include "cora/global/json.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;
using namespace test::oracle::check_answer;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Pt = std::array<double, 2>;
using Piece = std::vector<Pt>;
using Union = std::vector<Piece>;


// Pieces ------------------------------------------------------------------------------------------

/// The vertices of a polytope.
Piece aux_vertices(const Polytope &P) {
    const std::vector<double> v = P.vertices().data();
    Piece out;
    for (std::size_t i = 0; i + 1 < v.size(); i += 2) {
        out.push_back({v[i], v[i + 1]});
    }
    return out;
}

/// The pieces of a polygon.
Union aux_pieces(const Polygon &P) {
    Union out;
    for (const Polytope &piece : P.pieces()) {
        out.push_back(aux_vertices(piece));
    }
    return out;
}

/// The union on the wire.
Json aux_wire(const Union &u) {
    Json out = Json::array();
    for (const Piece &p : u) {
        std::vector<std::vector<double>> rows;
        for (const Pt &x : p) {
            rows.push_back({x[0], x[1]});
        }
        out.push(lean::wire_rows(rows));
    }
    return out;
}

/// Every piece moved by t.
Union aux_moved(Union u, const Pt &t) {
    for (Piece &p : u) {
        for (Pt &x : p) {
            x = {x[0] + t[0], x[1] + t[1]};
        }
    }
    return u;
}


// Witnesses ---------------------------------------------------------------------------------------

/// The weights of the point of the piece nearest to x, and its distance.
struct Near {
    std::vector<double> w;
    double d = 1e300;
};

Near aux_nearest(const Piece &V, const Pt &x) {
    const std::size_t p = V.size();
    Near best;
    const auto offer = [&](std::vector<double> w) {
        // a weight that rounding took below zero
        for (double &weight : w) {
            weight = std::max(weight, 0.0);
        }
        Pt y = {0, 0};
        for (std::size_t i = 0; i < p; ++i) {
            y = {y[0] + w[i] * V[i][0], y[1] + w[i] * V[i][1]};
        }
        const double d = std::hypot(y[0] - x[0], y[1] - x[1]);
        if (d < best.d) {
            best = {w, d};
        }
    };
    for (std::size_t i = 0; i < p; ++i) {
        for (std::size_t j = i; j < p; ++j) {
            // the nearest point of the segment
            const Pt u = {V[j][0] - V[i][0], V[j][1] - V[i][1]};
            const double uu = u[0] * u[0] + u[1] * u[1];
            const double t =
                uu > 0
                    ? std::clamp(((x[0] - V[i][0]) * u[0] + (x[1] - V[i][1]) * u[1]) / uu, 0.0, 1.0)
                    : 0.0;
            std::vector<double> w(p, 0.0);
            w[i] += 1 - t;
            w[j] += t;
            offer(w);
            // x inside a triangle
            for (std::size_t k = j + 1; k < p && i != j; ++k) {
                const Pt v = {V[k][0] - V[i][0], V[k][1] - V[i][1]};
                const double det = u[0] * v[1] - u[1] * v[0];
                if (det == 0) {
                    continue;
                }
                const Pt r = {x[0] - V[i][0], x[1] - V[i][1]};
                const double b = (r[0] * v[1] - r[1] * v[0]) / det;
                const double c = (u[0] * r[1] - u[1] * r[0]) / det;
                if (b >= 0 && c >= 0 && b + c <= 1) {
                    std::vector<double> inside(p, 0.0);
                    inside[i] = 1 - b - c;
                    inside[j] = b;
                    inside[k] = c;
                    offer(inside);
                }
            }
        }
    }
    return best;
}

/// The request of checkSum: every piece of R plus every piece of S in the best piece of P.
Json aux_sum(const Union &R, const Union &S, const Union &P, double tol = kTol) {
    Json wit = Json::array();
    for (const Piece &r : R) {
        Json per = Json::array();
        // for every piece of S, the piece of P that is nearest to all sums
        for (const Piece &s : S) {
            std::size_t best_k = 0;
            double best = 1e300;
            for (std::size_t k = 0; k < P.size(); ++k) {
                double far = 0;
                for (const Pt &a : r) {
                    for (const Pt &b : s) {
                        far = std::max(far, aux_nearest(P[k], {a[0] + b[0], a[1] + b[1]}).d);
                    }
                }
                if (far < best) {
                    best = far;
                    best_k = k;
                }
            }
            // per pair of vertices, the weights in that piece
            Json weights = Json::array();
            for (const Pt &a : r) {
                std::vector<std::vector<double>> rows;
                for (const Pt &b : s) {
                    rows.push_back(P.empty()
                                       ? std::vector<double>{}
                                       : aux_nearest(P[best_k], {a[0] + b[0], a[1] + b[1]}).w);
                }
                weights.push(lean::wire_rows(rows));
            }
            per.push(Json::object().set("k", Json(int64_t(best_k))).set("w", weights));
        }
        wit.push(per);
    }
    return Json::object()
        .set("n", Json(2))
        .set("tol", num(tol))
        .set("R", aux_wire(R))
        .set("S", aux_wire(S))
        .set("P", aux_wire(P))
        .set("wit", wit);
}

/// The request of checkSum for R inside P.
Json aux_inside(const Union &R, const Union &P, double tol = kTol) {
    return aux_sum(R, {{{0.0, 0.0}}}, P, tol);
}

/// The unit direction along which r stays most below q: a normal of an edge of one of them.
Pt aux_direction(const Piece &r, const Piece &q) {
    Pt best = {1, 0};
    double gap = -1e300;
    for (const Piece *p : {&r, &q}) {
        for (std::size_t i = 0; i < p->size(); ++i) {
            for (std::size_t j = i + 1; j < p->size(); ++j) {
                const Pt u = {(*p)[j][0] - (*p)[i][0], (*p)[j][1] - (*p)[i][1]};
                const double len = std::hypot(u[0], u[1]);
                if (len == 0) {
                    continue;
                }
                // both normals of the line through two vertices
                for (const double s : {1.0, -1.0}) {
                    const Pt l = {s * u[1] / len, -s * u[0] / len};
                    double lo = 1e300, hi = -1e300;
                    for (const Pt &b : q) {
                        lo = std::min(lo, l[0] * b[0] + l[1] * b[1]);
                    }
                    for (const Pt &a : r) {
                        hi = std::max(hi, l[0] * a[0] + l[1] * a[1]);
                    }
                    if (lo - hi > gap) {
                        gap = lo - hi;
                        best = l;
                    }
                }
            }
        }
    }
    return best;
}

/// The request of checkSeparated.
Json aux_apart(const Union &R, const Union &Q) {
    Json L = Json::array();
    for (const Piece &r : R) {
        std::vector<std::vector<double>> per;
        for (const Piece &q : Q) {
            const Pt l = aux_direction(r, q);
            per.push_back({l[0], l[1]});
        }
        L.push(lean::wire_rows(per));
    }
    return Json::object()
        .set("n", Json(2))
        .set("tol", num(kTol))
        .set("R", aux_wire(R))
        .set("Q", aux_wire(Q))
        .set("L", L);
}


// Sets --------------------------------------------------------------------------------------------

/// The hull of random points.
Polygon aux_random(oracle::Random &rnd, double scale = 1.0) {
    return Polygon::enclose_points(rnd.matrix(7, 2) * scale);
}

/// The square [-h, h]^2 moved by (x, y).
Polygon aux_square(double h, double x = 0, double y = 0) {
    return Polygon(
        Tensor::from_data({x - h, y - h, x + h, y - h, x + h, y + h, x - h, y + h}, {4, 2}));
}

/// A frame of four rectangles around the hole [-1, 1]^2.
Polygon aux_frame() {
    std::vector<Polytope> pieces;
    for (const std::array<double, 4> &b :
         {std::array<double, 4>{-2, -2, 2, -1}, {-2, 1, 2, 2}, {-2, -1, -1, 1}, {1, -1, 2, 1}}) {
        pieces.emplace_back(
            Tensor::from_data({b[0], b[1], b[2], b[1], b[2], b[3], b[0], b[3]}, {4, 2}));
    }
    return Polygon(pieces);
}


// Operations --------------------------------------------------------------------------------------

void aux_and(oracle::Random &rnd) {
    for (int t = 0; t < 4; ++t) {
        const Polygon A = aux_random(rnd), B = aux_random(rnd);
        const Union R = aux_pieces(A.intersect(B));
        for (const Union &of : {aux_pieces(A), aux_pieces(B)}) {
            yes("and", "polygon.checkSum", aux_inside(R, of));
            if (!R.empty()) {
                no("a moved intersection", "polygon.checkSum",
                   aux_inside(aux_moved(R, {10, 0}), of));
            }
        }
    }
}

// the difference lies in the minuend and apart from the subtrahend
void aux_difference(oracle::Random &rnd) {
    for (int t = 0; t < 4; ++t) {
        const Polygon A = aux_random(rnd, 2.0), B = aux_random(rnd);
        const Union R = aux_pieces(A.set_difference(B));
        yes("subtract, in the minuend", "polygon.checkSum", aux_inside(R, aux_pieces(A)));
        yes("subtract, apart from the subtrahend", "polygon.checkSeparated",
            aux_apart(R, aux_pieces(B)));
        no("the minuend for its difference", "polygon.checkSeparated",
           aux_apart(aux_pieces(A), aux_pieces(B)));
        no("a moved difference", "polygon.checkSum",
           aux_inside(aux_moved(R, {10, 0}), aux_pieces(A)));
    }
}

void aux_mink_diff(oracle::Random &rnd) {
    for (int t = 0; t < 4; ++t) {
        const Polygon P = aux_square(3.0), S = aux_random(rnd, 0.3);
        const Union D = aux_pieces(P.mink_diff(S));
        yes("minkDiff", "polygon.checkSum", aux_sum(D, aux_pieces(S), aux_pieces(P)));
        no("the minuend for the difference", "polygon.checkSum",
           aux_sum(aux_pieces(P), aux_pieces(S), aux_pieces(P)));
    }
}

void aux_compact(oracle::Random &rnd) {
    for (int t = 0; t < 4; ++t) {
        // a polygon with a point in the middle of an edge
        const double h = 1 + rnd.uniform(0.0, 1.0);
        const Polygon P(Tensor::from_data({-h, -h, 0.0, -h, h, -h, h, h, -h, h}, {5, 2}));
        const Union of = aux_pieces(P);
        const Union thin = aux_pieces(P.remove_collinear_points(1e-12));
        yes("removeCollinearPoints, inside", "polygon.checkSum", aux_inside(thin, of));
        yes("removeCollinearPoints, around", "polygon.checkSum", aux_inside(of, thin));
        no("a vertex lost", "polygon.checkSum", aux_inside(of, {{{-h, -h}, {h, -h}, {h, h}}}));
        // compact also enlarges by its tolerance
        const Set small = P.compact();
        const Union compact = aux_pieces(static_cast<const Polygon &>(*small));
        yes("compact, inside", "polygon.checkSum", aux_inside(compact, of, 0.02));
        yes("compact, around", "polygon.checkSum", aux_inside(of, compact, 0.02));
        no("a moved polygon", "polygon.checkSum",
           aux_inside(aux_moved(compact, {0.5, 0}), of, 0.02));
    }
}

void aux_expand(oracle::Random &rnd) {
    for (const double d : {0.1, 1.0}) {
        const Polygon P = aux_random(rnd);
        const Union E = aux_pieces(P.expand_boundaries(d));
        // points of the circle of radius d
        Piece disc;
        for (const Pt &u : {Pt{1, 0}, Pt{0.8, 0.6}, Pt{0.6, 0.8}, Pt{0, 1}}) {
            for (const double s : {1.0, -1.0}) {
                disc.push_back({s * d * u[0], s * d * u[1]});
                disc.push_back({-s * d * u[0], s * d * u[1]});
            }
        }
        yes("expandBoundaries", "polygon.checkSum", aux_sum(aux_pieces(P), {disc}, E));
        no("an expansion that is too small", "polygon.checkSum",
           aux_sum(aux_pieces(P), {disc}, aux_pieces(P)));
    }
}

void aux_hausdorff(oracle::Random &rnd) {
    // random convex pairs
    for (int t = 0; t < 4; ++t) {
        const Polygon A = aux_random(rnd), B = aux_random(rnd);
        const Union a = aux_pieces(A), b = aux_pieces(B);
        const double h = A.hausdorff_distance(B);
        const auto near = [&](const Union &P, const Union &Q, double d) {
            Json wit = Json::array();
            for (const Piece &p : P) {
                std::vector<std::vector<double>> w;
                for (const Pt &x : p) {
                    w.push_back(aux_nearest(Q.front(), x).w);
                }
                wit.push(Json::object().set("k", Json(int64_t(0))).set("w", lean::wire_rows(w)));
            }
            return Json::object()
                .set("n", Json(2))
                .set("d", num(d))
                .set("P", aux_wire(P))
                .set("Q", aux_wire(Q))
                .set("wit", wit);
        };
        // the vertex that attains it
        Pt v = {0, 0};
        const Union *other = &b;
        double far = -1;
        for (const auto &[from, to] : {std::pair{&a, &b}, std::pair{&b, &a}}) {
            for (const Pt &x : from->front()) {
                const double d = aux_nearest(to->front(), x).d;
                if (d > far) {
                    far = d;
                    v = x;
                    other = to;
                }
            }
        }
        // the request of checkFar from that vertex
        const auto beyond = [&](double d) {
            const Near n = aux_nearest(other->front(), v);
            Pt y = {0, 0};
            for (std::size_t i = 0; i < n.w.size(); ++i) {
                y = {y[0] + n.w[i] * other->front()[i][0], y[1] + n.w[i] * other->front()[i][1]};
            }
            const double s = (1 - 1e-12) / n.d;
            return Json::object()
                .set("n", Json(2))
                .set("d", num(d))
                .set("v", lean::wire_scalars({v[0], v[1]}))
                .set("Q", aux_wire(*other))
                .set("L", lean::wire_rows({{s * (v[0] - y[0]), s * (v[1] - y[1])}}));
        };
        // both directions and the vertex that attains the distance
        yes("hausdorffDist, a to b", "polygon.checkNear", near(a, b, h + kTol));
        yes("hausdorffDist, b to a", "polygon.checkNear", near(b, a, h + kTol));
        yes("hausdorffDist, attained", "polygon.checkFar", beyond(h - kTol));
        no("a distance that is too large", "polygon.checkFar", beyond(h * 1.01));
        no("a distance that is too small", "polygon.checkNear",
           near(other == &b ? a : b, *other, 0.99 * h));
    }
}

void aux_holes(oracle::Random &) {
    // the one hole of the frame
    const Polygon P = aux_frame();
    const std::vector<Polygon> holes = P.get_holes();
    test::check(holes.size() == 1, "getHoles: the frame has one hole");
    for (const Polygon &hole : holes) {
        const Union H = aux_pieces(hole);
        yes("getHoles", "polygon.checkSeparated", aux_apart(H, aux_pieces(P)));
        yes("getHoles, inside the frame's box", "polygon.checkSum",
            aux_inside(H, aux_pieces(aux_square(2.0))));
        no("a hole that is too large", "polygon.checkSeparated",
           aux_apart(aux_pieces(aux_square(1.5)), aux_pieces(P)));
    }
}

void aux_triangulation(oracle::Random &rnd) {
    for (int t = 0; t < 4; ++t) {
        const Polygon P = aux_random(rnd);
        Union triangles;
        for (const Polytope &T : P.triangulation()) {
            triangles.push_back(aux_vertices(T));
        }
        yes("triangulation", "polygon.checkSum", aux_inside(triangles, aux_pieces(P)));
        no("a moved triangle", "polygon.checkSum",
           aux_inside(aux_moved(triangles, {10, 0}), aux_pieces(P)));
    }
}


// Polytopes ---------------------------------------------------------------------------------------

/// The rows [a, beta] of a halfspace polytope.
std::vector<std::vector<double>> aux_rows_of(const Polytope &P) {
    const Polytope::Constraints c = P.constraints();
    const std::vector<double> A = c.A.data(), b = c.b.data();
    std::vector<std::vector<double>> out;
    out.reserve(b.size());
    for (std::size_t i = 0; i < b.size(); ++i) {
        out.push_back({A[2 * i], A[2 * i + 1], b[i]});
    }
    return out;
}

/// The multipliers that write the row (a, beta) by the row of the piece parallel to it.
std::vector<double> aux_multiplier(const std::vector<std::vector<double>> &rows,
                                   const std::vector<double> &a) {
    std::vector<double> best(rows.size(), 0.0);
    double error = 1e300;
    for (std::size_t j = 0; j < rows.size(); ++j) {
        const std::vector<double> &r = rows[j];
        const double rr = r[0] * r[0] + r[1] * r[1];
        const double s = rr > 0 ? std::max(0.0, (a[0] * r[0] + a[1] * r[1]) / rr) : 0.0;
        const double e =
            std::hypot(a[0] - s * r[0], a[1] - s * r[1]) + std::max(0.0, s * r[2] - a[2]);
        if (e < error) {
            error = e;
            std::fill(best.begin(), best.end(), 0.0);
            best[j] = s;
        }
    }
    return best;
}

void aux_polytope_difference(oracle::Random &rnd) {
    // a box without a random triangle
    for (int t = 0; t < 4; ++t) {
        const double h = 2 + rnd.uniform(0.0, 1.0);
        const Polytope P(Tensor::from_data({1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0}, {4, 2}),
                         Tensor::from_data({h, h, h, h}, {4}));
        const Polytope S(Tensor::from_data({1.0, 1.0, -1.0, 0.0, 0.0, -1.0}, {3, 2}),
                         Tensor::from_data({rnd.uniform(0.0, 1.0), 1.0, 1.0}, {3}));
        const std::vector<Polytope> parts = P.set_difference(S);
        const auto rows_p = aux_rows_of(P), rows_s = aux_rows_of(S);
        // the request with the claimed pieces
        const auto ask = [&](const std::vector<std::vector<std::vector<double>>> &pieces) {
            Json wire = Json::array(), wit = Json::array();
            for (const auto &piece : pieces) {
                wire.push(lean::wire_rows(piece));
                std::vector<std::vector<double>> in;
                in.reserve(rows_p.size());
                for (const std::vector<double> &row : rows_p) {
                    in.push_back(aux_multiplier(piece, row));
                }
                // the row of the subtrahend whose reverse the piece has, and its multipliers
                std::size_t row = 0;
                std::vector<double> out;
                double error = 1e300;
                for (std::size_t j = 0; j < rows_s.size(); ++j) {
                    const std::vector<double> neg = {-rows_s[j][0], -rows_s[j][1], -rows_s[j][2]};
                    const std::vector<double> mu = aux_multiplier(piece, neg);
                    double a0 = neg[0], a1 = neg[1], beta = -neg[2];
                    for (std::size_t k = 0; k < mu.size(); ++k) {
                        a0 -= mu[k] * piece[k][0];
                        a1 -= mu[k] * piece[k][1];
                        beta += mu[k] * piece[k][2];
                    }
                    const double e = std::hypot(a0, a1) + std::max(0.0, beta);
                    if (e < error) {
                        error = e;
                        row = j;
                        out = mu;
                    }
                }
                wit.push(Json::object()
                             .set("in", lean::wire_rows(in))
                             .set("row", Json(int64_t(row)))
                             .set("out", lean::wire_scalars(out)));
            }
            // the rows of the sets and the witnesses
            return Json::object()
                .set("n", Json(2))
                .set("tol", num(kTol))
                .set("M", num(100.0))
                .set("pieces", wire)
                .set("P", lean::wire_rows(rows_p))
                .set("S", lean::wire_rows(rows_s))
                .set("wit", wit);
        };
        // the answer of CORA.cpp, then wrong ones
        std::vector<std::vector<std::vector<double>>> pieces;
        pieces.reserve(parts.size());
        for (const Polytope &part : parts) {
            pieces.push_back(aux_rows_of(part));
        }
        test::check(!pieces.empty(), "mldivide: the difference has pieces");
        yes("mldivide", "polytope.checkDifference", ask(pieces));
        no("the minuend for a piece", "polytope.checkDifference", ask({rows_p}));
        no("a piece without the minuend", "polytope.checkDifference", ask({{{-1.0, -1.0, -5.0}}}));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("polygon.checkSum")) {
        return test::finish("lean checks polygon");
    }
    oracle::run("polygon.checkSum", aux_and);
    oracle::run("polygon.checkSum", aux_mink_diff);
    oracle::run("polygon.checkSum", aux_compact);
    oracle::run("polygon.checkSum", aux_expand);
    oracle::run("polygon.checkSum", aux_triangulation);
    oracle::run("polygon.checkSeparated", aux_difference);
    oracle::run("polygon.checkSeparated", aux_holes);
    oracle::run("polygon.checkNear", aux_hausdorff);
    oracle::run("polytope.checkDifference", aux_polytope_difference);
    return test::finish("lean checks polygon");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
