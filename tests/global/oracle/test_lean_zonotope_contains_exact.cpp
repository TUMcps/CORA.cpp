// test_lean_zonotope_contains_exact - containment at tolerance 0, bit for bit with CORALean
//
// Zonotope::contains without a tolerance against CORALean's containsZonotopeBox (outer boxes) and
// containsZonotopeFacets: sets and points inside, outside, on the boundary and one double beyond
// it, flat sets and points as sets; matrices in a matrix zonotope as the points of their stacked
// columns. The data are dyadic, so that a boundary is met exactly.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/contains_.m
// ORACLE: matrixSet/@matZonotope/contains.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"
#include <utility>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Eighths in [-8, 8], rows x cols.
Tensor aux_eighths(oracle::Random &rnd, int64_t rows, int64_t cols) {
    std::vector<double> x(static_cast<std::size_t>(rows * cols));
    for (double &entry : x) {
        entry = std::round(rnd.uniform(-64.0, 64.0)) / 8.0;
    }
    return Tensor::from_data(x, {rows, cols});
}

/// The zonotope of the center c (n) and the generators G (m, n).
Zonotope aux_zonotope(const Tensor &c, const Tensor &G) {
    return Zonotope(c.reshape(Shape{G.size(1)}), G);
}

/// The public verdict against the oracle's; counts the trues and all.
void aux_compare(const Zonotope &Z, const Zonotope &S, bool box, int &proved, int &total) {
    const bool mine = Z.contains(S, box ? "exact" : "exact:polymax");
    const bool theirs = box ? lean::Zonotope(Z).contains_box(lean::Zonotope(S))
                            : lean::Zonotope(Z).contains_facets(lean::Zonotope(S));
    test::check(mine == theirs, std::string(box ? "containsBox" : "containsFacets") + ": " +
                                    std::to_string(mine) + " against " + std::to_string(theirs));
    proved += mine ? 1 : 0;
    ++total;
}

/// S scaled about the center of Z so that it is inside, touches or leaves it: k = 1 is Z itself.
void aux_scaled(const Zonotope &Z, bool box, int &proved, int &total) {
    const Tensor &c = Z.center();
    const Tensor &G = Z.generators();
    for (const double k : {0.0, 0.5, 1.0, 1.0 + 0x1p-52, 2.0}) {
        aux_compare(Z, aux_zonotope(c, G * k), box, proved, total);
    }
    // a vertex as a point, and one double beyond it
    const Tensor vertex = c + G.sum(0);
    const Tensor none = G.slice(0, 0, 0);
    aux_compare(Z, aux_zonotope(vertex, none), box, proved, total);
    aux_compare(Z, aux_zonotope(vertex + vertex.abs() * 0x1p-52 + 0x1p-1000, none), box, proved,
                total);
    // the public points form
    test::check(
        Z.contains(vertex, "exact:polymax").all() ==
            (box ? lean::Zonotope(Z).contains_box(lean::Zonotope(aux_zonotope(vertex, none)))
                 : lean::Zonotope(Z).contains_facets(lean::Zonotope(aux_zonotope(vertex, none)))),
        "contains(points): a vertex");
}

/// Matrices (rows, cols) in a matrix zonotope: a sum of its generators, one double beyond and a
/// random one, against the oracle on the columns below each other.
void aux_matrices(oracle::Random &rnd, int64_t rows, int64_t cols, int &proved, int &total) {
    const int64_t n = rows * cols, m = n + 2;
    const auto columns = [n](const Tensor &X) {
        return X.matrix_transpose().reshape({X.numel() / n, n});
    };
    const Tensor C = aux_eighths(rnd, rows, cols);
    const Tensor G = aux_eighths(rnd, m, n).reshape({m, rows, cols});
    const Zonotope A = Zonotope::matrix(C, G);
    const lean::Zonotope stacked(aux_zonotope(columns(C), columns(G)));
    const Tensor vertex = C + G.sum(0);
    for (const Tensor &X : {C, vertex, vertex + vertex.abs() * 0x1p-52 + 0x1p-1000,
                            C + aux_eighths(rnd, rows, cols)}) {
        const bool mine = A.contains(X).all();
        const Tensor none = Tensor::zeros({0, n});
        const bool theirs = stacked.contains_facets(lean::Zonotope(aux_zonotope(columns(X), none)));
        test::check(mine == theirs,
                    "a matrix: " + std::to_string(mine) + " against " + std::to_string(theirs));
        proved += mine ? 1 : 0;
        ++total;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonotope.containsFacets", [](oracle::Random &rnd) {
        int proved = 0, total = 0;
        for (const auto &[n, m] : {std::pair{1, 3}, {2, 4}, {2, 30}, {3, 6}, {4, 6}}) {
            const Zonotope Z = aux_zonotope(aux_eighths(rnd, 1, n), aux_eighths(rnd, m, n));
            aux_scaled(Z, false, proved, total);
            aux_compare(Z, aux_zonotope(aux_eighths(rnd, 1, n), aux_eighths(rnd, 3, n) * 0.125),
                        false, proved, total);
            // a flat set: itself, its multiples, its vertices and what lies beside it
            const Tensor G = aux_eighths(rnd, m, n);
            const Tensor flat = G.slice(0, 0, 1).multiply(aux_eighths(rnd, m, 1));
            const Zonotope F = aux_zonotope(Z.center(), flat);
            aux_scaled(F, n == 1, proved, total);
            aux_compare(F, Z, n == 1, proved, total);
            // a point as container
            const Zonotope point = aux_zonotope(Z.center(), flat * 0.0);
            aux_scaled(point, true, proved, total);
        }
        // sets about the boundary in space, whose normals have entries of both signs
        for (const int n : {3, 4}) {
            const Zonotope Z = aux_zonotope(aux_eighths(rnd, 1, n), aux_eighths(rnd, n + 2, n));
            for (int trial = 0; trial < 8; ++trial) {
                const Tensor c = Z.center() + aux_eighths(rnd, 1, n).squeeze(0);
                aux_compare(Z, aux_zonotope(c, aux_eighths(rnd, 2, n) * 0.25), false, proved,
                            total);
            }
        }
        // vertices and face points of sets whose numbers round: the exact sign decides
        for (const int n : {2, 3, 4}) {
            const Zonotope Z = aux_zonotope(rnd.matrix(1, n), rnd.matrix(n + 1, n));
            const Tensor &G = Z.generators();
            for (int64_t skip = 0; skip < n + 1; ++skip) {
                const Tensor face =
                    Z.center() + G.sum(0) - G.slice(0, skip, skip + 1).sum(0) * 0.25;
                aux_compare(Z, aux_zonotope(face, G.slice(0, 0, 0)), false, proved, total);
                aux_compare(Z, aux_zonotope(Z.center() + G.sum(0), G.slice(0, 0, 0)), false, proved,
                            total);
            }
        }
        // flat sets of four and five dimensions, spanning two or three: "exact" decides them too
        for (const auto &[n, rank] : {std::pair{4, 2}, {4, 3}, {5, 3}}) {
            const Tensor G = aux_eighths(rnd, n + 2, rank).matmul(aux_eighths(rnd, rank, n));
            const Zonotope F = aux_zonotope(aux_eighths(rnd, 1, n), G);
            for (const double k : {0.5, 1.0, 2.0}) {
                const Zonotope S = aux_zonotope(F.center(), G * k);
                test::check(F.contains(S, "exact") ==
                                lean::Zonotope(F).contains_facets(lean::Zonotope(S)),
                            "containsFacets: a flat set of four or more dimensions");
            }
        }
        // matrices, by their stacked columns
        for (const auto &[rows, cols] : {std::pair{1, 3}, {3, 1}, {2, 1}}) {
            aux_matrices(rnd, rows, cols, proved, total);
        }
        test::check(proved > 0 && proved < total, "the oracle proves some cases and not others");
    });
    // a flat set within tol holds what the oracle finds in the set widened by tol
    oracle::run("zonotope.containsFacets", [](oracle::Random &) {
        const double tol = 0.125;
        const Zonotope flat(test::vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
        const Zonotope wide(flat.center(), Tensor({{1.0, 1.0}, {tol, 0.0}, {0.0, tol}}));
        for (const double g : {0.5, 1.25, 1.5, 1.75, 2.5}) {
            for (const double side : {1.0, -1.0}) {
                const Tensor p = test::vec(
                    {side > 0 ? 1.0 + g * tol : g * tol, side > 0 ? 1.0 + g * tol : -g * tol});
                const Zonotope point(p, Tensor::zeros({0, 2}));
                const bool theirs = lean::Zonotope(wide).contains_facets(lean::Zonotope(point));
                const std::string what = "contains within tol, gap " + std::to_string(g);
                test::check(theirs == (g < 1.0), what + ": the oracle");
                test::check(flat.contains(p, "exact", tol).all() == theirs, what + ": a point");
                for (const char *method : {"exact", "exact:venum", "exact:polymax", "approx"}) {
                    test::check(flat.contains(point, method, tol) == theirs, what + ": " + method);
                }
                test::check(flat.contains(Interval(p, p), "exact", tol) == theirs,
                            what + ": an interval");
                // a segment, which the facets of the widened set decide
                const Zonotope segment(p, Tensor({{tol / 4, tol / 4}}));
                const bool facets = lean::Zonotope(wide).contains_facets(lean::Zonotope(segment));
                for (const char *method : {"exact", "exact:polymax"}) {
                    test::check(flat.contains(segment, method, tol) == facets, what + ": segment");
                }
            }
        }
    });
    oracle::run("zonotope.containsBox", [](oracle::Random &rnd) {
        int proved = 0, total = 0;
        for (const int n : {1, 2, 5, 15}) {
            // a box with a flat coordinate
            const Tensor D = Tensor::eye(n).multiply(aux_eighths(rnd, 1, n));
            const Zonotope Z = aux_zonotope(aux_eighths(rnd, 1, n), D);
            aux_scaled(Z, true, proved, total);
            aux_compare(Z, aux_zonotope(Z.center(), aux_eighths(rnd, 2, n) * 0.125), true, proved,
                        total);
            const Interval I = Z.interval();
            test::check(Z.contains(I) == lean::Zonotope(Z).contains_box(lean::Zonotope(Z)),
                        "contains(interval): the box of a box");
        }
        test::check(proved > 0 && proved < total, "the oracle proves some cases and not others");
    });
    return test::finish("lean zonotope contains exact");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
