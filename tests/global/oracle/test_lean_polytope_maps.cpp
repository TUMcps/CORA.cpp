// test_lean_polytope_maps - the maps and predicates of Polytope that the CORALean oracle serves
//
// Bit for bit where CORALean builds the same set: origin, minus, lift and projectHighDim of
// halfspace polytopes; plus, mtimes, or, project and projectHighDim of vertex polytopes (CORALean
// lists every vertex, CORA.cpp the extreme ones: compared after compact 'V'); the Booleans
// isBounded, isFullDim, isequal and representsa; the bound of supportFunc; as a one-sided proof,
// isIntersecting (a proof of disjointness). Not compared: zonotope (CORALean's enclosure is another
// zonotope than the one around the covariance ellipsoid) and zonoBundle (one member in CORALean,
// one per facet pair here).

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: contSet/@polytope/origin.m
// ORACLE: contSet/@polytope/isBounded.m
// ORACLE: contSet/@polytope/isFullDim.m
// ORACLE: contSet/@polytope/isequal.m
// ORACLE: contSet/@polytope/representsa_.m
// ORACLE: contSet/@polytope/minus.m
// ORACLE: contSet/@polytope/lift_.m
// ORACLE: contSet/@polytope/projectHighDim.m
// ORACLE: contSet/@polytope/mtimes.m
// ORACLE: contSet/@polytope/plus.m
// ORACLE: contSet/@polytope/private/priv_plus_minus_vector.m
// ORACLE: contSet/@polytope/or.m
// ORACLE: contSet/@polytope/project.m
// ORACLE: contSet/@polytope/supportFunc_.m
// ORACLE: contSet/@polytope/isIntersecting_.m
// ORACLE: contSet/@contSet/or.m
// ORACLE: contSet/@contSet/origin.m
// ORACLE: contSet/@contSet/project.m
// ORACLE: contSet/@contSet/projectHighDim.m
// ORACLE: contSet/@contSet/representsa.m
// ORACLE: contSet/@contSet/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/polytope_programs.h"
#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// k points of n dimensions on a sphere about a center: all extreme.
Tensor aux_sphere(oracle::Random &rnd, int64_t n, int64_t k, double shift = 0.0) {
    std::vector<double> x = rnd.matrix(n, k).data();
    for (int64_t c = 0; c < k; ++c) {
        double norm = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            norm += x[i * k + c] * x[i * k + c];
        }
        for (int64_t i = 0; i < n; ++i) {
            x[i * k + c] = shift + x[i * k + c] / std::sqrt(norm);
        }
    }
    // the draws are CORA's columns (n, k); the vertices are their columns, one per row
    return Tensor::from_data(x, {n, k}).matrix_transpose();
}

/// The box |x| <= 2 and m random rows with offset 3: nonempty and bounded.
Polytope aux_halfspaces(oracle::Random &rnd, int64_t n, int64_t m) {
    // the negative identity with +0 off the diagonal, as the oracle prints it
    const Tensor eye = Tensor::eye(n), negative = eye * 0.0 - eye;
    return {Tensor::concat({eye, negative, rnd.matrix(m, n)}, 0),
            Tensor::concat({Tensor::ones({2 * n}) * 2.0, Tensor::ones({m}) * 3.0}, 0)};
}

/// CORA.cpp's verdict on two polytopes in halfspace form against CORALean's Farkas certificate.
void aux_meet(const std::string &what, const Polytope &P, const Polytope &S) {
    const lean::Certified theirs = lean::Polytope(P).is_disjoint(S);
    const bool mine = P.is_intersecting(S, "exact", 0.0);
    test::check(mine == theirs.value, what + ": " + std::to_string(mine) + " against CORALean's " +
                                          std::to_string(theirs.value));
}

/// Two polytopes: apart, overlapping and touching, by the program over both, by the halfspace of a
/// single row and in one dimension; with an equality.
void aux_polytope_pairs(oracle::Random &rnd) {
    // the square [-1, 1]^2, and a square moved along x1 with its corner cut
    const Tensor A({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}, {1.0, 1.0}});
    const Polytope Q(A.slice(0, 0, 4), Tensor({1.0, 1.0, 1.0, 1.0}));
    for (const double at : {0.0, 1.5, 2.0, 2.0 + 0x1p-20, 5.0}) {
        const Polytope S(A, Tensor({1.0 + at, 1.0 - at, 1.0, 1.0, 1.5 + at}));
        aux_meet("squares at " + std::to_string(at), Q, S);
    }
    // one row against the square, on its face and beyond it
    for (const double b : {-0.5, -1.0, -1.0 - 0x1p-20, -3.0}) {
        aux_meet("a halfspace x1 <= " + std::to_string(b),
                 Polytope(Tensor({{1.0, 0.0}}), Tensor::from_data({b}, {1})), Q);
    }
    // a line x1 = d against the square
    for (const double d : {0.5, 1.0, 1.5}) {
        const Polytope line(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{1.0, 0.0}}),
                            Tensor::from_data({d}, {1}));
        aux_meet("a line x1 = " + std::to_string(d), Q, line);
    }
    // segments of the line
    for (const double at : {0.5, 2.0, 2.5}) {
        const Tensor ends({{1.0}, {-1.0}});
        aux_meet("segments at " + std::to_string(at), Polytope(ends, Tensor({1.0, 1.0})),
                 Polytope(ends, Tensor({1.0 + at, 1.0 - at})));
    }
    // random pairs of three dimensions
    for (int k = 0; k < 6; ++k) {
        const Polytope P = aux_halfspaces(rnd, 3, 3);
        const Polytope S(rnd.matrix(4, 3), rnd.matrix(4, 1).squeeze(-1) * 2.0);
        aux_meet("random pair " + std::to_string(k), P, S);
    }
}

/// The vertices of a result, reduced to the extreme ones as CORA.cpp keeps them.
Polytope aux_extreme(const Polytope &P) { return P.compact("V"); }

/// The vertices (rows) of a vertex polytope in lexicographic order: a vertex set has no order.
Polytope aux_sorted(const Polytope &P) {
    const Tensor &V = P.V();
    const int64_t p = V.shape()[0], n = V.shape()[1];
    const std::vector<double> x = V.data();
    std::vector<int64_t> order(static_cast<std::size_t>(p));
    std::iota(order.begin(), order.end(), int64_t{0});
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        // the first coordinate that differs decides
        for (int64_t i = 0; i < n; ++i) {
            if (x[a * n + i] != x[b * n + i]) {
                return x[a * n + i] < x[b * n + i];
            }
        }
        return false;
    });
    std::vector<double> sorted;
    for (const int64_t r : order) {
        sorted.insert(sorted.end(), x.begin() + r * n, x.begin() + (r + 1) * n);
    }
    return Polytope(Tensor::from_data(sorted, {p, n}));
}

/// The extreme vertices of CORA.cpp's result against those of the oracle's list (a vertex polytope
/// keeps every vertex it is given); an oracle result with error intervals has none to compare.
void aux_check_vertices(const std::string &what, const Polytope &mine,
                        const lean::Polytope &theirs) {
    if (!theirs.exact()) {
        return;
    }
    test::check(oracle::agree(what, aux_sorted(aux_extreme(mine)),
                              lean::Polytope(aux_sorted(aux_extreme(theirs.gather())))),
                what + ": the extreme vertices of the oracle's list");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("polytope.origin", [](oracle::Random &) {
        oracle::check(Polytope::origin(3), lean::Polytope::origin(3));
    });
    oracle::run("polytope.isBounded", [](oracle::Random &rnd) {
        const Polytope P(aux_sphere(rnd, 3, 6));
        test::check(P.is_bounded() == lean::Polytope(P).is_bounded(), "isBounded: the Boolean");
    });
    oracle::run("polytope.isFullDim", [](oracle::Random &rnd) {
        // checked: CORALean's answer on vertices bit for bit, over scales and flat sets
        const LinProgCheckScope checked("on");
        for (const int exponent : {-30, 0, 20, 40}) {
            const double s = std::ldexp(1.0, exponent);
            const Polytope full(aux_sphere(rnd, 3, 8) * s);
            oracle::check(full.is_full_dim(), lean::Polytope(full).is_full_dim());
            // a flat set: the points of a plane, and close to it
            const Tensor plane = aux_sphere(rnd, 2, 6);
            for (const double height : {0.0, 1e-9}) {
                const Tensor last = plane.slice(1, 0, 1) * height;
                const Polytope flat(Tensor::concat({plane, last}, -1) * s);
                oracle::check(flat.is_full_dim(), lean::Polytope(flat).is_full_dim());
            }
            // two opposite points
            const Tensor b = Tensor({{1.0 / 3.0, 2.0 / 3.0}}) * s;
            const Polytope segment(Tensor::concat({b, b.negative()}, 0));
            oracle::check(segment.is_full_dim(), lean::Polytope(segment).is_full_dim());
            test::check(!segment.is_full_dim(), "isFullDim: a segment is flat");
        }
    });
    oracle::run("polytope.isequal", [](oracle::Random &rnd) {
        const Polytope a = aux_halfspaces(rnd, 3, 2), b = aux_halfspaces(rnd, 3, 2);
        test::check(a.isequal(a) == lean::Polytope(a).isequal(a), "isequal: itself");
        // the oracle never says true for sets that differ
        if (lean::Polytope(a).isequal(b)) {
            test::check(a.isequal(b), "isequal: equal sets");
        }
    });
    oracle::run("polytope.representsa", [](oracle::Random &rnd) {
        const Polytope P = aux_halfspaces(rnd, 3, 2);
        test::check(P.representsa("fullspace") == lean::Polytope(P).represents_fullspace(),
                    "representsa: fullspace, a bounded set");
        const Polytope all = Polytope::inf(3);
        test::check(all.representsa("fullspace") == lean::Polytope(all).represents_fullspace(),
                    "representsa: fullspace, R^3");
    });
    // conHyperplane: one equality row, two exactly opposite rows, neither, a zero equality row
    oracle::run("polytope.representsa", [](oracle::Random &rnd) {
        const Tensor A = rnd.matrix(3, 3), b = rnd.matrix(3, 1).squeeze(-1);
        const Tensor a = rnd.matrix(1, 3), e = rnd.vector(1).squeeze(-1);
        const std::vector<std::pair<std::string, Polytope>> cases{
            {"one equality", Polytope(A, b, a, e)},
            {"one equality alone", Polytope(A.slice(0, 0, 0), b.slice(0, 0, 0), a, e)},
            {"opposite rows", Polytope(Tensor::concat({a, a.negative(), A}, 0),
                                       Tensor::concat({e, e.negative(), b}, 0))},
            {"no hyperplane", Polytope(A, b)},
            {"a zero equality", Polytope(A, b, a * 0.0, e * 0.0)}};
        for (const auto &[name, P] : cases) {
            const lean::Reply reply = lean::ask(
                "polytope.representsa",
                {{"P", lean::Polytope(P)}, {"type", "conHyperplane"}, {"tol", lean::number(0.0)}});
            test::check(P.representsa("conHyperplane", 0.0) == reply.get<bool>("value"),
                        "representsa: conHyperplane, " + name);
        }
    });
    // the exactly opposite rows of compact("AtoAe") as one equality, every row of unit length
    oracle::run("polytope.compact", [](oracle::Random &rnd) {
        for (int64_t n = 1; n <= 4; ++n) {
            const Tensor A = rnd.matrix(3, n), b = rnd.vector(3).squeeze(-1);
            const Tensor a = rnd.matrix(1, n), e = rnd.vector(1).squeeze(-1);
            const Polytope P(Tensor::concat({a, A, a.negative()}, 0),
                             Tensor::concat({e, b, e.negative()}, 0));
            const sets::Interval dom(Tensor::zeros({n}) - 1.0, Tensor::zeros({n}) + 1.0);
            const lean::Reply reply = lean::ask("polytope.compact", {{"P", lean::Polytope(P)},
                                                                     {"method", "AtoAe"},
                                                                     {"dom", lean::Interval(dom)},
                                                                     {"p", int64_t(8)},
                                                                     {"tol", lean::number(0.0)}});
            oracle::check(P.compact("AtoAe"), reply.get<lean::Polytope>("P"));
        }
    });
    // the maps of the halfspace form
    oracle::run("polytope.minus", [](oracle::Random &rnd) {
        const Polytope P = aux_halfspaces(rnd, 3, 2);
        const Tensor v = rnd.vector(3);
        oracle::check(P - v.squeeze(-1), lean::Polytope(P).minus(v));
    });
    oracle::run("polytope.lift", [](oracle::Random &rnd) {
        const Polytope P = aux_halfspaces(rnd, 3, 2);
        const std::vector<int64_t> dims{4, 0, 2};
        oracle::check(P.lift(5, dims), lean::Polytope(P).lift(5, dims));
    });
    // the placement of the coordinates in a larger space, in both forms
    oracle::run("polytope.projectHighDim", [](oracle::Random &rnd) {
        const Polytope P = aux_halfspaces(rnd, 3, 2);
        const std::vector<int64_t> dims{3, 0, 4};
        oracle::check(P.project_high_dim(5, dims), lean::Polytope(P).project_high_dim(5, dims));
    });
    oracle::run("polytope.projectHighDim", [](oracle::Random &rnd) {
        const Polytope P(aux_sphere(rnd, 3, 6));
        const std::vector<int64_t> dims{3, 0, 4};
        aux_check_vertices("projectHighDim", P.project_high_dim(5, dims),
                           lean::Polytope(P).project_high_dim(5, dims));
    });
    // the vertex form: maps and sums list every vertex, so the extreme ones are compared
    oracle::run("polytope.mtimes", [](oracle::Random &rnd) {
        const Polytope P(aux_sphere(rnd, 3, 6));
        const Tensor M = rnd.matrix(2, 3);
        aux_check_vertices("mtimes", M * P, lean::Polytope(P).linear_map(M));
    });
    oracle::run("polytope.plus", [](oracle::Random &rnd) {
        const Polytope a(aux_sphere(rnd, 3, 5)), b(aux_sphere(rnd, 3, 5, 0.5));
        aux_check_vertices("plus", a + b, lean::Polytope(a).plus(b));
    });
    oracle::run("polytope.or", [](oracle::Random &rnd) {
        const Polytope a(aux_sphere(rnd, 3, 5)), b(aux_sphere(rnd, 3, 5, 1.0));
        aux_check_vertices("or", a.unite(b), lean::Polytope(a).unite(b));
    });
    oracle::run("polytope.project", [](oracle::Random &rnd) {
        const Polytope P(aux_sphere(rnd, 4, 8));
        const std::vector<int64_t> dims{2, 0};
        aux_check_vertices("project", P.project(dims), lean::Polytope(P).project(dims));
    });
    // the upper bound of the support function of a vertex set
    oracle::run("polytope.supportFunc", [](oracle::Random &rnd) {
        const Polytope P(aux_sphere(rnd, 3, 7));
        const Tensor dir = rnd.direction(3);
        oracle::check(P.support_function(dir).data()[0], lean::Polytope(P).support_function(dir));
    });
    oracle::run("polytope.isIntersecting", [](oracle::Random &rnd) {
        const Polytope P = aux_halfspaces(rnd, 3, 2);
        const Tensor c = rnd.vector(3) * 0.0;
        const Interval near(c.squeeze(-1) - 0.1, c.squeeze(-1) + 0.1),
            far(c.squeeze(-1) + 10.0, c.squeeze(-1) + 11.0);
        // disjointness proven by the oracle holds for CORA.cpp
        oracle::check(P.is_intersecting(near), lean::Polytope(P).is_disjoint(near));
        oracle::check(P.is_intersecting(far), lean::Polytope(P).is_disjoint(far));
        // one halfspace x1 <= 0 against boxes touching it and apart from it by 1e-12
        const Polytope H(Tensor({{1.0, 0.0}}), Tensor::from_data({0.0}, {1}));
        for (const double at : {0.0, 1e-12}) {
            const Interval I(Tensor({at, -1.0}), Tensor({1.0, 1.0}));
            oracle::check(H.is_intersecting(I, "exact", 0.0), lean::Polytope(H).is_disjoint(I));
        }
        // "approx" by the rows: a box touching the last facet of the square [-1, 1]^2
        const Polytope Q(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                         Tensor::from_data({1.0, 1.0, 1.0, 1.0}, {4}));
        const Interval touching(Tensor({-0.5, 1.0}), Tensor({0.5, 2.0}));
        oracle::check(Q.is_intersecting(touching, "approx", 0.0),
                      lean::Polytope(Q).is_disjoint(touching));
        aux_polytope_pairs(rnd);
    });
    // a vertex form without vertices, and a flat halfspace row below the default tolerance 0.1
    oracle::run("polytope.representsa", [](oracle::Random &) {
        // (the oracle takes halfspaces only: the empty set is not R^2)
        test::check(!Polytope(Tensor::zeros({0, 2})).representsa("fullspace"),
                    "representsa: fullspace, no vertex");
        // R^2 without a row is no hyperplane
        test::check(!Polytope(Tensor::zeros({0, 2}), Tensor::zeros({0})).representsa("hyperplane"),
                    "representsa: hyperplane, no row");
        const Polytope slab(Tensor({{0.05, 0.0}}), Tensor({1.0}));
        test::check(slab.representsa("fullspace") == lean::Polytope(slab).represents_fullspace(),
                    "representsa: fullspace, a flat row");
    });
    // the exact test with a constrained zonotope: meeting, apart by 2^-11 and apart by far
    oracle::run("polytope.isIntersectingExact", [](oracle::Random &) {
        const ConZonotope cz(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}),
                             Tensor({{1.0, -1.0, 0.0}}), Tensor({0.0}));
        // the set reaches x1 = 2 at most
        for (const double at : {2.0 - 0x1p-11, 2.0 + 0x1p-11, 4.0}) {
            const Polytope P(Tensor({{-1.0, 0.0}, {0.0, 1.0}}), Tensor({-at, 5.0}));
            const lean::Reply reply =
                lean::ask("polytope.isIntersectingExact",
                          {{"P", lean::Polytope(P)}, {"cZ", lean::ConZonotope(cz)}});
            test::check(P.is_intersecting(cz) == reply.get<bool>("value"),
                        "isIntersectingExact: a constrained zonotope");
        }
    });
    // the support of a box of halfspaces, of no vertex and of R^2
    oracle::run("polytope.supportFunc", [](oracle::Random &) {
        const Polytope box(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                           Tensor({1.0, 1.0, 1.0, 1.0}));
        const Tensor d({1.0, 0.5});
        const lean::HalfspaceData rows{2, {{1, 0}, {-1, 0}, {0, 1}, {0, -1}}, {1, 1, 1, 1}, {}, {}};
        const auto upper = lean::polytope_programs_certified(rows, {{1.0, 0.5}}).supports[0].upper;
        test::check(upper && box.support_function(d).data()[0] == *upper, "supportFunc: a box");
        // (the oracle takes halfspaces with rows: the suprema over no point and over R^2)
        const double none = Polytope(Tensor::zeros({0, 2})).support_function(d).data()[0];
        const Tensor small({0.5, 0.0});
        const double all = Polytope::inf(2).support_function(small).data()[0];
        test::check(std::isinf(none) && none < 0 && std::isinf(all) && all > 0,
                    "supportFunc: no vertex, the whole space");
    });
    // a program's point meets the rows: a constrained zonotope with b != 0, and pairs apart
    oracle::run("polytope.isIntersectingExact", [](oracle::Random &) {
        const ConZonotope cz(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                             Tensor({{1.0, 0.0}}), Tensor({0.5}));
        const Polytope P(Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor({0.25, 5.0}));
        const lean::Reply reply =
            lean::ask("polytope.isIntersectingExact",
                      {{"P", lean::Polytope(P)}, {"cZ", lean::ConZonotope(cz)}});
        test::check(P.is_intersecting(cz) == reply.get<bool>("value"),
                    "isIntersectingExact: a constraint offset");
        // (no op for vertices or the empty set: apart by construction)
        const Polytope V(Tensor({{2.0, 0.0}, {3.0, 0.0}, {2.0, 1.0}}));
        test::check(!P.is_intersecting(V), "isIntersecting: vertices beyond the halfspaces");
        test::check(!Polytope::inf(2).is_intersecting(Polytope::empty(2)),
                    "isIntersecting: nothing meets the empty set");
    });
    return test::finish("lean polytope maps");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
