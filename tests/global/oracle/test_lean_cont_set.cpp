// test_lean_cont_set - the operations every set has (ContSet) on intervals, zonotopes, polytopes
//
// The CORALean oracle serves them per class (`interval.*`, `zonotope.*`); the generic entry of
// CORA.cpp must give the same numbers as the class's own. The oracle has no `zonotope.minkDiff`:
// the property tests of tests/sets/cont_set cover it. `zonotope.enlarge`, `zonotope.minus` and
// the two `projectOnHyperplane` come with the oracles of batch 5; an older oracle skips them.
// Polytopes go through the generic entry too, each operation in the form (rows or vertices) that
// the oracle serves it for.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       03-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// ORACLE: contSet/@contSet/center.m
// ORACLE: contSet/@zonotope/center.m
// ORACLE: contSet/@interval/contains_.m
// ORACLE: contSet/@contSet/isBounded.m
// ORACLE: contSet/@contSet/isFullDim.m
// ORACLE: contSet/@contSet/reduce.m
// ORACLE: contSet/@contSet/mtimes.m
// ORACLE: contSet/@contSet/enlarge.m
// ORACLE: contSet/@contSet/minus.m
// ORACLE: contSet/@contSet/minkDiff.m
// ORACLE: contSet/@contSet/projectOnHyperplane.m
// ORACLE: contSet/@contSet/projectHighDim_.m
// ORACLE: contSet/@contSet/plus.m
// ORACLE: contSet/@contSet/and.m
// ORACLE: contSet/@contSet/and_.m
// ORACLE: contSet/@contSet/contains.m
// ORACLE: contSet/@contSet/contains_.m
// ORACLE: contSet/@contSet/isIntersecting.m
// ORACLE: contSet/@contSet/isIntersecting_.m
// ORACLE: contSet/@contSet/interval.m
// ORACLE: contSet/@contSet/supportFunc.m
// ORACLE: contSet/@contSet/supportFunc_.m
// ORACLE: contSet/@contSet/uminus.m
// ORACLE: contSet/@contSet/uplus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;


namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A projection onto a hyperplane: at nearest the center and the first m generators are
/// CORA.cpp's, bit for bit, and the others are zero.
void aux_check_projected(const Zonotope &mine, const lean::Zonotope &theirs) {
    const Zonotope other = theirs.gather().first;
    const int64_t m = mine.nr_generators(), total = other.nr_generators();
    test::check(total >= m, "projectOnHyperplane: the generators of the set stay");
    if (total < m) {
        return;
    }
    oracle::check(mine.center().expand_dims(-1), other.center().expand_dims(-1));
    oracle::check(mine.generators().matrix_transpose(),
                  other.generators().matrix_transpose().slice(-1, 0, m));
    test::check(total == m ||
                    other.generators().matrix_transpose().slice(-1, m, total).abs().max().item() ==
                        0,
                "projectOnHyperplane: the other generators are zero at nearest");
}

/// A projection of an interval: the same bits at nearest.
void aux_check_projected(const Interval &mine, const lean::Interval &theirs) {
    oracle::check(mine, theirs);
}

const ContSet &aux_set(const Interval &I) { return I; }
const ContSet &aux_set(const Zonotope &Z) { return Z; }
const ContSet &aux_set(const Polytope &P) { return P; }

/// Six points of 3 dimensions on the axes, stretched: all of them extreme.
Polytope aux_vertex_set(oracle::Random &rnd) {
    const Tensor d = rnd.vector(3).abs() + 0.5;
    return Polytope(Tensor::concat({d.diag(), d.diag() * -1.0}, 0));
}

/// The box |x| <= 2 and two random rows with offset 3: nonempty and bounded.
Polytope aux_halfspaces(oracle::Random &rnd) {
    const Tensor eye = Tensor::eye(3), negative = eye * 0.0 - eye;
    return {Tensor::concat({eye, negative, rnd.matrix(2, 3)}, 0),
            Tensor::concat({Tensor::ones({6}) * 2.0, Tensor::ones({2}) * 3.0}, 0)};
}

/// Sets of 4 dimensions (from `make`) with unit normals: the axes, and (1/2, 1/2, 1/2, 1/2) in
/// which the sum of squares is exact.
template <class S, class F>
std::vector<std::pair<S, Tensor>> aux_normals(F make) {
    std::vector<std::pair<S, Tensor>> pairs;
    for (const std::vector<double> &c : {std::vector<double>{1, 0, 0, 0},
                                         {0, 0, -1, 0},
                                         {0.5, 0.5, 0.5, 0.5},
                                         {-0.5, 0.5, -0.5, 0.5}}) {
        pairs.emplace_back(make(4), Tensor::from_data(c, {4}));
    }
    return pairs;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    const std::vector<std::pair<int, int>> sizes{{2, 3}, {5, 30}, {20, 200}};

    oracle::run("interval.center", [](oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n);
            oracle::check(aux_set(I).center(), lean::Interval(I).center());
        }
    });
    oracle::run("zonotope.center", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            oracle::check(aux_set(Z).center(), lean::Zonotope(Z).center_value());
        }
    });

    oracle::run("isBounded", [&](oracle::Random &rnd) {
        const Interval I = rnd.box(3);
        oracle::check(aux_set(I).is_bounded(), lean::Interval(I).is_bounded());
        const Zonotope Z = rnd.zonotope(3, 5);
        // boundedness of each class
        oracle::check(aux_set(Z).is_bounded(), lean::Zonotope(Z).is_bounded());
    });

    oracle::run("isFullDim", [&](oracle::Random &rnd) {
        const Interval I = rnd.box(4);
        oracle::check(aux_set(I).is_full_dim(0.0), lean::Interval(I).is_full_dim(0.0));
        if (oracle::nearest_is_strict()) {
            // a flat interval: the first coordinate has no width
            const Tensor &lo = I.inf();
            const Tensor hi = Tensor::concat({lo.slice(-1, 0, 1), I.sup().slice(-1, 1, 4)}, -1);
            const Interval flat(lo, hi);
            oracle::check(aux_set(flat).is_full_dim(0.0), lean::Interval(flat).is_full_dim(0.0));
        }
        for (const auto &[n, m] : {std::pair{2, 3}, {5, 30}, {4, 2}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            // the oracle proves full dimension or says nothing: a proof is never contradicted
            if (lean::Zonotope(Z).is_full_dim()) {
                test::check(aux_set(Z).is_full_dim(), "isFullDim: proved, so true");
            }
            if (m < n) {
                test::check(!aux_set(Z).is_full_dim(), "isFullDim: fewer generators than n");
            }
        }
    });

    oracle::run("reduce", [&](oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n);
            for (const int order : {1, 3}) {
                oracle::check(aux_set(I).reduce(order).as<Interval>(),
                              lean::Interval(I).reduce(order));
            }
        }
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            for (const int order : {1, 2}) {
                oracle::check(aux_set(Z).reduce(order).as<Zonotope>(),
                              lean::Zonotope(Z).reduce(order));
            }
        }
    });

    oracle::run("mtimes", [&](oracle::Random &rnd) {
        // the linear map of intervals
        for (const auto &[n, m] : sizes) {
            const Tensor M = rnd.matrix(n, n);
            const Interval I = rnd.box(n);
            oracle::check(aux_set(I).linear_map(M).as<Interval>(), lean::Interval(I).linear_map(M));
            const Zonotope Z = rnd.zonotope(n, m);
            oracle::check(aux_set(Z).linear_map(M).as<Zonotope>(), lean::Zonotope(Z).linear_map(M));
        }
    });

    oracle::run("interval.enlarge", [](oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n);
            for (const double factor : {0.0, 0.5, 1.0, 2.5}) {
                oracle::check(aux_set(I).enlarge(factor).as<Interval>(),
                              lean::Interval(I).enlarge(factor));
            }
        }
    });

    oracle::run("interval.minus", [](oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            // a vector is the point interval, and I - [p, p] is I + (-p) in every bound
            const Interval I = rnd.box(n);
            const Tensor p = rnd.point(n);
            oracle::check(aux_set(I).minus(p).as<Interval>(),
                          lean::Interval(I).minus(lean::Interval(Interval(p, p))));
        }
    });

    oracle::run("zonotope.enlarge", [](oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair{2, 3}, {5, 30}, {20, 50}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            for (const double factor : {0.0, 0.5, 1.0, 2.5}) {
                oracle::check(aux_set(Z).enlarge(factor).as<Zonotope>(),
                              lean::Zonotope(Z).enlarge(factor));
            }
            // a factor per coordinate
            const Tensor factors = rnd.point(n).abs();
            oracle::check(aux_set(Z).enlarge(factors).as<Zonotope>(),
                          lean::Zonotope(Z).enlarge(factors));
        }
    });

    oracle::run("zonotope.minus", [](oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair{2, 3}, {5, 30}, {20, 50}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            const Tensor p = rnd.point(n);
            oracle::check(aux_set(Z).minus(p).as<Zonotope>(), lean::Zonotope(Z).minus(p));
        }
    });

    // the normals are of length 1 exactly: an axis, and (1/2, 1/2, 1/2, 1/2)
    oracle::run("interval.projectOnHyperplane", [](oracle::Random &rnd) {
        for (const auto &[I, c] : aux_normals<Interval>([&](int n) { return rnd.box(n); })) {
            const Tensor d = rnd.point(1).squeeze(-1);
            aux_check_projected(aux_set(I).project_on_hyperplane(c, d).as<Interval>(),
                                lean::Interval(I).project_on_hyperplane(c, d.item()));
        }
    });
    oracle::run("zonotope.projectOnHyperplane", [](oracle::Random &rnd) {
        for (const auto &[Z, c] :
             aux_normals<Zonotope>([&](int n) { return rnd.zonotope(n, 8); })) {
            const Tensor d = rnd.point(1).squeeze(-1);
            aux_check_projected(aux_set(Z).project_on_hyperplane(c, d).as<Zonotope>(),
                                lean::Zonotope(Z).project_on_hyperplane(c, d.item()));
        }
    });

    oracle::run("interval.minkDiff", [](oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            // S narrower than I, so the difference is not empty
            const Interval I = rnd.box(n), S = I.enlarge(0.3);
            const Interval R = aux_set(I).mink_diff(S).as<Interval>();
            const lean::Interval O = lean::Interval(I).mink_diff(lean::Interval(S));
            oracle::check("interval.minkDiff", R, O);
        }
    });

    oracle::run("projectHighDim", [&](oracle::Random &rnd) {
        for (const int n : {2, 5}) {
            std::vector<int64_t> proj(n);
            for (int j = 0; j < n; ++j) {
                proj[j] = 2 * (n - 1 - j) + 1;
            }
            const Interval I = rnd.box(n);
            oracle::check(aux_set(I).project_high_dim(2 * n + 1, proj).as<Interval>(),
                          lean::Interval(I).project_high_dim(2 * n + 1, proj));
            const Zonotope Z = rnd.zonotope(n, 2 * n);
            oracle::check(aux_set(Z).project_high_dim(2 * n + 1, proj).as<Zonotope>(),
                          lean::Zonotope(Z).project_high_dim(2 * n + 1, proj));
        }
    });

    oracle::run("interval.and", [](oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            // J is I shifted by a third of its width, so the intervals overlap
            const Interval I = rnd.box(n);
            const Tensor shift = (I.sup() - I.inf()) * 0.3;
            const Interval J(I.inf() + shift, I.sup() + shift);
            const lean::Interval theirs = lean::Interval(I).intersect(lean::Interval(J));
            oracle::check(cora::sets::detail::intersect_impl(I, J).as<Interval>(), theirs);
            // with the checks of the public entry
            oracle::check(cora::sets::intersect(I, J).as<Interval>(), theirs);
        }
    });

    // the sum of two sets of one class
    oracle::run("interval.plus", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Interval I = rnd.box(n), J = rnd.box(n);
            oracle::check(cora::sets::plus(I, J).as<Interval>(),
                          lean::Interval(I).plus(lean::Interval(J)));
        }
    });
    oracle::run("zonotope.plus", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m), S = rnd.zonotope(n, 2);
            oracle::check(cora::sets::plus(Z, S).as<Zonotope>(), lean::Zonotope(Z).plus(S));
        }
    });

    // boxes and zonotopes in halfspaces and in boxes through the generic entry, at the boundary
    oracle::run("contains", [](oracle::Random &rnd) {
        for (const int n : {2, 3, 5}) {
            const Tensor eye = Tensor::eye(n), negative = eye * 0.0 - eye;
            const Polytope P(Tensor::concat({eye, negative}, 0), Tensor::ones({2 * n}) * 4.0);
            const Interval I = rnd.box(n);
            const Zonotope Z = rnd.zonotope(n, n + 2);
            for (const double k : {0.125, 1.0, 16.0}) {
                const Interval J(I.inf() * k, I.sup() * k);
                oracle::check(cora::sets::contains(P, J), lean::Polytope(P).contains(J));
                const Zonotope S = Z * k;
                oracle::check(cora::sets::contains(P, S), lean::Polytope(P).contains(S));
            }
            const Tensor beyond = I.sup() + I.sup().abs() * 0x1p-52 + 0x1p-1000;
            for (const Interval &J : {I, Interval(I.inf(), beyond), Interval(I.inf(), I.inf())}) {
                oracle::check(cora::sets::contains(I, J),
                              lean::Interval(I).contains(lean::Interval(J), 0.0).value);
            }
        }
    });

    // CORA.cpp's interval contains points; the oracle is asked for the point as an interval
    oracle::run("interval.contains", [](oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n);
            const Tensor inside = I.center(), outside = rnd.vector(n).squeeze(-1) * 3.0;
            const Tensor &corner = I.inf();
            // a double beyond the upper corner: without a tolerance the point is outside
            const Tensor beyond = I.sup() + I.sup().abs() * 0x1p-52 + 0x1p-1000;
            std::vector<bool> theirs;
            for (const Tensor &p : {inside, corner, outside, beyond}) {
                const bool answer =
                    lean::Interval(I).contains(lean::Interval(Interval(p, p)), 0.0).value;
                test::check(I.contains(p, 0.0).all() == answer, "interval.contains: a point");
                test::check(I.contains(p, "exact", 0.0).all() == answer,
                            "interval.contains: exact");
                theirs.push_back(answer);
            }
            // the same points together: a flag each, as the oracle answers for each alone
            oracle::check(I.contains(Tensor::stack({inside, corner, outside, beyond}, 0), 0.0),
                          theirs);
        }
    });

    oracle::run("interval.isIntersecting", [](oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n), J = rnd.box(n), K = I.enlarge(0.5);
            for (const Interval *S : {&J, &K, &I}) {
                oracle::check(cora::sets::detail::is_intersecting_impl(I, *S, 0.0),
                              lean::Interval(I).is_intersecting(lean::Interval(*S), 0.0));
            }
        }
    });

    // the generic entry on polytopes, in the form each operation of the oracle takes
    oracle::run("polytopeOfRows", [](oracle::Random &rnd) {
        const Polytope P = aux_halfspaces(rnd), Q = aux_halfspaces(rnd);
        for (const Set &both :
             {cora::sets::detail::intersect_impl(P, Q), cora::sets::intersect(P, Q)}) {
            oracle::check("polytope.and", both.as<Polytope>(), lean::Polytope(P).intersect(Q));
        }
        const Tensor v = rnd.vector(3);
        oracle::check("polytope.minus", aux_set(P).minus(v.squeeze(-1)).as<Polytope>(),
                      lean::Polytope(P).minus(v));
        const std::vector<int64_t> dims{3, 0, 4};
        oracle::check("polytope.projectHighDim",
                      aux_set(P).project_high_dim(5, dims).as<Polytope>(),
                      lean::Polytope(P).project_high_dim(5, dims));
    });
    // bounded sets given by their vertices
    oracle::run("polytopeOfVertices", [](oracle::Random &rnd) {
        const LinProgCheckScope checked("on");
        const Polytope P = aux_vertex_set(rnd);
        test::check(aux_set(P).is_bounded() == lean::Polytope(P).is_bounded(), "isBounded");
        oracle::check("polytope.isFullDim", aux_set(P).is_full_dim(0.0),
                      lean::Polytope(P).is_full_dim());
        oracle::check("polytope.interval", aux_set(P).interval(), lean::Polytope(P).interval());
        const Tensor dir = rnd.direction(3);
        oracle::check("polytope.supportFunc", aux_set(P).support_function(dir).data()[0],
                      lean::Polytope(P).support_function(dir));
        const Tensor M = rnd.matrix(3, 3);
        oracle::check("polytope.mtimes", aux_set(P).linear_map(M).as<Polytope>(),
                      lean::Polytope(P).linear_map(M));
    });
    // the generic entry: the interval enclosure of an interval and a zonotope
    oracle::run("interval", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Interval I = rnd.box(n);
            oracle::check(aux_set(I).interval(), lean::Interval(I));
            const Zonotope Z = rnd.zonotope(n, m);
            oracle::check(aux_set(Z).interval(), lean::Zonotope(Z).interval());
        }
    });

    // the generic entry, with its checks: two intervals
    oracle::run("isIntersecting", [](oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n), J = rnd.box(n), K = I.enlarge(0.5);
            for (const Interval *S : {&J, &K, &I}) {
                oracle::check(is_intersecting(I, *S, 0.0),
                              lean::Interval(I).is_intersecting(lean::Interval(*S), 0.0));
            }
        }
    });

    oracle::run("supportFunc", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            // support functions of intervals and zonotopes
            const Interval I = rnd.box(n);
            const Tensor d = rnd.direction(n);
            oracle::check(aux_set(I).support_function(d), lean::Interval(I).support_function(d));
            const Zonotope Z = rnd.zonotope(n, m);
            oracle::check(aux_set(Z).support_function(d), lean::Zonotope(Z).support_function(d));
        }
    });

    // -S is the matrix -I times S (an interval: its own negation), S .* f is diag(f) times S
    oracle::run("uminus", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Interval I = rnd.box(n);
            oracle::check(aux_set(I).uminus().as<Interval>(), lean::Interval(I).uminus());
            const Zonotope Z = rnd.zonotope(n, m);
            const Tensor M = rnd.vector(n).eye_like(n) * -1.0;
            oracle::check(aux_set(Z).uminus().as<Zonotope>(), lean::Zonotope(Z).linear_map(M));
        }
    });

    oracle::run("uplus", [&](oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n);
            oracle::check(aux_set(I).uplus().as<Interval>(), lean::Interval(I).uplus());
        }
    });

    // points 2^-40 outside the lower bound, and a batch of intervals with an empty member
    oracle::run("interval.contains", [](oracle::Random &) {
        const Interval I(Tensor({1.0, -1.0}), Tensor({2.0, 1.0})), none = Interval::empty(2);
        const Interval J(Tensor({-1.0, -1.0}), Tensor({2.0, 1.0}));
        const Tensor below({1.0 - 0x1p-40, 0.5});
        oracle::check(I.contains(below, 0.0),
                      lean::Interval(I).contains(lean::Interval(Interval(below, below)), 0.0));
        // the origin: inside the stored bounds (zeros) of the empty member
        const Tensor p({0.0, 0.0});
        const Tensor got = Interval::stack({J, none}).contains(p, 0.0).tensor();
        const lean::Interval point{Interval(p, p)};
        test::check((got.data()[0] != 0) == lean::Interval(J).contains(point, 0.0).value,
                    "contains: a box");
        test::check((got.data()[1] != 0) == lean::Interval(none).contains(point, 0.0).value,
                    "contains: empty");
    });
    // a point minus a set
    oracle::run("interval.minus", [](oracle::Random &rnd) {
        const Interval I = rnd.box(3);
        const Tensor p = rnd.point(3);
        oracle::check(ContSet::minus(p, static_cast<const ContSet &>(I)).as<Interval>(),
                      lean::Interval(Interval(p, p)).minus(lean::Interval(I)));
    });
    return test::finish("lean cont_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
