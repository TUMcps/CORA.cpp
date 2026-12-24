// test_polytope_contains - Polytope::contains: points and sets
//
// Property: the points of the set are contained and points outside are not; sets are contained
//           iff their support function stays below every row

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Viktor Kotsev, Adrian Kulmburg, Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@polytope/contains_.m
// PROPERTY: contSet/@polytope/contains_.m
// PROPERTY: coracpp/polytope/contains_solver

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_level_set/poly_level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/registry.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "polytope_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Points: halfspaces and vertices, boundary with tolerance, equalities.
void points(const std::string &b) {
    const Polytope H = Polytope(Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}}),
                                vec({1.0, 1.0, 0.0, 0.0}));
    const Polytope V(Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}}));
    for (const Polytope &P : {H, V}) {
        check(P.contains(vec({0.5, 0.5})), b + ": inside");
        check(P.contains(vec({1.0, 1.0})), b + ": a vertex");
        check(P.contains(vec({1.0, 0.5})), b + ": on an edge");
        check(!P.contains(vec({1.5, 0.5})), b + ": outside");
        check(!P.contains(vec({-0.1, 0.5})), b + ": outside, left");
    }
    // the tolerance
    check(!H.contains(vec({1.0 + 1e-15, 0.5})), b + ": exact by default");
    check(H.contains(vec({1.0 + 1e-15, 0.5}), "exact", default_tol(DType::float64)),
          b + ": within a tolerance");
    check(!H.contains(vec({1.0 + 1e-6, 0.5})), b + ": beyond the default tolerance");
    check(H.contains(vec({1.0 + 1e-6, 0.5}), "exact", 1e-5), b + ": a given tolerance");
    // a cloud of three points: inside, outside, a vertex
    const Tensor many = Tensor({{0.5, 0.5}, {2.0, 0.5}, {0.0, 1.0}});
    check(test::close(H.contains(many).tensor(), {1.0, 0.0, 1.0}),
          b + ": a cloud: a flag per point");
    check(!H.contains(many).all() && H.contains(many.take({0, 2}, -2)).all(),
          b + ": a cloud: all or not");
    check(test::close(V.contains(many).tensor(), {1.0, 0.0, 1.0}),
          b + ": a cloud of the vertex form: a flag per point");
    check(test::close(
              Polytope(Tensor({{1.0}, {4.0}})).contains(Tensor({{0.0}, {2.0}, {5.0}})).tensor(),
              {0.0, 1.0, 0.0}),
          b + ": a cloud in 1D vertices: a flag per point");
    check(test::close(Polytope::empty(2).contains(many).tensor(), {0.0, 0.0, 0.0}) &&
              test::close(Polytope::inf(2).contains(many).tensor(), {1.0, 1.0, 1.0}),
          b + ": the empty set and R^n: a flag per point");
    for (const char *method : {"exact:venum", "exact:polymax", "approx"}) {
        check(H.contains(vec({0.5, 0.5}), method) && !H.contains(vec({2.0, 0.5}), method),
              b + ": " + method);
    }
    // the vertex routes
    check(V.contains(vec({0.5, 0.5}), "exact:polymax"), b + ": vertices: polymax");
    check(Polytope(Tensor({{1.0}, {4.0}})).contains(vec({2.0})), b + ": 1D vertices");
    const Polytope eq(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{1.0, 1.0}}), vec({1.0}));
    check(eq.contains(vec({0.5, 0.5})) && !eq.contains(vec({0.5, 0.6})), b + ": an equality");
    check(Polytope::inf(2).contains(vec({1e9, 0.0})), b + ": R^n holds everything");
    check(!Polytope::empty(2).contains(vec({0.0, 0.0})), b + ": the empty set holds nothing");
    const Polytope point(Tensor({{1.0, 2.0}}));
    check(point.contains(vec({1.0, 2.0})) && !point.contains(vec({1.0, 2.1})),
          b + ": a single vertex");
    check(V.contains(vec({0.5, 0.5}), "exact:venum"), b + ": vertices: venum");
}

/// Sets: an interval, a zonotope, polytopes of both forms, the empty and the whole set.
void aux_sets(const std::string &b) {
    const Polytope H = Polytope(Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}}),
                                vec({1.0, 1.0, 0.0, 0.0}));
    const Interval in(vec({0.2, 0.2}), vec({0.8, 0.8})), out(vec({0.5, 0.5}), vec({1.5, 1.0}));
    check(H.contains(in) && !H.contains(out), b + ": an interval");
    check(H.contains(in, "approx") && !H.contains(out, "approx"), b + ": an interval, approx");
    const Zonotope Z(vec({0.5, 0.5}), Tensor({{0.3, 0.0}, {0.1, 0.3}}));
    check(H.contains(Z) && H.contains(Z, "approx"), b + ": a zonotope");
    check(!H.contains(Zonotope(vec({1.0, 1.0}), Tensor({{0.3, 0.0}, {0.0, 0.3}}))),
          b + ": a zonotope out");
    const Polytope small(Tensor({{0.2, 0.2}, {0.8, 0.2}, {0.8, 0.8}}));
    check(H.contains(small) && !small.contains(H), b + ": a vertex polytope");
    check(H.contains(Polytope(Tensor({{-1.0, 0.0}, {0.0, -1.0}, {1.0, 1.0}}),
                              vec({0.0, 0.0, 1.5}))) == false,
          b + ": a halfspace polytope sticking out");
    check(
        H.contains(Polytope(Tensor({{-1.0, 0.0}, {0.0, -1.0}, {1.0, 1.0}}), vec({0.0, 0.0, 1.0}))),
        b + ": a halfspace polytope inside");
    // containment of polytopes and intervals
    check(H.contains(Polytope::empty(2)) && !Polytope::empty(2).contains(H),
          b + ": empty is inside everything");
    check(Polytope::inf(2).contains(H) && !H.contains(Polytope::inf(2)), b + ": R^n");
    check(Polytope(Tensor({{1.0}, {4.0}})).contains(Interval(vec({2.0}), vec({3.0}))),
          b + ": 1D: an interval");
    check(H.contains(Interval::empty(2)), b + ": the empty interval");
    check(H.contains(H) &&
              Polytope(Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}})).contains(H),
          b + ": a set contains itself");
}

/// The table holds the pairs of a polytope with a constrained zonotope, a bundle, an ellipsoid and
/// a capsule: exact by the support functions along the rows, as for a zonotope.
void table(const std::string &b) {
    const Polytope H = Polytope(Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}}),
                                vec({1.0, 1.0, 0.0, 0.0}));
    const Zonotope in(vec({0.5, 0.5}), Tensor::eye(2) * 0.3),
        out(vec({1.0, 1.0}), Tensor::eye(2) * 0.3);
    check(contains(H, in) && !contains(H, out), b + ": a zonotope");
    check(contains(H, ConZonotope(in)) && !contains(H, ConZonotope(out)),
          b + ": a constrained zonotope");
    check(contains(H, ZonoBundle({in, in})) && !contains(H, ZonoBundle({out, out})),
          b + ": a bundle");
    check(contains(H, Ellipsoid(vec({0.5, 0.5}), Tensor::eye(2) * 0.01)) &&
              !contains(H, Ellipsoid(vec({1.0, 1.0}), Tensor::eye(2) * 0.01)),
          b + ": an ellipsoid");
    check(contains(H, Capsule(vec({0.5, 0.5}), vec({0.1, 0.0}), 0.1)) &&
              !contains(H, Capsule(vec({1.0, 1.0}), vec({0.1, 0.0}), 0.1)),
          b + ": a capsule");
}

/// Capsules and constrained polynomial zonotopes by bounds rounded up: touching a face is held,
/// beyond it by one bit not; the constraints are left out, which can only refuse.
void directed_bounds(const std::string &b) {
    const Polytope H = Polytope(Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}}),
                                vec({1.0, 1.0, 0.0, 0.0}));
    check(H.contains(Capsule(vec({0.5, 0.5}), vec({0.5, 0.0}), 0.0)), b + ": a capsule touching");
    check(!H.contains(Capsule(vec({0.5, 0.5}), vec({0.5, 0.0}), 0x1p-53)),
          b + ": a capsule beyond a face by less than a rounding");
    check(H.contains(Capsule::empty(2)), b + ": the empty capsule");
    const Polytope line(Tensor({{1.0}, {-1.0}}), vec({1.0, 0.0}));
    check(line.contains(Capsule(vec({0.5}), vec({0.25}), 0.25)) &&
              !line.contains(Capsule(vec({0.5}), vec({0.25}), 0.5)),
          b + ": a capsule in one dimension");
    // two factors with alpha1 = alpha2: over the constraints x2 = x1 - 0.5 stays, the box is not
    const PolyLevelSet equal(Tensor({{1.0, -1.0}}), vec({0.0}), Exponents{{1, 0}, {0, 1}}, 2);
    const auto at = [&equal](double r) {
        return ConPolyZono(PolyZonotope(vec({0.5, 0.5}), Tensor({{r, 0.0}, {0.0, r}}),
                                        Tensor::zeros({0, 2}), Exponents{{1, 0}, {0, 1}}, {1, 2}),
                           equal);
    };
    check(H.contains(at(0.5)), b + ": a constrained polynomial zonotope touching");
    check(!H.contains(at(0.75)), b + ": a constrained polynomial zonotope beyond");
}

/// What is refused: the method, shapes, 'approx' for other sets; checks off.
void refusals() {
    const Polytope H = Polytope(Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}}),
                                vec({1.0, 1.0, 0.0, 0.0}));
    check(test::raises([&] { H.contains(vec({0.0, 0.0}), "nope"); }, Error::no_specific_alg),
          "contains: an unknown method");
    check(test::raises([&] { H.contains(vec({0.0})); }, Error::dimension_mismatch),
          "contains: the point has the dimension of the set");
    check(test::raises([&] { H.contains(Interval(vec({0.0}), vec({1.0}))); },
                       Error::dimension_mismatch),
          "contains: the set has the dimension of the polytope");
    check(test::raises([&] { H.contains(H, "approx"); }, Error::not_supported),
          "contains: approx needs a zonotope or an interval");
    check(test::raises(
              [&] {
                  Polytope(Tensor::ones({2, 1, 2}), Tensor::ones({2, 1})).contains(vec({0.0, 0.0}));
              },
              Error::not_supported),
          "contains: a batch of polytopes");
    ChecksScope off(false);
    // the same with the checks off
    check(H.contains(vec({0.5, 0.5})), "contains: the same with the checks off");
}

/// Samples are contained, probes beyond the interval are not, the vertex route agrees with the
/// halfspace route, and a polytope contains the intervals of its inner scaling.
void properties(const std::string &b) {
    Rng rng(4);
    for (const int n : {2, 3}) {
        const Polytope Q = test::random_polytope(rng, n, 2 * n);
        check(Q.contains(test::sample_points(Q, rng, 30)).all(),
              b + ": samples, " + std::to_string(n) + "D");
        check(!Q.contains(Q.interval().sup() + 0.5),
              b + ": beyond the interval, " + std::to_string(n) + "D");
        const Tensor points = test::sphere_points(rng, n, n + 3);
        const Polytope V(points), H(V.constraints().A, V.constraints().b);
        bool same = true;
        for (int k = 0; k < 30; ++k) {
            std::vector<double> x(static_cast<std::size_t>(n));
            rng.uniform(x.data(), x.size(), -1.2, 1.2);
            const Tensor p = vec(x);
            same = same && V.contains(p) == H.contains(p);
        }
        check(same, b + ": vertices and halfspaces agree, " + std::to_string(n) + "D");
        const Interval inner(Q.center() - 0.05, Q.center() + 0.05);
        // a small interval about the center
        check(Q.contains(inner),
              b + ": a small interval about the center, " + std::to_string(n) + "D");
    }
}

/// Stated property: operands of two dtypes are refused, for points and sets, although the exact
/// tests read the numbers on the host; also inside another operation, where inputs are not checked.
void operands_that_do_not_mix(const std::string &b) {
    const Polytope P = test::square_h();
    const Tensor x = test::vec({0.0, 0.0}).to(DType::float32);
    const Interval I(x, x);
    check(test::raises([&] { P.contains(x); }, Error::wrong_value), b + ": a point");
    check(test::raises([&] { P.contains(I); }, Error::wrong_value), b + ": an interval");
    const InputChecks outer;
    check(test::raises([&] { P.contains(I); }, Error::wrong_value), b + ": a nested call");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        properties(b);
        directed_bounds(b);
        points(b);
        aux_sets(b);
        table(b);
        operands_that_do_not_mix(b);
    });
    refusals();
    return test::finish("polytope contains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
