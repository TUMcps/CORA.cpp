// test_proved_enclosures - sets that are proved to hold what they were computed around
//
// While the programs are checked, unions of ellipsoids, the ellipsoids of zonotopes and capsules
// and the sets around points are the same as without the check up to rounding, and hold the points
// of what they enclose; unions and conversions of (constrained) zonotopes may be larger, and
// differences smaller. Random sets of several sizes and scales, and clouds on a line.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A normal matrix (rows, cols) times the scale.
Tensor aux_matrix(Rng &rng, int64_t rows, int64_t cols, double scale = 1.0) {
    return Tensor::from_data(rng.normal(std::size_t(rows * cols), scale), {rows, cols});
}

Tensor aux_vector(Rng &rng, int64_t n, double scale = 1.0) {
    return Tensor::from_data(rng.normal(std::size_t(n), scale), {n});
}

/// The ellipsoid is the same while it is proved, up to a share of 1e-5, and holds the points.
void aux_same(const std::string &what, const Tensor &points, const std::function<Ellipsoid()> &f) {
    const Ellipsoid plain = f();
    const double size = 1.0 + plain.Q().abs().max().item() + plain.q().abs().max().item();
    try {
        const LinProgCheckScope checked("on");
        const Ellipsoid E = f();
        check(test::close(E.Q(), plain.Q(), 1e-5 * size) &&
                  test::close(E.q(), plain.q(), 1e-5 * size),
              what + ": the same ellipsoid");
        const LinProgCheckScope off("off");
        check(E.contains(points, "exact", 1e-9).all(), what + ": it holds the points");
    } catch (const std::exception &e) {
        check(false, what + ": " + e.what());
    }
}

/// While they are proved, the sets of f hold the points, if given, and are no larger than `growth`
/// times those without the check.
void aux_boxed(const std::string &what, double growth, const std::optional<Tensor> &points,
               const std::function<ConZonotope()> &f) {
    const Interval plain = f().interval();
    try {
        const LinProgCheckScope checked("on");
        const ConZonotope R = f();
        const LinProgCheckScope off("off");
        const double size = 1.0 + (points ? points->abs().max().item() : 0.0);
        check(!points || R.contains(*points, "exact", 1e-6 * size).all(),
              what + ": it holds the points");
        const Tensor most = plain.ball_radius() * growth;
        check(R.interval().ball_radius().item() <= most.item() + 1e-6 * size,
              what + ": not much larger");
    } catch (const std::exception &e) {
        check(false, what + ": " + e.what());
    }
}

/// Ellipsoids around ellipsoids, zonotopes and capsules.
void aux_ellipsoids(const std::string &what, Rng &rng, int64_t n, double scale) {
    const auto random = [&] {
        const Tensor A = aux_matrix(rng, n, n, scale);
        return Ellipsoid(aux_vector(rng, n, scale),
                         A.matmul(A.matrix_transpose()) + Tensor::eye(n) * (0.01 * scale * scale));
    };
    const Ellipsoid E1 = random(), E2 = random(), E3 = random();
    const Tensor points =
        Tensor::concat({E1.rand_point(5, "extreme", rng), E2.rand_point(5, "extreme", rng)}, 0);
    aux_same(what + ": union", points, [&] { return E1.unite(E2); });
    aux_same(what + ": union of three", points, [&] { return E1.unite({E2, E3}); });
    aux_same(what + ": hull", points, [&] { return E1.convex_hull(E2); });
    aux_same(what + ": enclosure", points, [&] { return E1.enclose(E2); });
    // around a zonotope and a parallelotope
    const Zonotope Z(aux_vector(rng, n, scale), aux_matrix(rng, n + 3, n, scale));
    const Zonotope P(Z.center(), aux_matrix(rng, n, n, scale));
    for (const std::string method : {"outer:norm_bnd", "outer:norm", "outer:exact"}) {
        aux_same(what + ": zonotope " + method, Z.rand_point(5, "extreme", rng),
                 [&] { return Z.ellipsoid(method); });
        aux_same(what + ": parallelotope " + method, P.rand_point(5, "extreme", rng),
                 [&] { return P.ellipsoid(method); });
    }
    const Capsule C(aux_vector(rng, n, scale), aux_vector(rng, n, scale), 0.3 * scale);
    aux_same(what + ": capsule", C.rand_point(5, "extreme", rng),
             [&] { return C.ellipsoid("outer"); });
}

/// The common points of an ellipsoid with another one and with a polytope, and a box around it.
void aux_intersections(const std::string &what, Rng &rng, int64_t n, double scale) {
    const auto random = [&](const Tensor &q) {
        const Tensor A = aux_matrix(rng, n, n, scale);
        return Ellipsoid(q,
                         A.matmul(A.matrix_transpose()) + Tensor::eye(n) * (0.01 * scale * scale));
    };
    // both hold the center of the first
    const Tensor q = aux_vector(rng, n, scale);
    const Ellipsoid E1 = random(q), E2 = random(q + aux_vector(rng, n, 0.05 * scale));
    const Tensor center = q.expand_dims(0);
    aux_same(what + ": intersection", center, [&] { return E1.intersect(E2, "outer"); });
    // rows beside the center, one of them far away
    const Tensor rows = aux_matrix(rng, 3, n);
    const Tensor beside = Tensor({0.1, 0.3, 1000.0}) * scale;
    const Polytope P(rows, rows.matmul(q.expand_dims(-1)).squeeze(-1) + beside);
    aux_same(what + ": polytope", center, [&] { return E1.intersect(P, "outer"); });
    aux_boxed(what + ": box", 1.0 + 1e-5, E1.rand_point(5, "extreme", rng),
              [&] { return ConZonotope(E1.zonotope()); });
}

/// Zonotopes and polygons around points: also of a cloud on a line.
void aux_clouds(const std::string &what, Rng &rng, int64_t n, double scale) {
    const Tensor points = aux_matrix(rng, 12, n, scale);
    const Tensor line = aux_matrix(rng, 6, 1, scale).matmul(aux_matrix(rng, 1, n));
    const auto held = [&](const std::string &name, const auto &f) {
        try {
            const LinProgCheckScope checked("on");
            f();
        } catch (const std::exception &e) {
            check(false, what + ": " + name + ": " + e.what());
        }
    };
    for (const Tensor &X : {points, line, points.slice(0, 0, 1)}) {
        for (const std::string method : {"maiga", "stursberg"}) {
            held("zonotope " + method, [&] {
                check(Zonotope::enclose_points(X, method).contains(X, "exact", 1e-7 * scale).all(),
                      what + ": the points in the zonotope");
            });
        }
        if (n == 2) {
            held("polygon", [&] {
                const Polygon P = Polygon::enclose_points(X);
                const LinProgCheckScope off("off");
                check(P.convex_hull().contains(X, "exact", 1e-9 * scale).all(),
                      what + ": the points in the polygon");
            });
        }
    }
}

/// Unions, intersections and zonotopes around constrained zonotopes; differences.
void aux_held_sets(const std::string &what, Rng &rng, int64_t n, double scale) {
    const auto random = [&](int64_t m, double size) {
        return Zonotope(aux_vector(rng, n, size), aux_matrix(rng, m, n, size));
    };
    const Zonotope Z1 = random(n + 1, scale), Z2 = random(n + 2, scale);
    const Tensor corners = Tensor::concat({Z1.corners(), Z2.corners()}, 0);
    for (const std::string method : {"linprog", "iterative", "parallelotope"}) {
        aux_boxed(what + ": union " + method, 2.5, corners,
                  [&] { return ConZonotope(Z1.unite(Z2, method)); });
    }
    const Zonotope near(Z1.center(), Z2.generators());
    aux_boxed(what + ": intersection", 1.5, Z1.center().expand_dims(0),
              [&] { return ConZonotope(Z1.intersect(near)); });
    // a constraint that the factors 0.3 hold
    const auto constrained = [&](int64_t p) {
        const Zonotope Z = random(n + 3, scale);
        const Tensor A = aux_matrix(rng, p, n + 3);
        return ConZonotope(Z.center(), Z.generators(), A,
                           A.matmul(Tensor::ones({n + 3, 1}) * 0.3).squeeze(-1));
    };
    const ConZonotope C1 = constrained(2), C2 = constrained(1);
    const Tensor V = C1.vertices();
    aux_boxed(what + ": zonotope", 1.5, V, [&] { return ConZonotope(C1.zonotope()); });
    aux_boxed(what + ": zonotope, reduced", 1.5, V,
              [&] { return ConZonotope(C1.zonotope("reduce")); });
    aux_boxed(what + ": union of constrained zonotopes", 4.0, V, [&] { return C1.unite(C2); });
    for (const std::optional<int64_t> kept :
         {std::optional<int64_t>(), std::optional<int64_t>(1)}) {
        aux_boxed(what + ": fewer constraints", 4.0, V,
                  [&] { return C1.reduce_constraints(kept); });
    }
    // the difference and the subtrahend add up to a part of the minuend
    const Zonotope S = random(2, 0.05 * scale);
    aux_boxed(what + ": difference", 1.0 + 1e-6, std::nullopt,
              [&] { return C1.mink_diff(S, "exact").as<ConZonotope>(); });
    aux_boxed(what + ": difference of zonotopes", 1.0 + 1e-6, std::nullopt,
              [&] { return ConZonotope(Z2.mink_diff(S, "inner")); });
}

/// Conversions and hulls of constrained zonotopes, bundles and polytopes.
void aux_conversions(const std::string &what, Rng &rng, int64_t n, double scale) {
    const double most = 1.0 + 1e-6;
    // a constraint that the factors 0.3 hold
    const Tensor A = aux_matrix(rng, 1, n + 2);
    const ConZonotope C(aux_vector(rng, n, scale), aux_matrix(rng, n + 2, n, scale), A,
                        A.matmul(Tensor::ones({n + 2, 1}) * 0.3).squeeze(-1));
    const Tensor V = C.vertices();
    aux_boxed(what + ": bundle", most, V, [&] { return C.zono_bundle().con_zonotope(); });
    const auto by_box = [](const Polytope &P) { return ConZonotope(P.interval().zonotope()); };
    aux_boxed(what + ": polytope", most, V, [&] { return by_box(C.polytope()); });
    // the hull and the tight enclosure of two bundles
    const auto random = [&] {
        return Zonotope(aux_vector(rng, n, scale), aux_matrix(rng, n + 1, n, scale));
    };
    const ZonoBundle B = ZonoBundle::from(random()), D = ZonoBundle::from(random());
    const Tensor corners =
        Tensor::concat({B.zonotopes().front().corners(), D.zonotopes().front().corners()}, 0);
    aux_boxed(what + ": hull of bundles", most, corners,
              [&] { return B.convex_hull(D).con_zonotope(); });
    aux_boxed(what + ": tight enclosure", most, corners,
              [&] { return B.enclose_tight(D, {Tensor::eye(n)}).con_zonotope(); });
    // a box cut by random rows, one of them twice
    const Tensor eye = Tensor::eye(n), rows = aux_matrix(rng, 3, n);
    const Polytope P(Tensor::concat({eye, eye * -1.0, rows, rows.slice(0, 0, 1) * 2.0}, 0),
                     Tensor::concat({Tensor::ones({2 * n}), Tensor({0.5, 0.75, 1.0, 1.5})}, 0) *
                         scale);
    const Tensor W = P.vertices();
    aux_boxed(what + ": zonotope of a polytope", most, W,
              [&] { return ConZonotope(P.zonotope()); });
    aux_boxed(what + ": bundle of a polytope", most, W,
              [&] { return P.zono_bundle().con_zonotope(); });
    aux_boxed(what + ": compact", most, W, [&] { return by_box(P.compact()); });
    aux_boxed(what + ": reduce", most, W, [&] { return by_box(P.reduce(2, "rand")); });
    const LinProgCheckScope checked("on");
    check(P.compact().A().size(0) < P.A().size(0), what + ": compact: a row less");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    for (std::uint64_t seed = 1; seed <= 4; ++seed) {
        Rng rng(seed);
        for (const int64_t n : {2, 3}) {
            for (const double scale : {0.01, 1.0, 100.0}) {
                const std::string what = "seed " + std::to_string(seed) +
                                         ", n = " + std::to_string(n) + ", scale " +
                                         std::to_string(scale);
                aux_ellipsoids(what, rng, n, scale);
                aux_clouds(what, rng, n, scale);
                aux_intersections(what, rng, n, scale);
                aux_held_sets(what, rng, n, scale);
                aux_conversions(what, rng, n, scale);
            }
        }
    }
    return test::finish("test_proved_enclosures");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
