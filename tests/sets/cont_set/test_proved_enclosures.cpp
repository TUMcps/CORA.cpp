// test_proved_enclosures - sets that are proved to hold what they were computed around
//
// While the programs are checked, unions of ellipsoids, the ellipsoids of zonotopes and capsules
// and the sets around points are the same as without the check up to rounding, and hold the points
// of what they enclose. Random sets of several sizes and scales, and clouds on a line.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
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
            }
        }
    }
    return test::finish("test_proved_enclosures");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
