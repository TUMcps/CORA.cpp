// test_zono_bundle_linear_programs_property - emptiness of a bundle and containment in a zonotope
//
// On seeded random zonotopes in the plane: a bundle of two zonotopes that share a sampled point is
// not empty, one whose members are separated along a direction (the supports do not meet) is empty,
// and a constrained zonotope without constraints lies in a zonotope exactly when all its vertices
// (enumerated, an independent reference) satisfy the halfspaces of the zonotope, a copy shrunk
// into the zonotope and a shifted copy being the two clear cases.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/zonoBundle/linear_programs
// PROPERTY: coracpp/zonoBundle/common_point

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zono_bundle/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random zonotope in the plane around the origin with a few generators.
Zonotope plane_zonotope(Rng &rng, int64_t generators) {
    const Zonotope Z = Zonotope::generate_random(rng, 2, std::nullopt, generators);
    return Zonotope(Tensor::zeros({2}), Z.generators());
}

/// The same zonotope moved by the vector s.
Zonotope moved(const Zonotope &Z, const std::vector<double> &s) {
    return Zonotope(Z.center() + Tensor::from_data(s, {2}), Z.generators());
}

/// The largest amount by which a vertex of A leaves the halfspaces of B (negative: all inside).
double leaving(const Zonotope &A, const Zonotope &B) {
    const Polytope P = B.polytope();
    const std::vector<double> a = P.A().data(), b = P.b().data(), v = A.vertices().data();
    double worst = -1e300;
    for (size_t p = 0; p < v.size() / 2; ++p) {
        for (size_t k = 0; k < b.size(); ++k) {
            worst = std::max(worst, a[2 * k] * v[2 * p] + a[2 * k + 1] * v[2 * p + 1] - b[k]);
        }
    }
    return worst;
}

/// The bundles: sharing a point is not empty, separation along a direction is empty.
void bundles(Rng &rng) {
    for (int rep = 0; rep < 12; ++rep) {
        const Zonotope A = moved(plane_zonotope(rng, 2 + rep % 3), rng.uniform(2, -1.0, 1.0));
        const Zonotope B0 = plane_zonotope(rng, 2 + (rep + 1) % 3);
        // B moved so that a sampled point of A is its center: the point is in both
        const std::vector<double> p = A.rand_point(1, "standard", rng).data();
        const ZonoBundle shared({A, moved(B0, p)});
        check(!priv_bundle_is_empty(shared),
              "bundle: two zonotopes with a common point are not empty");
        // B moved far along a direction: the supports along it are apart
        const std::vector<double> d = test::random_direction(rng, 2);
        const double gap = test::support(A, d) + test::support(B0, {-d[0], -d[1]}) + 1.0;
        const double norm = std::sqrt(d[0] * d[0] + d[1] * d[1]);
        const std::vector<double> shift = {d[0] / (norm * norm) * gap, d[1] / (norm * norm) * gap};
        const ZonoBundle apart({A, moved(B0, shift)});
        check(priv_bundle_is_empty(apart),
              "bundle: zonotopes separated along a direction are empty");
    }
}

/// The containment of a constrained zonotope in a zonotope against the vertices.
void containment(Rng &rng) {
    int inside = 0, outside = 0;
    for (int rep = 0; rep < 30; ++rep) {
        const Zonotope B = plane_zonotope(rng, 3 + rep % 3);
        const Zonotope Z0 = plane_zonotope(rng, 2 + rep % 2);
        // alternately a small and a large copy, moved a little
        const Zonotope A =
            moved(Zonotope(Z0.center(), Z0.generators() * (rep % 2 == 0 ? 0.15 : 1.2)),
                  rng.uniform(2, -0.3, 0.3));
        const ConZonotope CA(A.center(), A.generators());
        const double margin = leaving(A, B);
        if (std::abs(margin) < 1e-6) {
            continue;
        }
        const bool in = priv_con_zonotope_in_zonotope(CA, B, 1e-9);
        check(in == (margin < 0),
              "containment: the verdict is that of the enumerated vertices, off by " +
                  std::to_string(margin));
        (margin < 0 ? inside : outside)++;
        // a copy shrunk into B is inside, and the same copy moved away is not
        const Zonotope small(Tensor::zeros({2}), B.generators() * 0.5);
        check(
            priv_con_zonotope_in_zonotope(ConZonotope(small.center(), small.generators()), B, 1e-9),
            "containment: half of B lies in B");
        const Zonotope away = moved(small, {100.0, 100.0});
        check(
            !priv_con_zonotope_in_zonotope(ConZonotope(away.center(), away.generators()), B, 1e-9),
            "containment: half of B moved far away does not");
    }
    check(inside > 3 && outside > 3, "containment: both answers occur on the draws");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(38);
    bundles(rng);
    containment(rng);
    return test::finish("zono_bundle linear programs property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
