// test_ellipsoid_zonotope - Ellipsoid zonotope: the parallelotope around or inside an ellipsoid

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/zonotope.m
// CORA: contSet/@ellipsoid/private/priv_encParallelotope.m
// CORA: contSet/@ellipsoid/private/priv_inscParallelotope.m
// CORA: contSet/@ellipsoid/private/priv_encZonotope.m
// CORA: contSet/@ellipsoid/private/priv_inscZonotope.m
// PROPERTY: contSet/@ellipsoid/private/priv_encZonotope.m
// PROPERTY: contSet/@ellipsoid/private/priv_inscZonotope.m
// PROPERTY: contSet/@ellipsoid/zonotope.m
// PROPERTY: contSet/@ellipsoid/private/priv_encParallelotope.m
// PROPERTY: contSet/@ellipsoid/private/priv_inscParallelotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "ellipsoid_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: the symmetric root as generators, scaled for the inner one; a point; degenerate.
void zonotope_known(const std::string &b) {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    const Zonotope Z = E.zonotope();
    check(close(Z.center().expand_dims(-1), {1, 2}, 0) &&
              close(Z.generators().matrix_transpose(), {2, 0, 0, 1}, 1e-13),
          b + ": sqrt(Q)");
    check(close(E.zonotope("inner:box").generators().matrix_transpose(),
                {2 / std::sqrt(2.0), 0, 0, 1 / std::sqrt(2.0)}, 1e-13),
          b + ": inner");
    // a full ellipsoid: the symmetric root; a flat one and a point
    const Ellipsoid R(Tensor({{2.0, 1.0}, {1.0, 2.0}}));
    const Tensor G = R.zonotope().generators().matrix_transpose();
    check(close(G.matmul(G.matrix_transpose()), R.Q(), 1e-12) &&
              close(G, G.matrix_transpose(), 1e-12),
          b + ": G is the symmetric root");
    const Ellipsoid flat(vec({0.0, 0.0}), Tensor({{1.0, 1.0}, {1.0, 1.0}}), 1e-6);
    check(flat.zonotope().generators().matrix_transpose().shape() == Shape({2, 1}),
          b + ": rank 1 gives one generator");
    check((Ellipsoid(Tensor::zeros({2, 2})).zonotope()).generators().matrix_transpose().shape() ==
              Shape({2, 0}),
          b + ": a point has no generator");
}

/// Stated property: the outer zonotope holds the boundary points, the inner one lies in the
/// ellipsoid.
void zonotope_property(const std::string &b) {
    Rng rng(113);
    for (int k = 0; k < 4; ++k) {
        const Ellipsoid E = test::random_ellipsoid(rng, 3);
        check(E.zonotope().contains(test::ellipsoid_points(E, rng, 12, true), "exact", 1e-8).all(),
              b + ": outer holds the points");
        const Zonotope inner = E.zonotope("inner:box");
        check(test::all_inside(E, inner.rand_point(30, "extreme", rng), 1e-8),
              b + ": inner corners are inside");
    }
}

/// The norm modes: the regular hexagon around and inside the unit circle, then random ellipsoids,
/// also flat ones; more generators are tighter.
void norm_modes(const std::string &b) {
    // the support function of three unit vectors 60 degrees apart is between sqrt(3) and 2
    const Ellipsoid circle(Tensor::eye(2));
    const Zonotope inside = circle.zonotope("inner:norm", 3);
    check(std::abs(inside.norm(Tensor::Norm::two, "exact").item() - 1.0) < 1e-12 &&
              inside.generators().shape() == Shape({3, 2}),
          b + ": it touches the circle from inside");
    check(std::abs(circle.zonotope("outer:norm", 3).minnorm().first.item() - 1.0) < 1e-12,
          b + ": and from outside");
    check(close(circle.zonotope("outer:norm").generators(), circle.zonotope().generators(), 1e-14),
          b + ": as many generators as dimensions give the box");
    // CORA's generators, one per row here
    const Ellipsoid F(Tensor({{4.0, 1.0}, {1.0, 2.0}}));
    check(close(F.zonotope("outer:norm", 3).generators(),
                {0.719720, 0.777182, -1.141846, -0.171816, 0.422126, -0.605366}, 1e-6) &&
              close(F.zonotope("inner:norm", 3).generators(),
                    {0.623296, 0.673059, -0.988868, -0.148797, 0.365572, -0.524262}, 1e-6) &&
              close(F.zonotope("inner:norm_bnd", 4).generators(),
                    {0.686273, 0.284264, 0.364792, 0.491861, -0.170379, 0.411332, -0.605745,
                     0.089851},
                    1e-5),
          b + ": CORA's generators");
    Rng rng(127);
    for (int64_t n = 2; n <= 4; ++n) {
        const Ellipsoid E = test::random_ellipsoid(rng, n);
        const Zonotope around = E.zonotope("outer:norm", 3 * n + 1);
        check(around.contains(test::ellipsoid_points(E, rng, 40, true), "exact", 1e-8).all(),
              b + ": outer:norm holds the points");
        double before = 0.0;
        for (const int64_t m : {n + 1, 2 * n + 2, 3 * n + 2}) {
            // the exact norm and its bound
            for (const char *method : {"inner:norm", "inner:norm_bnd"}) {
                const Zonotope Z = E.zonotope(method, m);
                check(Z.generators().shape()[0] == m &&
                          test::all_inside(E, Z.rand_point(40, "extreme", rng), 1e-8),
                      b + ": inner corners are inside");
            }
            before = std::max(before, E.zonotope("inner:norm", m).volume().item());
        }
        check(before > E.zonotope("inner:box").volume().item(), b + ": better than the box");
    }
    // a flat one in its plane
    const Ellipsoid flat(Tensor({{1.0, 1.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 0.0, 4.0}}));
    const Zonotope Z = flat.zonotope("outer:norm", 5);
    check(Z.contains(test::ellipsoid_points(flat, rng, 20, true), "exact", 1e-8).all() &&
              Z.generators().matrix_rank() == 2,
          b + ": a flat ellipsoid");
}

/// The mode without an algorithm, the empty ellipsoid, a bad mode and a batch are refused; checks
/// off works.
void checks_and_their_switch() {
    const Ellipsoid E(Tensor::eye(2));
    check(test::raises([&] { E.zonotope("outer:norm_bnd", 3); }, Error::not_supported),
          "zonotope: outer:norm_bnd");
    check(test::raises([&] { E.zonotope("outer:norm", 1); }, Error::wrong_value),
          "zonotope: one direction does not span the plane");
    check(test::raises([&] { E.zonotope("outer:cube"); }, Error::wrong_value),
          "zonotope: unknown mode");
    check(test::raises([&] { E.zonotope("outer:box", 0); }, Error::wrong_value),
          "zonotope: generators");
    check(test::raises([] { Ellipsoid::empty(2).zonotope(); }, Error::empty_set),
          "zonotope: empty");
    ChecksScope off(false);
    check(E.zonotope().dim() == 2, "zonotope: works with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        zonotope_known(b);
        zonotope_property(b);
        norm_modes(b);
    });
    checks_and_their_switch();
    return test::finish("ellipsoid zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
