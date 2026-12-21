// test_dynamics_set_points - the points of a set for the samplings of simulate_random
//
// Seeded properties of priv_set_points: for every class that has extreme points (Zonotope,
// Interval, ConZonotope, Ellipsoid, Capsule, Polytope) the N points are the rows of an (N, n)
// tensor inside the set, the extreme ones of a zonotope and of an interval at their corners; the
// points inside lie in the set; a class without extreme points raises Error::not_supported; the
// same seed repeats the points.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the samplings of simulateRandom over the classes of a set

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/dynamics/private/priv_simulate_random.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int64_t kN = 12;

/// The box [-1, 1] x [-1, 3] as a zonotope.
Zonotope box() { return Zonotope(Tensor({0.0, 1.0}), Tensor({{1.0, 0.0}, {0.0, 2.0}})); }

/// Whether P (N, 2) has N rows and every row lies in S, up to the tolerance.
bool rows_in(const ContSet &S, const Tensor &P, int64_t N) {
    return P.ndim() == 2 && P.shape()[0] == N && P.shape()[1] == 2 &&
           S.contains(P, "exact", 1e-9).all();
}

/// Extreme and inner points of one set: shape, membership and the repeat of a seed.
void points_of(const std::string &what, const ContSet &S, const Set &wrapped) {
    for (const bool extreme : {true, false}) {
        const std::string tag = what + (extreme ? ": extreme" : ": inside");
        // 1. the same seed, the same points
        Rng a(7), b(7);
        const Tensor P = dynamics::priv::priv_set_points(wrapped, kN, extreme, a);
        const Tensor Q = dynamics::priv::priv_set_points(wrapped, kN, extreme, b);
        // 2. N rows, each in the set
        check(rows_in(S, P, kN), tag + ": N rows inside the set");
        check(test::close(P, Q, 0.0), tag + ": the same seed repeats the points");
    }
}

/// The extreme points of a box are its corners.
void corners() {
    Rng rng(3);
    const Tensor P = dynamics::priv::priv_set_points(Set(box()), 20, true, rng);
    const std::vector<double> x = P.data();
    bool ok = x.size() == 40;
    for (std::size_t r = 0; ok && r < 20; ++r) {
        ok = std::abs(std::abs(x[2 * r]) - 1.0) < 1e-12 &&
             std::abs(std::abs(x[2 * r + 1] - 1.0) - 2.0) < 1e-12;
    }
    check(ok, "the extreme points of a box are corners");
}

/// A set of a class without extreme points raises.
void unsupported() {
    const PolyZonotope PZ(Tensor({0.0, 0.0}), Tensor({{1.0, 0.5}}), Tensor::zeros({0, 2}), {{1}},
                          {1});
    Rng rng(1);
    check(test::raises([&] { (void)dynamics::priv::priv_set_points(Set(PZ), 3, true, rng); },
                       Error::not_supported),
          "extreme points of a polynomial zonotope are not supported");
    // the points inside are the set's own
    const Tensor P = dynamics::priv::priv_set_points(Set(PZ), 3, false, rng);
    check(P.ndim() == 2 && P.shape()[0] == 3 && P.shape()[1] == 2,
          "inner points of a polynomial zonotope");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Zonotope Z = box();
        const Interval I(test::vec({-1.0, -2.0}), test::vec({3.0, 1.0}));
        const ConZonotope CZ(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.5, 0.5}}),
                             Tensor({{1.0, 1.0, 1.0}}), test::vec({0.5}));
        const Ellipsoid E(Tensor({1.0, 0.0}), Tensor({{0.5, 0.1}, {0.1, 0.2}}));
        const Capsule C(Tensor({0.0, 0.0}), Tensor({1.0, 0.5}), 0.3);
        const Polytope P(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                         test::vec({1.0, 1.0, 2.0, 0.5}));
        points_of(b + ": Zonotope", Z, Set(Z));
        points_of(b + ": Interval", I, Set(I));
        points_of(b + ": ConZonotope", CZ, Set(CZ));
        points_of(b + ": Ellipsoid", E, Set(E));
        points_of(b + ": Capsule", C, Set(C));
        points_of(b + ": Polytope", P, Set(P));
        corners();
        unsupported();
    });
    return test::finish("set points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
