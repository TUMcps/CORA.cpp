// test_ellipsoid_contains_ellipsoid - Ellipsoid::contains of an ellipsoid
//
// Hand cases: a ball of radius 2 holds the unit ball shifted by 0.5 and not by 2; a segment holds a
// shorter one on its line and no set that leaves the line. The stated property on random ellipsoids
// in the plane: the squared scaling of the larger one is the largest norm of the points of the
// smaller one, and the ellipsoid scaled by it holds the boundary points while a smaller scaling
// does not.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/contains_.m
// CORA: contSet/@ellipsoid/private/priv_containsEllipsoid.m
// PROPERTY: contSet/@ellipsoid/private/priv_containsEllipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "ellipsoid_testing.h"
#include "sets/ellipsoid/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed containments and scalings.
void contains_hand_cases(const std::string &b) {
    const Ellipsoid big(Tensor({{4.0, 0.0}, {0.0, 4.0}})), unit(vec({0.5, 0.0}), Tensor::eye(2));
    check(big.contains(unit) && !big.contains(Ellipsoid(vec({2.0, 0.0}), Tensor::eye(2))),
          b + ": a ball in a ball");
    check(std::abs(priv_contains_ellipsoid_scaling(big, unit) - 0.5625) < 1e-9,
          b + ": the squared scaling is 1.5^2 / 4");
    check(big.contains(big) && !unit.contains(big), b + ": an ellipsoid and itself");
    const Ellipsoid seg(Tensor({{4.0, 0.0}, {0.0, 0.0}})),
        shorter(vec({0.5, 0.0}), Tensor({{1.0, 0.0}, {0.0, 0.0}}));
    check(seg.contains(shorter) && !shorter.contains(seg), b + ": segments on one line");
    check(!seg.contains(Ellipsoid(vec({0.0, 0.1}), Tensor({{0.01, 0.0}, {0.0, 0.0}}))),
          b + ": a segment off the line");
    check(priv_contains_ellipsoid_scaling(seg, big) == std::numeric_limits<double>::infinity(),
          b + ": a ball is not in the affine hull of a segment");
    check(big.contains(Ellipsoid::empty(2)), b + ": the empty ellipsoid");
}

/// The scaling is the largest norm of the boundary points, tight from both sides.
void contains_property(const std::string &b) {
    Rng rng(11);
    for (int k = 0; k < 8; ++k) {
        const Ellipsoid E1 = test::random_ellipsoid(rng, 2), E2 = test::random_ellipsoid(rng, 2);
        const double rho = priv_contains_ellipsoid_scaling(E1, E2);
        const Tensor P = test::ellipsoid_points(E2, rng, 6000, true);
        const std::vector<double> norms = test::norms_of(E1, P);
        const double largest = *std::max_element(norms.begin(), norms.end());
        check(largest * largest <= rho * (1.0 + 1e-6) && largest * largest >= 0.97 * rho,
              b + ": the squared scaling is the largest squared norm of the boundary");
        check(E1.contains(E2) == (rho <= 1.0 + 1e-9), b + ": contains is rho <= 1");
        const Ellipsoid scaled(E1.q(), E1.Q() * (rho * 1.001));
        check(test::all_inside(scaled, P, 1e-6) &&
                  !test::all_inside(Ellipsoid(E1.q(), E1.Q() * (rho * 0.97)), P, 1e-9),
              b + ": the scaled ellipsoid holds the boundary, a smaller one does not");
    }
}

/// A batch is refused; the answer is the same with the checks off.
void checks_and_their_switch() {
    const Ellipsoid big(Tensor({{4.0, 0.0}, {0.0, 4.0}})), unit(vec({0.5, 0.0}), Tensor::eye(2));
    check(test::raises([&] { big.contains(Ellipsoid(Tensor::zeros({2, 2, 2}))); },
                       Error::not_supported),
          "contains: a batch");
    check(test::raises([&] { big.contains(Ellipsoid(Tensor::eye(3))); }, Error::dimension_mismatch),
          "contains: dimension");
    const bool on = big.contains(unit);
    ChecksScope off(false);
    check(big.contains(unit) == on, "contains: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        contains_hand_cases(b);
        contains_property(b);
    });
    checks_and_their_switch();
    return test::finish("ellipsoid contains (ellipsoids)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
