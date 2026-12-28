// test_spectra_shadow_cart_prod - the Cartesian product
//
//   HAND       an interval times an ellipse: every pair of points and no other; with other classes
//   in
//              either order
//   ERROR      a class that does not convert

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/cartProd_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/spectra_shadow/spectra_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The interval [lo, hi].
SpectraShadow aux_line(double lo, double hi) {
    return SpectraShadow(Interval(vec({lo}), vec({hi})));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const SpectraShadow E(Ellipsoid(vec({0.0, 0.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}})));
    const SpectraShadow P = aux_line(1, 2).cart_prod(E);
    check(P.dim() == 3 && test::holds(P, {-1.0, 2.0, 0.0}) && !test::holds(P, {-1.1, 0.0, 0.0}) &&
              !test::holds(P, {1.0, 2.0, 0.1}) &&
              close(test::point(P, {-1.0, 2.0, 0.0}), {1.0, 2.0, 0.0}),
          "the pairs");
    // the generic entry converts the other set
    const Interval I(vec({5.0}), vec({6.0}));
    const Set left = cart_prod(I, E), right = cart_prod(E, I);
    check(close(test::point(left.as<SpectraShadow>(), {-1.0, 0.0, 1.0}), {5.0, 0.0, 1.0}) &&
              close(test::point(right.as<SpectraShadow>(), {0.0, 1.0, -1.0}), {0.0, 1.0, 5.0}),
          "with an interval on either side");
    check(test::raises([&] { cart_prod(E, PolyZonotope(Zonotope(vec({0.0}), Tensor({{1.0}})))); },
                       Error::noops),
          "refused: a polynomial zonotope");
    ChecksScope off(false);
    check(aux_line(0, 1).cart_prod(E).dim() == 3, "valid with checks off");
    return test::finish("spectra_shadow cart_prod");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
