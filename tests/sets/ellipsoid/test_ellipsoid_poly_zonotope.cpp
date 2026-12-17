// test_ellipsoid_poly_zonotope - Ellipsoid::poly_zonotope and PolyZonotope(Ellipsoid)
//
// The stated property on random ellipsoids: the interval and the support functions of the
// polynomial zonotope hold those of the ellipsoid, and the constructor forwards; an empty
// ellipsoid has none, and the answer is the same with the checks off.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/polyZonotope.m
// PROPERTY: contSet/@ellipsoid/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "ellipsoid_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The polynomial zonotope holds the ellipsoid: interval and support functions.
void poly_zonotope_property(const std::string &b) {
    Rng rng(4);
    for (const int64_t n : {2, 3}) {
        const Ellipsoid E = test::random_ellipsoid(rng, n);
        const PolyZonotope poly = E.poly_zonotope();
        // 1. the interval encloses that of the ellipsoid
        const Interval box = poly.interval(), exact = E.interval();
        check((box.inf() - exact.inf()).max().item() <= 1e-8 &&
                  (exact.sup() - box.sup()).max().item() <= 1e-8,
              b + ": the interval holds that of the ellipsoid");
        // 2. the support functions are at least those of the ellipsoid
        bool outer = true;
        const Tensor D = test::normal_matrix(rng, 12, n);
        for (int64_t i = 0; i < 12; ++i) {
            const Tensor d = D.slice(0, i, i + 1).reshape({n});
            outer = outer && poly.support_function(d).item() >= E.support_function(d).item() - 1e-8;
        }
        check(outer, b + ": the support functions are larger");
        check(PolyZonotope(E).dim() == n, b + ": the constructor forwards");
    }
}

/// An empty ellipsoid has no conversion; the answer is the same with the checks off.
void checks_and_their_switch() {
    check(test::raises([&] { Ellipsoid::empty(2).poly_zonotope(); }, Error::empty_set),
          "poly_zonotope: empty");
    const Ellipsoid E(Tensor::eye(2));
    const Tensor on = E.poly_zonotope().center();
    ChecksScope off(false);
    check(close(E.poly_zonotope().center(), on, 0), "poly_zonotope: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { poly_zonotope_property(b); });
    checks_and_their_switch();
    return test::finish("ellipsoid poly_zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
