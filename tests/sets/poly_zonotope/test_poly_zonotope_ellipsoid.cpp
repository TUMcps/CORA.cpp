// test_poly_zonotope_ellipsoid - PolyZonotope ellipsoid: an enclosing ellipsoid by every bound
//
// Every method gives an ellipsoid that contains random points of the set; an unknown method is
// refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/ellipsoid.m
// PROPERTY: contSet/@polyZonotope/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "poly_zonotope_testing.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(13);
        const PolyZonotope P = test::random_poly(rng, 2);
        const Tensor pts = test::sample(P, rng, 40);
        for (const std::string m : {"bernstein", "bnb", "bnbAdv", "interval", "split"}) {
            check(P.ellipsoid(m).contains(pts, "exact", 1e-8).all(), b + ": " + m + " encloses");
        }
        check(Ellipsoid(P).contains(pts, "exact", 1e-8).all(), b + ": the conversion forwards");
        check(test::raises([&] { P.ellipsoid("globOpt"); }, Error::wrong_value),
              b + ": an unknown method");
    });
    const PolyZonotope P = test::sample_poly();
    ChecksScope off(false);
    check(P.ellipsoid("interval").dim() == 2, "ellipsoid: valid, checks off");
    return test::finish("poly_zonotope ellipsoid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
