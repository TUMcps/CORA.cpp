// test_poly_zonotope_polytope - PolyZonotope polytope: the corner hull and the template polytope
//
// Both polytopes contain random points of the set; the template polytope has two halfspaces per
// direction; a zero direction is refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/polytope.m
// PROPERTY: contSet/@polyZonotope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "poly_zonotope_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(11);
        const PolyZonotope P = test::random_poly(rng, 2);
        const Tensor pts = test::sample(P, rng, 40);
        const Polytope H = P.polytope();
        check(H.contains(pts, "exact", 1e-8).all(), b + ": the corner hull holds the set");
        check(Polytope(P).contains(pts, "exact", 1e-8).all(), b + ": the conversion forwards");
        const Tensor D = Tensor::from_data({1.0, 0.0, 0.0, 1.0, 1.0, 1.0}, {3, 2});
        const Polytope T = P.polytope(D);
        check(T.contains(pts, "exact", 1e-8).all(), b + ": the template polytope holds the set");
        check(test::raises([&] { P.polytope(Tensor::zeros({1, 2})); }, Error::wrong_value),
              b + ": a zero direction");
        check(test::raises([&] { P.polytope(Tensor::zeros({1, 3})); }, Error::wrong_value),
              b + ": wrong dimension");
    });
    const PolyZonotope P = test::sample_poly();
    ChecksScope off(false);
    check(P.polytope().dim() == 2, "polytope: valid, checks off");
    return test::finish("poly_zonotope polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
