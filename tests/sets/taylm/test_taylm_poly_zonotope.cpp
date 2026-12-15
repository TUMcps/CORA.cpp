// test_taylm_poly_zonotope - Taylm poly_zonotope: back to a polynomial zonotope
//
// The models of a random set map back to the same points at the same factor values; the
// constructor of PolyZonotope forwards; an empty list is refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/polyZonotope.m
// PROPERTY: contSet/@taylm/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/poly_zonotope/poly_zonotope_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(4);
        const PolyZonotope P = test::random_poly(rng, 2);
        const std::vector<Taylm> T = Taylm::from_poly_zonotope(P);
        const PolyZonotope R = Taylm::poly_zonotope(T);
        const double a1 = rng.uniform(-1.0, 1.0), a2 = rng.uniform(-1.0, 1.0);
        const std::vector<double> p = test::point(P, {{1, a1}, {2, a2}}, {0.5, -0.2});
        const std::vector<double> q = test::point(R, {{1, a1}, {2, a2}, {3, 0.5}, {4, -0.2}}, {});
        check(test::close(test::vec(p), q, 1e-12), b + ": the same point");
        check(PolyZonotope(T).isequal(R), b + ": the constructor forwards");
        check(test::raises([&] { Taylm::poly_zonotope({}); }, Error::wrong_value), b + ": empty");
    });
    ChecksScope off(false);
    check(Taylm::poly_zonotope(Taylm::from_poly_zonotope(test::sample_poly())).dim() == 2,
          "poly_zonotope: checks off");
    return test::finish("taylm poly_zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
