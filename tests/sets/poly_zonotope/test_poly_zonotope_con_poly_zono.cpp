// test_poly_zonotope_con_poly_zono - PolyZonotope con_poly_zono: the set without a constraint
//
// The constrained polynomial zonotope keeps the polynomial part and has no constraint row; the
// constructor of ConPolyZono forwards to it.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/conPolyZono.m
// PROPERTY: contSet/@polyZonotope/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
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
        const PolyZonotope P = test::sample_poly();
        const ConPolyZono C = P.con_poly_zono();
        check(C.poly_part().isequal(P) && C.A().shape()[0] == 0, b + ": no constraint");
        Rng rng(4);
        const PolyZonotope R = test::random_poly(rng, 3);
        check(R.con_poly_zono().poly_part().isequal(R), b + ": a random set");
        check(ConPolyZono(P).isequal(C), b + ": the constructor forwards");
    });
    ChecksScope off(false);
    check(test::sample_poly().con_poly_zono().dim() == 2, "con_poly_zono: checks off");
    return test::finish("poly_zonotope con_poly_zono");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
