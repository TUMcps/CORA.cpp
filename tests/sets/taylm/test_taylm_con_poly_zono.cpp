// test_taylm_con_poly_zono - Taylm con_poly_zono: no constraint
//
// The set of the models of a random set has no constraint row and the polynomial zonotope of the
// models; the constructor of ConPolyZono forwards; an empty list is refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/conPolyZono.m
// PROPERTY: contSet/@taylm/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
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
        const std::vector<Taylm> T = Taylm::from_poly_zonotope(test::random_poly(rng, 2));
        const ConPolyZono C = Taylm::con_poly_zono(T);
        check(C.A().shape()[0] == 0 && C.poly_part().isequal(Taylm::poly_zonotope(T)),
              b + ": no constraint");
        check(ConPolyZono(T).isequal(C), b + ": the constructor forwards");
        check(test::raises([&] { Taylm::con_poly_zono({}); }, Error::wrong_value), b + ": empty");
    });
    ChecksScope off(false);
    check(Taylm::con_poly_zono(Taylm::from_poly_zonotope(test::sample_poly())).dim() == 2,
          "con_poly_zono: checks off");
    return test::finish("taylm con_poly_zono");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
