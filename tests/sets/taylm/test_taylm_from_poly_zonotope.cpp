// test_taylm_from_poly_zonotope - Taylm from_poly_zonotope: the models of the coordinates
//
// One model per coordinate over the factors and the independent generators; its interval contains
// the coordinate of random points of the set.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/taylm.m
// PROPERTY: contSet/@polyZonotope/taylm.m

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
        const PolyZonotope P = test::random_poly(rng, 2);
        const std::vector<Taylm> T = Taylm::from_poly_zonotope(P);
        check(T.size() == 2 && T[0].num_vars() == 4, b + ": two factors and two independent");
        const Tensor x = test::sample(P, rng, 20);
        check(T[0].interval().contains(x.slice(-1, 0, 1), "exact", 1e-9).all() &&
                  T[1].interval().contains(x.slice(-1, 1, 2), "exact", 1e-9).all(),
              b + ": the intervals hold the coordinates");
        check(Taylm::from_poly_zonotope(P, 2).size() == 2, b + ": a lower order");
        check(test::raises([&] { Taylm::from_poly_zonotope(P, 0); }, Error::wrong_value),
              b + ": order 0");
    });
    ChecksScope off(false);
    check(Taylm::from_poly_zonotope(test::sample_poly()).size() == 2, "from_poly_zonotope: off");
    return test::finish("taylm from_poly_zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
