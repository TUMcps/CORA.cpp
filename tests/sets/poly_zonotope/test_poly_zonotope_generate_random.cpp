// test_poly_zonotope_generate_random - PolyZonotope generate_random: the requested sizes
//
// The dimension, the center and the numbers of generators and factors are those asked for; every
// factor is used; the defaults are in their ranges; counts out of range are refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/generateRandom.m
// PROPERTY: contSet/@polyZonotope/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "testing.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(19);
        const PolyZonotope P = PolyZonotope::generate_random(rng, 3, std::nullopt, 6, 4, 2);
        check(P.dim() == 3 && P.ids().size() == 4, b + ": dimension and factors");
        check(P.num_dependent() <= 6 && P.independent_generators().shape()[0] == 2,
              b + ": generators");
        for (std::size_t r = 0; r < P.ids().size(); ++r) {
            bool used = false;
            for (const std::vector<int> &e : P.exponents()) {
                used = used || e[r] > 0;
            }
            check(used, b + ": every factor is used");
        }
        // a given center
        const Tensor c = test::vec({1.0, 2.0});
        check(test::close(PolyZonotope::generate_random(rng, std::nullopt, c).center(), c, 0.0),
              b + ": the center");
        const PolyZonotope R = PolyZonotope::generate_random(rng);
        check(R.dim() >= 1 && R.dim() <= 10 && !R.ids().empty() && R.ids().size() <= 5,
              b + ": the defaults");
        check(test::raises([&] { PolyZonotope::generate_random(rng, 0); }, Error::wrong_value),
              b + ": dimension 0");
        check(test::raises([&] { PolyZonotope::generate_random(rng, 2, std::nullopt, 2, 4); },
                           Error::wrong_value),
              b + ": too many factors");
    });
    Rng rng(1);
    ChecksScope off(false);
    check(PolyZonotope::generate_random(rng, 2).dim() == 2, "generate_random: checks off");
    return test::finish("poly_zonotope generate_random");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
