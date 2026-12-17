// test_con_poly_zono_generate_random - ConPolyZono generate_random: random sets that are not empty
//
// The sets have the requested counts and hold a point: the offsets are those of a point of the
// factor box, so the zonotope enclosure intersects every constraint; the same seed gives the same
// set.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/generateRandom.m
// PROPERTY: contSet/@conPolyZono/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "testing.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // random sets of random sizes
        Rng rng(4);
        for (int k = 0; k < 8; ++k) {
            const ConPolyZono S = ConPolyZono::generate_random(rng);
            check(S.dim() >= 1 && !S.representsa("emptySet"), b + ": not empty");
        }
        // given counts
        const ConPolyZono T = ConPolyZono::generate_random(rng, 3, 5, 2, 4, 2);
        check(T.dim() == 3 && T.independent_generators().size(0) == 2, b + ": the counts");
        check(T.A().size(0) >= 1 && T.constraints().num_monomials() == 2, b + ": the constraints");
        Rng r1(9), r2(9);
        check(ConPolyZono::generate_random(r1, 2).isequal(ConPolyZono::generate_random(r2, 2)),
              b + ": the same seed gives the same set");
    });
    check(test::raises(
              [] {
                  Rng r(1);
                  (void)ConPolyZono::generate_random(r, 2, 3, -1);
              },
              Error::wrong_value),
          "generate_random: a negative number of constraints");
    {
        ChecksScope off(false);
        Rng r(2);
        check(ConPolyZono::generate_random(r, 2).dim() == 2, "generate_random: checks off");
    }
    return test::finish("con_poly_zono generate_random");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
