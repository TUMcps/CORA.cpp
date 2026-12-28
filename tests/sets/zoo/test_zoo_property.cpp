// test_zoo_property - the copy of random zoos
//
//   PROPERTY   uplus of the zoos of random intervals, and of a function of them, has the methods
//              and the range of the zoo, which holds the values at random points

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// PROPERTY: contSet/@zoo/uplus.m
// CORA: contSet/@zoo/uplus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/sets/zoo/zoo.h"
#include "testing.h"
#include "zoo_testing.h"

#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    for (int seed = 1; seed <= 10; ++seed) {
        const double a = rng.uniform(-2.0, 1.0), b = a + rng.uniform(0.1, 1.0);
        const double c = rng.uniform(-2.0, 1.0), d = c + rng.uniform(0.1, 1.0);
        const std::vector<Zoo> x = test::zoos({a, c}, {b, d}, test::kZooMethods);
        const Zoo f = x[0].sin() * x[1] + x[0];
        const Zoo g = f.uplus();
        const std::string name = "seed " + std::to_string(seed);
        check(g.methods() == f.methods() && test::zoo_lo(g) == test::zoo_lo(f) &&
                  test::zoo_hi(g) == test::zoo_hi(f) && g.eps() == f.eps(),
              name + ": the same zoo");
        for (int k = 0; k < 20; ++k) {
            const double s = rng.uniform(a, b), t = rng.uniform(c, d), v = std::sin(s) * t + s;
            check(test::zoo_lo(g) - 1e-12 <= v && v <= test::zoo_hi(g) + 1e-12,
                  name + ": the values are inside");
        }
    }
    return test::finish("zoo property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
