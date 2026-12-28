// test_zoo_interval - Zoo interval: the intersection of the ranges of the members

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@zoo/interval.m
// PROPERTY: contSet/@zoo/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/zoo/zoo.h"
#include "testing.h"
#include "zoo_testing.h"

#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(4);
        // x^2 on [1, 3]: [1, 9] for the interval, 4 + 4 a + a^2 in [0, 9] for the model
        const Zoo x = test::zoos({1}, {3}, {"interval", "taylm(int)"})[0];
        check(close(test::zoo_lo(x * x), 1.0) && close(test::zoo_hi(x * x), 9.0), b + ": x x");
        // x - x, the copy depends on x as itself: [-2, 2] for the interval, 0 for the model
        const Zoo &same = x;
        check(close(test::zoo_lo(x - same), 0.0) && close(test::zoo_hi(x - same), 0.0),
              b + ": x - x");
        // the branch and bound finds the range of x - x^2, [-6, 0]
        const Zoo y = test::zoos({1}, {3}, {"taylm(bnbAdv)"})[0];
        check(test::zoo_hi(y - y * y) < 0.1 && test::zoo_hi(y - y * y) >= 0.0, b + ": bnbAdv");
        // stated property: enclosed, and as tight as each member
        check(test::zoo_encloses(
                  rng, [](const std::vector<Zoo> &v) { return v[0] * v[1] - v[0]; },
                  [](const std::vector<double> &v) { return v[0] * v[1] - v[0]; }, {-1, 0.5},
                  {0.3, 2}),
              b + ": the range encloses");
    });
    // no member in common: the whole line, with the checks off too
    ChecksScope off(false);
    const Zoo n = test::zoos({0}, {1}, {"interval"})[0] + test::zoos({0}, {1}, {"affine(int)"})[0];
    check(n.members().empty() && std::isinf(test::zoo_lo(n)) && std::isinf(test::zoo_hi(n)),
          "no member is the whole line");
    return test::finish("zoo interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
