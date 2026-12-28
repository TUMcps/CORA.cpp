// test_zoo_power - Zoo power: integer powers of either sign

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@zoo/zoo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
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
        const Zoo x = test::zoos({-1}, {3}, {"interval", "taylm(int)"})[0];
        check(close(test::zoo_lo(x.power(2)), 0.0) && close(test::zoo_hi(x.power(2)), 9.0) &&
                  close(test::zoo_lo(x.power(0)), 1.0) && close(test::zoo_lo(x.power(3)), -1.0),
              b + ": by hand");
        check(close(test::zoo_lo(x.plus(2.0).power(-1)), 0.2), b + ": a negative power");
        check(
            test::zoo_encloses(
                rng, [](const std::vector<Zoo> &v) { return v[0].power(3) + v[0].power(-2); },
                [](const std::vector<double> &v) { return std::pow(v[0], 3) + std::pow(v[0], -2); },
                {0.5}, {0.8}),
            b + ": the range encloses");
        check(test::raises([&] { x.power(-1); }, Error::out_of_domain), b + ": 1 / x at 0");
    });
    ChecksScope off(false);
    check(close(test::zoo_hi(test::zoos({1}, {3}, {"interval"})[0].power(2)), 9.0),
          "valid with checks off");
    return test::finish("zoo power");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
