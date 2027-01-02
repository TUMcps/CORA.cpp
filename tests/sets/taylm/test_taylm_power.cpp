// test_taylm_power - Taylm power: integer powers

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/power.m
// CORA: contSet/@taylm/mpower.m
// CORA: contSet/@taylm/private/priv_inverse.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "taylm_testing.h"
#include "testing.h"

#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const std::vector<Taylm> x = Taylm::from_interval(Interval(vec({-1.0}), vec({2.0})));
        check(close(x[0].power(0).bounds()[0], 1.0) && close(x[0].power(0).bounds()[1], 1.0),
              b + ": x^0 = 1");
        // x^2 over [-1, 2] contains [0, 4]; x^3 contains [-1, 8]
        check(x[0].power(2).bounds()[0] <= 0.0 + 1e-12 && x[0].power(2).bounds()[1] >= 4.0 - 1e-12,
              b + ": x^2");
        check(x[0].power(3).bounds()[0] <= -1.0 && x[0].power(3).bounds()[1] >= 8.0 - 1e-12,
              b + ": x^3");
        // a power of a shifted variable keeps its dependency: (x - x)^2 = 0
        check(close(x[0].minus(x[0]).power(2).bounds()[1], 0.0), b + ": (x - x)^2 = 0");
    });
    // negative and half-integer powers enclose on random models
    Rng rng(11);
    for (const int max_order : {3, 6}) {
        for (const Taylm &T : test::taylm_inputs(rng, 0.5, 2.0, max_order)) {
            // PROPERTY: contSet/@taylm/private/priv_inverse.m
            check(test::encloses(
                      T.power(-2), [](double v) { return 1 / (v * v); }, T, rng),
                  "power: x^-2 encloses");
            check(test::encloses(
                      T.power(1.5), [](double v) { return v * std::sqrt(v); }, T, rng),
                  "power: x^1.5 encloses");
            check(test::encloses(
                      T.power(-0.5), [](double v) { return 1 / std::sqrt(v); }, T, rng),
                  "power: x^-0.5 encloses");
        }
    }
    const Taylm c = Taylm::constant(4.0, 1);
    check(close(c.power(-1).bounds()[0], 0.25) && close(c.power(0.5).bounds()[1], 2.0) &&
              close(c.power(2.0).bounds()[0], 16.0) && close(c.power(-1.5).bounds()[1], 0.125),
          "power: constants");
    const Taylm zero = Taylm::from_range(-1, 1, 1);
    check(test::raises([&] { zero.power(-1); }, Error::out_of_domain), "power: 1/0");
    check(test::raises([&] { c.power(0.25); }, Error::not_supported), "power: x^0.25");
    ChecksScope off(false);
    check(close(Taylm::constant(2.0, 1).power(3).bounds()[0], 8.0), "power: valid with checks off");
    return test::finish("taylm power");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
