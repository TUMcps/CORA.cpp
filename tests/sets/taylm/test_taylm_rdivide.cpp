// test_taylm_rdivide - Taylm rdivide: quotients of models and numbers
//
// On random models away from 0 the quotient of models and the quotient of a number by a model
// enclose the quotients at random points of the variables. A quotient by a number scales, and the
// model of 1/x on [1, 1.5] bounds [2/3, 1] tightly by the Bernstein bounds.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Dmitry Grebenyuk
// CORA: contSet/@taylm/rdivide.m
// CORA: contSet/@taylm/private/priv_inverse.m
// PROPERTY: contSet/@taylm/rdivide.m
// PROPERTY: contSet/@taylm/private/priv_inverse.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "taylm_testing.h"
#include "testing.h"

#include <array>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. random models in [0.5, 3]: 1 / T and 2 / T enclose the quotients
    Rng rng(16);
    for (int k = 0; k < 10; ++k) {
        for (const Taylm &T : test::taylm_inputs(rng, 0.5, 3.0)) {
            check(test::encloses(
                      Taylm::rdivide(2.0, T), [](double x) { return 2.0 / x; }, T, rng),
                  "rdivide: a number by a model");
            const Taylm U = T.plus(0.0);
            check(test::encloses(
                      T / U, [](double) { return 1.0; }, T, rng),
                  "rdivide: T / T holds 1");
        }
    }

    // 2. a model by a number and the operators
    const std::vector<Taylm> x = Taylm::from_interval(Interval(vec({1.0}), vec({2.0})));
    check(close(x[0].rdivide(2.0).bounds()[0], 0.5) && close((x[0] / 4.0).bounds()[1], 0.5),
          "rdivide: by a number");
    const Taylm z = Taylm::from_interval(Interval(vec({1.0}), vec({1.5})))[0];
    const Interval I = (1.0 / z).interval("bernstein");
    check(I.inf().data()[0] <= 1.0 / 1.5 && I.sup().data()[0] >= 1.0 &&
              I.inf().data()[0] > 1.0 / 1.5 - 1e-3 && I.sup().data()[0] < 1.001,
          "rdivide: 1/x on [1, 1.5]");

    // 3. invalid inputs: 0 in the divisor, a divisor 0, other variables
    const std::vector<Taylm> y = Taylm::from_interval(Interval(vec({-1.0}), vec({1.0})));
    check(test::raises([&] { x[0].rdivide(y[0]); }, Error::out_of_domain),
          "rdivide: 0 in the divisor");
    check(test::raises([&] { Taylm::rdivide(1.0, y[0]); }, Error::out_of_domain),
          "rdivide: 0 in the divisor of a number");
    check(test::raises([&] { x[0].rdivide(0.0); }, Error::wrong_value), "rdivide: by 0");
    check(test::raises([&] { x[0].rdivide(Taylm::constant(1.0, 3)); }, Error::dimension_mismatch),
          "rdivide: other variables");

    // 4. the checks off
    ChecksScope off(false);
    const std::array<double, 2> one = x[0].rdivide(x[0]).bounds();
    check(one[0] <= 1.0 && one[1] >= 1.0, "rdivide: valid with checks off");
    return test::finish("taylm rdivide");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
