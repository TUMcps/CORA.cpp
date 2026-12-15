// test_taylm_tan - Taylm tan: the expansion of tan with its Lagrange remainder
//
// On random models (two variables, their mean, one with a remainder) the model of tan(T) encloses
// tan of T at random points of the variables. The model of the coordinate of a known interval
// bounds the true range from outside, and tightly by the Bernstein bounds.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@taylm/tan.m
// PROPERTY: contSet/@taylm/tan.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "taylm_testing.h"
#include "testing.h"

#include <array>
#include <cmath>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The model of the coordinate of the interval [lo, hi], of order 6.
Taylm aux_model(double lo, double hi) {
    return Taylm::from_interval(Interval(test::vec({lo}), test::vec({hi})))[0];
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. random models: the model of tan encloses tan at random points
    Rng rng(15);
    for (int k = 0; k < 10; ++k) {
        for (const Taylm &T : test::taylm_inputs(rng, -1.2, 1.2)) {
            check(test::encloses(
                      T.tan(), [](double x) { return std::tan(x); }, T, rng),
                  "tan: an enclosure at random points");
        }
    }

    // 2. a known range: the Bernstein bounds hold it and lie within 1e-3 of it
    const Interval I = aux_model(0, 0.5).tan().interval("bernstein");
    const std::array<double, 2> b = {I.inf().data()[0], I.sup().data()[0]};
    const double lo = 0.0, hi = std::tan(0.5);
    check(b[0] <= lo && b[1] >= hi, "tan: the bounds hold the range");
    check(lo - b[0] < 1e-3 && b[1] - hi < 1e-3, "tan: the bounds are tight");

    // 3. a model whose range leaves the domain: a pole of tan at pi/2
    check(test::raises([] { aux_model(1, 2).tan(); }, Error::out_of_domain),
          "tan: out of the domain");

    // 4. the checks off
    ChecksScope off(false);
    check(aux_model(0, 0.5).tan().num_vars() == 1, "tan: valid with checks off");
    return test::finish("taylm tan");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
