// test_taylm_sinh - Taylm sinh: the expansion of sinh with its Lagrange remainder
//
// On random models (two variables, their mean, one with a remainder) the model of sinh(T) encloses
// sinh of T at random points of the variables. The model of the coordinate of a known interval
// bounds the true range from outside, and tightly by the Bernstein bounds.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@taylm/sinh.m
// PROPERTY: contSet/@taylm/sinh.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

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
    // 1. random models: the model of sinh encloses sinh at random points
    Rng rng(15);
    for (int k = 0; k < 10; ++k) {
        for (const Taylm &T : test::taylm_inputs(rng, -2, 2)) {
            check(test::encloses(
                      T.sinh(), [](double x) { return std::sinh(x); }, T, rng),
                  "sinh: an enclosure at random points");
        }
    }

    // 2. a known range: the Bernstein bounds hold it and lie within 1e-3 of it
    const Interval I = aux_model(0, 1).sinh().interval("bernstein");
    const std::array<double, 2> b = {I.inf().data()[0], I.sup().data()[0]};
    const double lo = 0.0, hi = std::sinh(1.0);
    check(b[0] <= lo && b[1] >= hi, "sinh: the bounds hold the range");
    check(lo - b[0] < 1e-3 && b[1] - hi < 1e-3, "sinh: the bounds are tight");

    // 3. the checks off
    ChecksScope off(false);
    check(aux_model(0, 1).sinh().num_vars() == 1, "sinh: valid with checks off");
    return test::finish("taylm sinh");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
