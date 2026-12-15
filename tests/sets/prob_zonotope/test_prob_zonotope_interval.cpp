// test_prob_zonotope_interval - the box of the confidence set at m

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/interval.m
// PROPERTY: contSet/@probZonotope/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "prob_zonotope_testing.h"
#include "testing.h"

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA's example at gamma = 2: 10 +- (3 + 3.6) and 0 +- (1 + 3.6).
void interval_known(const std::string &b) {
    const Interval I = test::example_prob_zonotope().interval();
    check(close(I.inf(), {3.4, -4.6}, 1e-12) && close(I.sup(), {16.6, 4.6}, 1e-12),
          b + ": the box of the example");
}

/// Stated property: the box encloses the confidence set, its vertices included.
void interval_property(const std::string &b) {
    Rng rng(19);
    for (int k = 0; k < 4; ++k) {
        const ProbZonotope P = test::random_prob_zonotope(rng, 3);
        const Interval I = P.interval(0.7);
        check(I.contains(P.zonotope(0.7).vertices(), "exact", 1e-9).all(), b + ": encloses");
    }
}

/// A negative m is refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    check(test::raises([&] { (void)P.interval(-0.5); }, Error::wrong_value), "a negative m");
    const Tensor on = P.interval(1.0).sup();
    ChecksScope off(false);
    check(close(P.interval(1.0).sup(), on, 0), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        interval_known(b);
        interval_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
