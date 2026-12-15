// test_prob_zonotope_sup_norm - the largest absolute coordinate of the confidence set at m

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/sup.m
// PROPERTY: contSet/@probZonotope/sup.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "prob_zonotope_testing.h"
#include "testing.h"

#include <cmath>
#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA's example at gamma = 2: the box reaches 16.6.
void sup_norm_known(const std::string &b) {
    check(close(test::example_prob_zonotope().sup_norm(), 16.6, 1e-12), b + ": 16.6");
}

/// Stated property: the value is the largest absolute coordinate of a vertex of zonotope(m).
void sup_norm_property(const std::string &b) {
    Rng rng(23);
    for (int k = 0; k < 4; ++k) {
        const ProbZonotope P = test::random_prob_zonotope(rng, 3);
        const double expected = P.zonotope(1.2).vertices().abs().max().item();
        check(close(P.sup_norm(1.2), expected, 1e-9), b + ": the largest vertex coordinate");
    }
}

/// A NaN m is refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    check(test::raises([&] { (void)P.sup_norm(NAN); }, Error::wrong_value), "a NaN m");
    const double on = P.sup_norm(1.0);
    ChecksScope off(false);
    check(P.sup_norm(1.0) == on, "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        sup_norm_known(b);
        sup_norm_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope sup_norm");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
