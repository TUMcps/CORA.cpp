// test_prob_zonotope_polytope - the polytope of the means

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/polytope.m
// PROPERTY: contSet/@probZonotope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/polytope/polytope.h"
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

/// CORA's example: the polytope of the parallelogram of the means.
void polytope_known(const std::string &b) {
    const ProbZonotope P = test::example_prob_zonotope();
    const Polytope Q = P.polytope();
    check(Q.dim() == 2 && close(Q.volume(), 4.0, 1e-9), b + ": the parallelogram, area 4 det");
}

/// Stated property: the polytope contains the vertices of the means.
void polytope_property(const std::string &b) {
    Rng rng(47);
    for (int k = 0; k < 4; ++k) {
        const ProbZonotope P = test::random_prob_zonotope(rng, 3);
        check(P.polytope().contains(P.mean().vertices(), "exact", 1e-9).all(), b + ": inside");
    }
}

/// polytope takes no input; the same with the checks off.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    const double on = P.polytope().volume();
    ChecksScope off(false);
    check(close(P.polytope().volume(), on, 1e-12), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        polytope_known(b);
        polytope_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
