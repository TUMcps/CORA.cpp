// test_prob_zonotope_representsa - whether a probabilistic zonotope is of a set type

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@probZonotope/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "prob_zonotope_testing.h"
#include "testing.h"

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// It is a probabilistic zonotope and no set of points: never empty, never fullspace.
void representsa_known(const std::string &b) {
    const ProbZonotope P = test::example_prob_zonotope();
    check(P.representsa("probZonotope"), b + ": a probZonotope");
    check(!P.representsa("emptySet") && !P.representsa("fullspace") &&
              !P.representsa("hyperplane", 1e-6),
          b + ": no empty set, fullspace or hyperplane");
}

/// An unknown name and a type it cannot compare are refused; with the checks off a valid call
/// is the same.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    check(test::raises([&] { (void)P.representsa("banana"); }, Error::wrong_value), "no type");
    check(test::raises([&] { (void)P.representsa("zonotope"); }, Error::not_supported),
          "a zonotope");
    ChecksScope off(false);
    check(P.representsa("probZonotope"), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { representsa_known(b); });
    checks_and_their_switch();
    return test::finish("prob_zonotope representsa");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
