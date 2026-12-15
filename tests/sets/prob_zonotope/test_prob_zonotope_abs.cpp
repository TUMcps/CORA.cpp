// test_prob_zonotope_abs - the absolute value of the means; the covariance stays

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/abs.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "prob_zonotope_testing.h"
#include "testing.h"

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA's example: the means are mapped by abs, the covariance is kept.
void abs_known(const std::string &b) {
    const ProbZonotope P =
        test::example_prob_zonotope().linear_map(Tensor({{-1.0, 0.0}, {0.0, 1.0}}));
    const ProbZonotope A = P.abs();
    check(close(A.mean().center(), P.mean().abs().center(), 0) &&
              close(A.mean().generators(), P.mean().abs().generators(), 0),
          b + ": the means are Zonotope::abs");
    check(close(A.sigma(), P.sigma(), 0) && A.gamma() == P.gamma(), b + ": Sigma and gamma stay");
}

/// abs takes no input; the same with the checks off.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    const Tensor on = P.abs().center();
    ChecksScope off(false);
    check(close(P.abs().center(), on, 0), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { abs_known(b); });
    checks_and_their_switch();
    return test::finish("prob_zonotope abs");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
