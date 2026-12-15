// test_prob_zonotope_reduce - the order reduction of the means (Girard)

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/reduce.m
// PROPERTY: contSet/@probZonotope/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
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
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A box of means with five generators down to order 1: the covariance stays.
void reduce_known(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0}),
                     Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}, {0.1, 0.1}, {0.2, -0.1}}));
    const ProbZonotope P(Z, Tensor({{1.0, 0.0}}));
    const ProbZonotope R = P.reduce(1);
    check(R.mean().nr_generators() <= 2 && close(R.sigma(), P.sigma(), 0), b + ": order 1");
}

/// Stated property: the reduced means enclose the means.
void reduce_property(const std::string &b) {
    Rng rng(43);
    for (int k = 0; k < 4; ++k) {
        const ProbZonotope P =
            test::random_prob_zonotope(rng, 3).plus(test::random_prob_zonotope(rng, 3));
        check(P.reduce(1).mean().contains(P.mean().vertices(), "exact", 1e-9).all(),
              b + ": the reduced means enclose");
    }
}

/// An order below 1 is refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    check(test::raises([&] { (void)P.reduce(0); }, Error::wrong_value), "order 0");
    const Tensor on = P.reduce(1).center();
    ChecksScope off(false);
    check(close(P.reduce(1).center(), on, 0), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        reduce_known(b);
        reduce_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope reduce");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
