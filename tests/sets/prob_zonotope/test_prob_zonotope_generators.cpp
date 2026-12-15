// test_prob_zonotope_generators - the probabilistic generators: a square root of the covariance

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/generators.m
// PROPERTY: contSet/@probZonotope/generators.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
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

/// CORA's example: the generators G come back, up to their order and signs, as G' G = Sigma.
void generators_known(const std::string &b) {
    const ProbZonotope P = test::example_prob_zonotope();
    const Tensor G = P.generators();
    check(G.shape() == Shape({2, 2}), b + ": n generators");
    check(close(G.abs(), {0.6, 0.6, 1.2, 1.2}, 1e-12), b + ": the generators of the example");
}

/// Stated property: the generators reproduce the covariance, G' G = Sigma.
void generators_property(const std::string &b) {
    Rng rng(13);
    for (int k = 0; k < 5; ++k) {
        const ProbZonotope P = test::random_prob_zonotope(rng, 4);
        const Tensor G = P.generators();
        check(close(G.matrix_transpose().matmul(G), P.sigma(), 1e-10), b + ": G' G = Sigma");
    }
}

/// The generators take no input; the same with the checks off.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    const Tensor on = P.generators();
    ChecksScope off(false);
    check(close(P.generators(), on, 0), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        generators_known(b);
        generators_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope generators");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
