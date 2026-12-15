// test_prob_zonotope_vertices - the vertices of the means

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/vertices_.m
// PROPERTY: contSet/@probZonotope/vertices_.m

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

/// CORA's example: the four corners of the parallelogram 10 +- (1, 0) +- (-2, 1).
void vertices_known(const std::string &b) {
    const Tensor V = test::example_prob_zonotope().vertices();
    check(V.shape() == Shape({4, 2}), b + ": four vertices");
    check(close(V.sum(0), {40, 0}, 1e-12), b + ": around the center");
}

/// Stated property: the vertices are those of the means.
void vertices_property(const std::string &b) {
    Rng rng(53);
    for (int k = 0; k < 4; ++k) {
        const ProbZonotope P = test::random_prob_zonotope(rng, 2);
        check(close(P.vertices(), P.mean().vertices(), 0), b + ": the means' vertices");
    }
}

/// vertices takes no input; the same with the checks off.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    const Tensor on = P.vertices();
    ChecksScope off(false);
    check(close(P.vertices(), on, 0), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        vertices_known(b);
        vertices_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
