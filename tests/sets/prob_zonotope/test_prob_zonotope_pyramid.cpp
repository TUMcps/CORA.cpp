// test_prob_zonotope_pyramid - the pyramid value of the layers of the confidence sets in a polytope

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/pyramid.m
// PROPERTY: contSet/@probZonotope/pyramid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "prob_zonotope_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A polytope that holds every layer: the steps of the density times the volumes of the
/// confidence sets.
void pyramid_known(const std::string &b) {
    const ProbZonotope P = test::example_prob_zonotope();
    const Polytope Q(P.zonotope(4.0));
    const std::vector<double> m = {3.0, 2.0, 1.0};
    double expected = 0;
    for (std::size_t i = 0; i < m.size(); ++i) {
        const double next = i + 1 < m.size() ? P.max_density(m[i + 1]) : P.max_density(0.0);
        expected += (next - P.max_density(m[i])) * Polytope(P.zonotope(m[i])).volume();
    }
    check(close(P.pyramid(m, Q), expected, 1e-9 * expected), b + ": the layers");
}

/// Stated property: with the floor f_1 vol(Q), the value bounds the probability of Q, here
/// against the frequency of random points of the laws (with a margin for the sampling).
void pyramid_property(const std::string &b) {
    Rng rng(71);
    const ProbZonotope P = test::example_prob_zonotope();
    const Interval box(vec({8.0, -1.0}), vec({11.0, 1.0}));
    const Polytope Q(box);
    const std::vector<double> m = {3.0, 2.0, 1.5, 1.0, 0.5};
    const double bound = P.max_density(m[0]) * Q.volume() + P.pyramid(m, Q);
    const int N = 4000;
    const Tensor X = P.rand_point(N, "standard", rng);
    const double frequency = box.contains(X).tensor().sum().item() / N;
    check(frequency <= bound + 0.03, b + ": the floor plus the pyramid bound the probability");
}

/// No level and a polytope of another dimension are refused; with the checks off a valid call
/// is the same.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    const Polytope Q(P.zonotope(1.0));
    check(test::raises([&] { (void)P.pyramid({}, Q); }, Error::wrong_value), "no level");
    check(test::raises([&] { (void)P.pyramid({-1.0}, Q); }, Error::wrong_value), "level -1");
    const Polytope Q1(Interval(vec({0.0}), vec({1.0})));
    check(test::raises([&] { (void)P.pyramid({1.0}, Q1); }, Error::dimension_mismatch),
          "a polytope of dimension 1");
    const double on = P.pyramid({2.0, 1.0}, Q);
    ChecksScope off(false);
    check(P.pyramid({2.0, 1.0}, Q) == on, "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        pyramid_known(b);
        pyramid_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope pyramid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
