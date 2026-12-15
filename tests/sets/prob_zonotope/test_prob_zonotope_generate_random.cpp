// test_prob_zonotope_generate_random - random probabilistic zonotopes

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@probZonotope/generateRandom.m
// PROPERTY: contSet/@probZonotope/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "testing.h"

#include <optional>
#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The given dimension, center and number of generators are used; the means are a point.
void generate_random_known(const std::string &b) {
    Rng rng(73);
    const ProbZonotope P = ProbZonotope::generate_random(rng, 3, vec({1.0, 2.0, 3.0}), 2);
    check(P.dim() == 3 && close(P.center(), {1, 2, 3}, 0), b + ": the dimension and the center");
    check(P.mean().nr_generators() == 0, b + ": a point as the means");
}

/// Stated property: the covariance of q generators has rank at most q; without arguments the
/// dimension is in 1..10.
void generate_random_property(const std::string &b) {
    Rng rng(79);
    for (int k = 0; k < 6; ++k) {
        const ProbZonotope P = ProbZonotope::generate_random(rng, 4, std::nullopt, 2);
        const auto [w, V] = P.sigma().eigh();
        check(w.take({0, 1}, 0).abs().max().item() <= 1e-10, b + ": rank at most 2");
        const ProbZonotope R = ProbZonotope::generate_random(rng);
        check(R.dim() >= 1 && R.dim() <= 10, b + ": a dimension in 1..10");
    }
}

/// A dimension 0 and a center that disagrees are refused; with the checks off a valid call works.
void checks_and_their_switch() {
    Rng rng(1);
    check(test::raises([&] { (void)ProbZonotope::generate_random(rng, 0); }, Error::wrong_value),
          "dimension 0");
    check(test::raises([&] { (void)ProbZonotope::generate_random(rng, 3, vec({1.0})); },
                       Error::wrong_value),
          "a center of another dimension");
    ChecksScope off(false);
    check(ProbZonotope::generate_random(rng, 2).dim() == 2, "works with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        generate_random_known(b);
        generate_random_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope generate_random");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
