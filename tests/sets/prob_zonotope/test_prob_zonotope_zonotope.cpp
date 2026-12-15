// test_prob_zonotope_zonotope - the confidence set at m: the means plus m times the generators

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/zonotope.m
// PROPERTY: contSet/@probZonotope/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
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

/// CORA's example: the generators of the means, then m times the probabilistic ones.
void zonotope_known(const std::string &b) {
    const ProbZonotope P = test::example_prob_zonotope();
    const Zonotope Z = P.zonotope(1.0);
    check(close(Z.center(), {10, 0}, 0) && Z.nr_generators() == 4,
          b + ": the center, 4 generators");
    check(close(P.zonotope().generators(),
                Tensor::concat({P.mean().generators(), P.generators() * 2.0}, 0), 0),
          b + ": gamma by default");
}

/// Stated property: the m-sigma ellipsoid of every law, around every point of the means, lies in
/// the confidence set at m.
void zonotope_property(const std::string &b) {
    Rng rng(17);
    for (int k = 0; k < 4; ++k) {
        const ProbZonotope P = test::random_prob_zonotope(rng, 3);
        const Tensor means = P.mean().rand_point(6, "standard", rng);
        for (int j = 0; j < 6; ++j) {
            const Tensor x =
                test::on_ellipsoid(P, 1.5, rng) - P.center() + means.take({j}, 0).squeeze(0);
            check(P.zonotope(1.5).contains(x, "exact", 1e-9).all(),
                  b + ": the ellipsoid is inside");
        }
    }
}

/// A negative or infinite m is refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    check(test::raises([&] { (void)P.zonotope(-1.0); }, Error::wrong_value), "a negative m");
    check(test::raises([&] { (void)P.zonotope(INFINITY); }, Error::wrong_value), "an infinite m");
    const Tensor on = P.zonotope(1.0).generators();
    ChecksScope off(false);
    check(close(P.zonotope(1.0).generators(), on, 0), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        zonotope_known(b);
        zonotope_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
