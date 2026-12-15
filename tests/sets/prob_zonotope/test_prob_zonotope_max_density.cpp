// test_prob_zonotope_max_density - the density of the laws on their m-sigma bound

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/max.m
// PROPERTY: contSet/@probZonotope/max.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "prob_zonotope_testing.h"
#include "testing.h"

#include <cmath>
#include <numbers>
#include <string>
#include <vector>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA's example: det Sigma = 2.0736, so the peak is 1 / (2 pi 1.44), times exp(-2) at m = 2.
void max_density_known(const std::string &b) {
    const ProbZonotope P = test::example_prob_zonotope();
    const double peak = 1.0 / (2.0 * std::numbers::pi * 1.44);
    check(close(P.max_density(0.0), peak, 1e-14), b + ": the peak");
    check(close(P.max_density(2.0), peak * std::exp(-2.0), 1e-14), b + ": on the 2-sigma bound");
}

/// Stated property: the value is the Gaussian density at a point of the m-sigma ellipsoid.
void max_density_property(const std::string &b) {
    Rng rng(29);
    for (int k = 0; k < 4; ++k) {
        const ProbZonotope P = test::random_prob_zonotope(rng, 2);
        const Tensor d = test::on_ellipsoid(P, 1.3, rng) - P.center();
        const std::vector<double> S = P.sigma().data(), x = d.data();
        const double det = S[0] * S[3] - S[1] * S[2];
        const double q = (S[3] * x[0] * x[0] - 2 * S[1] * x[0] * x[1] + S[0] * x[1] * x[1]) / det;
        const double f = std::exp(-0.5 * q) / (2.0 * std::numbers::pi * std::sqrt(det));
        check(close(P.max_density(1.3), f, 1e-9 * f), b + ": the density on the ellipsoid");
    }
}

/// A negative m is refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    check(test::raises([&] { (void)P.max_density(-2.0); }, Error::wrong_value), "a negative m");
    const double on = P.max_density(1.0);
    ChecksScope off(false);
    check(P.max_density(1.0) == on, "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        max_density_known(b);
        max_density_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope max_density");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
