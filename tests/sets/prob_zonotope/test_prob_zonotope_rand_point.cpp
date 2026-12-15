// test_prob_zonotope_rand_point - random points: a mean from the means plus a Gaussian sample

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/randPoint_.m
// PROPERTY: contSet/@probZonotope/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "prob_zonotope_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shape, and the same points from the same seed.
void rand_point_known(const std::string &b) {
    const ProbZonotope P = test::example_prob_zonotope();
    Rng r1(5), r2(5);
    const Tensor X = P.rand_point(7, "standard", r1);
    check(X.shape() == Shape({7, 2}), b + ": seven points");
    check(close(X, P.rand_point(7, "standard", r2), 0), b + ": reproducible");
    check(P.rand_point(3, "extreme").shape() == Shape({3, 2}), b + ": extreme means");
}

/// Stated property: with a point as the means, the sample covariance approaches Sigma.
void rand_point_property(const std::string &b) {
    Rng rng(59);
    const ProbZonotope P0 = test::example_prob_zonotope();
    const Zonotope point(vec({1.0, -1.0}), Tensor::zeros({0, 2}));
    const ProbZonotope P = ProbZonotope::from_covariance(point, P0.sigma());
    const int64_t N = 20000;
    const Tensor X = P.rand_point(N, "standard", rng);
    const Tensor mu = X.mean(0);
    const Tensor D = X - mu;
    const Tensor C = D.matrix_transpose().matmul(D) / static_cast<double>(N - 1);
    check(close(mu, {1, -1}, 0.05), b + ": the sample mean");
    check(close(C, P.sigma(), 0.1), b + ": the sample covariance");
}

/// A negative number of points and an unknown type are refused; with the checks off a valid
/// call is the same.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    Rng rng(1);
    check(test::raises([&] { (void)P.rand_point(-1, "standard", rng); }, Error::wrong_value),
          "-1 points");
    check(test::raises([&] { (void)P.rand_point(1, "gaussian", rng); }, Error::wrong_value),
          "an unknown type");
    Rng r1(3), r2(3);
    const Tensor on = P.rand_point(2, "standard", r1);
    ChecksScope off(false);
    check(close(P.rand_point(2, "standard", r2), on, 0), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        rand_point_known(b);
        rand_point_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope rand_point");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
