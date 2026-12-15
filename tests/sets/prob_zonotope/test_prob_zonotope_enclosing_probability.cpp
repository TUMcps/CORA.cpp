// test_prob_zonotope_enclosing_probability - the largest density on a grid over two dimensions

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/enclosingProbability.m
// PROPERTY: contSet/@probZonotope/enclosingProbability.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "prob_zonotope_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <tuple>
#include <vector>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The density of a single law with a point mean (no generators): the Gaussian itself.
double aux_gaussian(const std::vector<double> &S, double x, double y) {
    const double det = S[0] * S[3] - S[1] * S[2];
    const double q = (S[3] * x * x - 2 * S[1] * x * y + S[0] * y * y) / det;
    return std::exp(-0.5 * q) / (2.0 * std::numbers::pi * std::sqrt(det));
}

/// A point mean: the grid spans the box of the confidence set; the values are the Gaussian.
void enclosing_probability_known(const std::string &b) {
    const ProbZonotope P0 = test::example_prob_zonotope();
    const Zonotope point(vec({1.0, 2.0}), Tensor::zeros({0, 2}));
    const ProbZonotope P = ProbZonotope::from_covariance(point, P0.sigma());
    const auto [X, Y, F] = P.enclosing_probability(2.0, {0, 1});
    check(X.shape() == Shape({20, 20}) && F.shape() == Shape({20, 20}), b + ": a 20 x 20 grid");
    const Interval I = P.interval(2.0);
    check(close(X.min().item(), I.inf().take({0}, 0).item(), 1e-12) &&
              close(Y.max().item(), I.sup().take({1}, 0).item(), 1e-12),
          b + ": the grid spans the box");
    const std::vector<double> x = X.data(), y = Y.data(), f = F.data(), S = P.sigma().data();
    bool same = true;
    for (std::size_t k = 0; k < f.size(); ++k) {
        same = same && close(f[k], aux_gaussian(S, x[k] - 1.0, y[k] - 2.0), 1e-12);
    }
    check(same, b + ": the Gaussian at every grid point");
}

/// Stated property: the values are densities of the laws, nonnegative and at most the peak, and
/// reach the peak where a grid point is a sampled mean.
void enclosing_probability_property(const std::string &b) {
    Rng rng(67);
    for (int k = 0; k < 3; ++k) {
        const ProbZonotope P = test::random_prob_zonotope(rng, 3);
        const auto [X, Y, F] = P.enclosing_probability(2.0, {2, 0});
        const double peak = P.project({2, 0}).max_density(0.0);
        check(F.min().item() >= 0 && F.max().item() <= peak * (1 + 1e-12), b + ": in [0, peak]");
    }
    const ProbZonotope P = test::example_prob_zonotope();
    const auto [X, Y, F] = P.enclosing_probability(2.0, {0, 1});
    check(close(F.max().item(), P.max_density(0.0), 1e-12), b + ": the peak inside the means");
}

/// A negative m, one dimension and a dimension out of range are refused; a singular covariance
/// has no density; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    check(test::raises([&] { (void)P.enclosing_probability(-1.0, {0, 1}); }, Error::wrong_value),
          "a negative m");
    check(test::raises([&] { (void)P.enclosing_probability(2.0, {0}); }, Error::wrong_value),
          "one dimension");
    check(test::raises([&] { (void)P.enclosing_probability(2.0, {0, 2}); }, Error::wrong_value),
          "dimension 2");
    const ProbZonotope flat(P.mean(), Tensor({{1.0, 1.0}}));
    check(test::raises([&] { (void)flat.enclosing_probability(2.0, {0, 1}); }, Error::not_defined),
          "a singular covariance");
    const Tensor on = std::get<2>(P.enclosing_probability(1.0, {0, 1}));
    ChecksScope off(false);
    check(close(std::get<2>(P.enclosing_probability(1.0, {0, 1})), on, 0),
          "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        enclosing_probability_known(b);
        enclosing_probability_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope enclosing_probability");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
