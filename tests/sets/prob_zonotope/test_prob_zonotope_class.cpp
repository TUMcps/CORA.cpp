// test_prob_zonotope_class - the constructors and the accessors of ProbZonotope

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@probZonotope/probZonotope.m
// CORA: contSet/@probZonotope/center.m
// CORA: contSet/@probZonotope/dim.m
// CORA: contSet/@probZonotope/mean.m
// CORA: contSet/@probZonotope/sigma.m
// PROPERTY: contSet/@probZonotope/probZonotope.m
// PROPERTY: contSet/@probZonotope/sigma.m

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

/// CORA's example: the covariance is G G' of the generators as columns; the means are kept.
void class_known(const std::string &b) {
    const ProbZonotope P = test::example_prob_zonotope();
    check(close(P.sigma(), {1.8, -1.08, -1.08, 1.8}, 1e-14), b + ": Sigma = G G'");
    check(P.dim() == 2 && close(P.center(), {10, 0}, 0), b + ": the dimension and the center");
    check(P.mean().nr_generators() == 2 && P.gamma() == ProbZonotope::kDefaultGamma,
          b + ": the means and gamma 2");
    const ProbZonotope Q = ProbZonotope::from_covariance(P.mean(), P.sigma(), 3.0);
    check(close(Q.sigma(), P.sigma(), 0) && Q.gamma() == 3.0, b + ": from the covariance");
}

/// Stated property: the covariance of any generators is symmetric and positive semidefinite.
void class_property(const std::string &b) {
    Rng rng(11);
    for (int k = 0; k < 5; ++k) {
        const ProbZonotope P = test::random_prob_zonotope(rng, 3);
        const Tensor &S = P.sigma();
        check(close(S, S.matrix_transpose(), 1e-14), b + ": symmetric");
        const auto [w, V] = S.eigh();
        check(w.min().item() >= -1e-12, b + ": positive semidefinite");
    }
}

/// Generators of another dimension, a covariance that is no covariance and a bad gamma are
/// refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}}));
    check(test::raises([&] { ProbZonotope(Z, Tensor({{1.0, 2.0, 3.0}})); },
                       Error::dimension_mismatch),
          "the generators of another dimension");
    check(test::raises([&] { ProbZonotope(Z, Tensor({{1.0, 0.0}}), -1.0); }, Error::wrong_value),
          "a negative gamma");
    check(test::raises([&] { ProbZonotope::from_covariance(Z, Tensor({{1.0, 2.0}, {0.0, 1.0}})); },
                       Error::wrong_value),
          "an asymmetric covariance");
    check(test::raises([&] { ProbZonotope::from_covariance(Z, Tensor({{1.0, 2.0}, {2.0, 1.0}})); },
                       Error::wrong_value),
          "an indefinite covariance");
    const Tensor on = test::example_prob_zonotope().sigma();
    ChecksScope off(false);
    check(close(test::example_prob_zonotope().sigma(), on, 0), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        class_known(b);
        class_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope class");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
