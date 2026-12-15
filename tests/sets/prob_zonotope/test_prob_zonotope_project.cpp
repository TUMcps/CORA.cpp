// test_prob_zonotope_project - the projection onto some dimensions

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/project.m
// PROPERTY: contSet/@probZonotope/project.m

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

/// A three-dimensional example onto the first and the last dimension.
void project_known(const std::string &b) {
    const Zonotope Z(vec({1.0, 2.0, 3.0}), Tensor({{1.0, 0.0, 2.0}}));
    const ProbZonotope P = ProbZonotope::from_covariance(
        Z, Tensor({{4.0, 1.0, 2.0}, {1.0, 5.0, 0.5}, {2.0, 0.5, 6.0}}));
    const ProbZonotope R = P.project({0, 2});
    check(close(R.center(), {1, 3}, 0) && close(R.mean().generators(), {1, 2}, 0),
          b + ": the means");
    check(close(R.sigma(), {4, 2, 2, 6}, 0), b + ": the rows and columns of the covariance");
}

/// Stated property: the projection of the m-sigma ellipsoid lies in the confidence set of the
/// projection.
void project_property(const std::string &b) {
    Rng rng(41);
    for (int k = 0; k < 4; ++k) {
        const ProbZonotope P = test::random_prob_zonotope(rng, 4);
        const Tensor x = test::on_ellipsoid(P, 1.0, rng).take({3, 1}, 0);
        check(P.project({3, 1}).zonotope(1.0).contains(x, "exact", 1e-9).all(),
              b + ": the projected ellipsoid is inside");
    }
}

/// Dimensions outside 0..n-1 and none are refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    check(test::raises([&] { (void)P.project({2}); }, Error::wrong_value), "dimension 2");
    check(test::raises([&] { (void)P.project({}); }, Error::wrong_value), "no dimension");
    const Tensor on = P.project({1}).sigma();
    ChecksScope off(false);
    check(close(P.project({1}).sigma(), on, 0), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        project_known(b);
        project_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope project");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
