// test_prob_zonotope_plus - the sum of independent probabilistic zonotopes, zonotopes and points

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/plus.m
// PROPERTY: contSet/@probZonotope/plus.m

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

/// CORA's example: the means add as zonotopes, the covariances add; a zonotope or a point
/// moves the means only.
void plus_known(const std::string &b) {
    const ProbZonotope P = test::example_prob_zonotope();
    const ProbZonotope S = P + P;
    check(close(S.sigma(), {3.6, -2.16, -2.16, 3.6}, 1e-14), b + ": the covariances add");
    check(close(S.center(), {20, 0}, 0) && S.mean().nr_generators() == 4, b + ": the means add");
    const Zonotope Z(vec({1.0, 1.0}), Tensor({{1.0, 1.0}}));
    for (const ProbZonotope &R : {P + Z, Z + P}) {
        check(close(R.center(), {11, 1}, 0) && close(R.sigma(), P.sigma(), 0), b + ": a zonotope");
    }
    for (const ProbZonotope &R : {P + vec({1.0, 2.0}), vec({1.0, 2.0}) + P}) {
        check(close(R.center(), {11, 2}, 0) && R.mean().nr_generators() == 2, b + ": a point");
    }
}

/// Stated property: the sum is commutative and its confidence set encloses the sum of the
/// confidence sets' centers moved by the ellipsoid of the summed covariance.
void plus_property(const std::string &b) {
    Rng rng(31);
    for (int k = 0; k < 4; ++k) {
        const ProbZonotope A = test::random_prob_zonotope(rng, 3);
        const ProbZonotope B = test::random_prob_zonotope(rng, 3);
        check(close(A.plus(B).sigma(), B.plus(A).sigma(), 1e-12), b + ": commutative");
        const ProbZonotope S = A.plus(B);
        check(S.zonotope(1.0).contains(test::on_ellipsoid(S, 1.0, rng), "exact", 1e-9).all(),
              b + ": the ellipsoid of the sum");
    }
}

/// Summands of another dimension are refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    check(test::raises([&] { (void)P.plus(vec({1.0, 2.0, 3.0})); }, Error::dimension_mismatch),
          "a point of another dimension");
    const Zonotope Z3(vec({0.0, 0.0, 0.0}), Tensor({{1.0, 0.0, 0.0}}));
    check(test::raises([&] { (void)P.plus(Z3); }, Error::dimension_mismatch),
          "a zonotope of another dimension");
    const Tensor on = P.plus(P).sigma();
    ChecksScope off(false);
    check(close(P.plus(P).sigma(), on, 0), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        plus_known(b);
        plus_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope plus");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
