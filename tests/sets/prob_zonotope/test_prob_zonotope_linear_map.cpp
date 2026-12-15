// test_prob_zonotope_linear_map - the image under a matrix: M Z and M Sigma M'

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/mtimes.m
// PROPERTY: contSet/@probZonotope/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "prob_zonotope_testing.h"
#include "testing.h"

#include <string>
#include <vector>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA's example under the scaling by 2 and a projecting matrix.
void linear_map_known(const std::string &b) {
    const ProbZonotope P = test::example_prob_zonotope();
    const ProbZonotope R = 2.0 * P;
    check(close(R.sigma(), {7.2, -4.32, -4.32, 7.2}, 1e-14) && close(R.center(), {20, 0}, 0),
          b + ": 2 P");
    const ProbZonotope L = Tensor({{1.0, 1.0}}) * P;
    check(L.dim() == 1 && close(L.sigma(), {1.44}, 1e-14) && close(L.center(), {10}, 0),
          b + ": the sum of the coordinates");
}

/// Stated property: the ellipsoid of the image is the image of the ellipsoid.
void linear_map_property(const std::string &b) {
    Rng rng(37);
    for (int k = 0; k < 4; ++k) {
        const ProbZonotope P = test::random_prob_zonotope(rng, 3);
        std::vector<double> m(6);
        rng.normal(m.data(), m.size(), 1.0);
        const Tensor M = Tensor::from_data(m, {2, 3});
        const Tensor x = M.matmul(test::on_ellipsoid(P, 1.0, rng).expand_dims(-1)).squeeze(-1);
        check(P.linear_map(M).zonotope(1.0).contains(x, "exact", 1e-9).all(),
              b + ": the image of the ellipsoid is inside");
    }
}

/// A matrix with another number of columns is refused; with the checks off a valid call is
/// the same.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    check(test::raises([&] { (void)P.linear_map(Tensor({{1.0, 2.0, 3.0}})); },
                       Error::dimension_mismatch),
          "three columns");
    const Tensor on = P.linear_map(Tensor({{1.0, 2.0}})).sigma();
    ChecksScope off(false);
    check(close(P.linear_map(Tensor({{1.0, 2.0}})).sigma(), on, 0), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        linear_map_known(b);
        linear_map_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope linear_map");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
