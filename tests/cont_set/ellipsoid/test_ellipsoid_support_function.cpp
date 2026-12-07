// test_ellipsoid_support_function - Ellipsoid support_function: d'q + sqrt(d'Qd)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/supportFunc_.m
// PROPERTY: contSet/@ellipsoid/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "ellipsoid_testing.h"
#include "testing.h"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::column;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed along the axes and a diagonal; a point; the empty ellipsoid has -Inf.
void support_known(const std::string &b) {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    check(close(E.support_function(vec({1.0, 0.0})), {3.0}, 1e-14), b + ": d = (1, 0)");
    check(close(E.support_function(vec({0.0, 1.0})), {3.0}, 1e-14), b + ": d = (0, 1)");
    check(close(E.support_function(vec({1.0, 1.0})), {3.0 + std::sqrt(5.0)}, 1e-14),
          b + ": d = (1, 1)");
    check(close(Ellipsoid(vec({1.0, 2.0}), Tensor::zeros({2, 2})).support_function(vec({2.0, 1.0})),
                {4.0}, 0),
          b + ": a point");
    check(Ellipsoid::empty(2).support_function(vec({1.0, 0.0})).item() ==
              -std::numeric_limits<double>::infinity(),
          b + ": empty");
    const Ellipsoid batch(Tensor::stack({vec({0.0}), vec({1.0})}, 0),
                          Tensor::stack({Tensor({{4.0}}), Tensor({{9.0}})}, 0));
    check(close(batch.support_function(vec({1.0})), Tensor::from_data({2.0, 4.0}, {2}), 0),
          b + ": a batch");
}

/// Stated property: no boundary point goes beyond it, and q + Q d / sqrt(d'Qd) attains it.
void support_property(const std::string &b) {
    Rng rng(89);
    for (int k = 0; k < 6; ++k) {
        const Ellipsoid E = test::random_ellipsoid(rng, 3, k == 5 ? 2 : -1);
        const std::vector<double> d = test::random_direction(rng, 3);
        const double value = test::support(E, d);
        const Tensor P = test::ellipsoid_points(E, rng, 40, true);
        check(P.matmul(column(d)).max().item() <= value + 1e-9, b + ": the points stay below");
        const Tensor Qd = E.Q().matmul(column(d));
        const double spread = std::sqrt(column(d).matrix_transpose().matmul(Qd).item());
        check(close(column(d).matrix_transpose().matmul(E.q().expand_dims(-1) + Qd / spread).item(),
                    value, 1e-9),
              b + ": the tip attains it");
    }
}

/// A direction of the wrong size is refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    check(test::raises([&] { E.support_function(vec({1.0})); }, Error::dimension_mismatch),
          "support_function: dimension");
    ChecksScope off(false);
    check(close(E.support_function(vec({1.0, 0.0})), {3.0}, 1e-14),
          "support_function: same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        support_known(b);
        support_property(b);
    });
    checks_and_their_switch();
    return test::finish("ellipsoid support_function");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
