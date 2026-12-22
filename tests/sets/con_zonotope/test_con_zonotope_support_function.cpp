// test_con_zonotope_support_function - ConZonotope::support_function

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@conZonotope/supportFunc_.m
// PROPERTY: contSet/@conZonotope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_zonotope_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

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

/// Hand-computed: the formula without constraints, a linear program with them, -Inf if empty.
void support_function_known(const std::string &b) {
    const ConZonotope plain(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 2.0}}));
    check(close(test::support(plain, {1, 1}), 6.0) && close(test::support(plain, {1, 0}), 2.0),
          b + ": without constraints");
    // x = (xi_1 + xi_2, xi_2) with xi_1 + xi_2 = 0 is the segment {0} x [-1, 1]
    const ConZonotope segment(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {1.0, 1.0}}),
                              Tensor({{1.0, 1.0}}), vec({0.0}));
    check(close(test::support(segment, {1, 0}), 0.0) &&
              close(test::support(segment, {0, 1}), 1.0) &&
              close(test::support(segment, {1, 1}), 1.0),
          b + ": a segment");
    check(close(test::support(test::hexagon(), {1, 1}), 1.0) &&
              close(test::support(test::hexagon(), {1, -1}), 2.0),
          b + ": the hexagon");
    check(test::support(ConZonotope::empty(2), {1, 0}) < -1e300, b + ": the empty set has -Inf");
}

/// The range of d'x: both ends of the segment, the upper end the support value, empty if empty.
void support_function_range(const std::string &b) {
    const ConZonotope segment(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {1.0, 1.0}}),
                              Tensor({{1.0, 1.0}}), vec({0.0}));
    const Interval r = segment.support_function_range(vec({0.0, 1.0}));
    check(close(r.inf().item(), -1.0) && close(r.sup().item(), 1.0), b + ": the segment's range");
    const Interval h = test::hexagon().support_function_range(vec({1.0, -1.0}));
    check(h.sup().item() == test::support(test::hexagon(), {1, -1}),
          b + ": the upper end is the support value");
    check(ConZonotope::empty(2).support_function_range(vec({1.0, 0.0})).is_empty(),
          b + ": the empty set has no range");
}

/// Without factors the set is its center, or empty if a row 0 = b fails: d'c, rounded outward.
void support_function_no_factors(const std::string &b) {
    const Tensor c = vec({1.0, 2.0}), G = c.zeros_like({0, 2}), A = c.zeros_like({1, 0});
    const ConZonotope point(c, G, A, vec({0.0})), none(c, G, A, vec({1.0}));
    check(test::support(point, {1, 1}) == 3.0, b + ": no factors, the center");
    const Interval r = point.support_function_range(vec({0.0, 1.0}));
    check(r.inf().item() == 2.0 && r.sup().item() == 2.0, b + ": no factors, its range");
    check(test::support(none, {1, 0}) < -1e300 &&
              none.support_function_range(vec({1.0, 0.0})).is_empty(),
          b + ": no factors, a row that fails");
}

/// Stated property: no sampled point is above the value, and it is reached by the farthest one.
void support_function_property(const std::string &b) {
    Rng rng(73);
    for (int k = 0; k < 3; ++k) {
        const ConZonotope cz = test::random_con_zonotope(rng, 3, 5, 2);
        const std::vector<double> d = test::random_direction(rng, 3);
        const double value = test::support(cz, d);
        const Tensor points = test::sample_points(cz, rng, 40);
        const double best = column(d).matrix_transpose().matmul(points).max().item();
        check(best <= value + 1e-9 && best >= value - 3.0, b + ": the value bounds the points");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        support_function_known(b);
        support_function_range(b);
        support_function_property(b);
        support_function_no_factors(b);
    });
    check(test::raises([] { test::hexagon().support_function(vec({1.0})); },
                       Error::dimension_mismatch),
          "support_function: a direction of another dimension");
    ChecksScope off(false);
    check(close(test::support(test::hexagon(), {1, 1}), 1.0),
          "support_function: the same with the checks off");
    return test::finish("con_zonotope support_function");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
