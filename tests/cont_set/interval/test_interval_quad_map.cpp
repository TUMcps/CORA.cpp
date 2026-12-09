// test_interval_quad_map - interval quad_map: a quadratic map of intervals, enclosed by an interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/quadMap.m
// PROPERTY: contSet/@interval/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// 2 x^2 on [-1, 1] is enclosed by [0, 2] (exact here); x1 x2 on [1, 2] x [-1, 3] by [-3, 6]
/// (CORA's zonotope map: center 1.5, generators 3, 0.5, 1).
void quad_map_by_hand(const std::string &b) {
    const Interval I(vec({-1.0}), vec({1.0}));
    const Interval R = I.quad_map({Tensor({{2.0}})});
    check(close(R.inf(), std::vector<double>{0}, 1e-14) &&
              close(R.sup(), std::vector<double>{2}, 1e-14),
          b + ": 2 x^2 on [-1, 1]");
    const Interval X(vec({1.0}), vec({2.0})), Y(vec({-1.0}), vec({3.0}));
    const Interval M = X.quad_map(Y, {Tensor({{1.0}})});
    check(close(M.inf(), std::vector<double>{-3}, 1e-14) &&
              close(M.sup(), std::vector<double>{6}, 1e-14),
          b + ": x1 x2 on [1, 2] x [-1, 3]");
}

/// It is the interval enclosure of Zonotope::quad_map of the zonotopes of the intervals, and
/// encloses the map of sampled points.
void quad_map_is_the_hull_of_the_zonotope_map(const std::string &b) {
    cora::Rng rng(141);
    const Interval I = Interval::generate_random(rng, 3), J = Interval::generate_random(rng, 3);
    std::vector<Tensor> Q;
    for (int i = 0; i < 2; ++i) {
        std::vector<double> data(9);
        rng.normal(data.data(), data.size(), 1.0);
        Q.push_back(Tensor::from_data(data, {3, 3}));
    }
    const Zonotope ZI(I.center(), I.half_width().expand_dims(-1).diag()),
        ZJ(J.center(), J.half_width().expand_dims(-1).diag());
    const Interval via_zonotope = ZI.quad_map(Q).interval();
    const Interval R = I.quad_map(Q);
    check(close(R.inf(), via_zonotope.inf(), 1e-12) && close(R.sup(), via_zonotope.sup(), 1e-12),
          b + ": the hull of the zonotope's map");
    const Interval M = I.quad_map(J, Q);
    // the points as CORA's columns (n, 50)
    const Tensor x = ZI.rand_point(50, rng).matrix_transpose(),
                 y = ZJ.rand_point(50, rng).matrix_transpose();
    for (int k = 0; k < 50; ++k) {
        const Tensor p = x.slice(-1, k, k + 1), q = y.slice(-1, k, k + 1);
        // the image of points of both intervals
        const Tensor image = Tensor::concat({p.matrix_transpose().matmul(Q[0]).matmul(q),
                                             p.matrix_transpose().matmul(Q[1]).matmul(q)},
                                            0);
        check(M.contains(image.squeeze(-1), 1e-9), b + ": the image of points of both intervals");
    }
}

/// An unbounded interval and a matrix of intervals are refused; with the checks off the interval is
/// the same.
void checks_and_their_switch() {
    const double inf = std::numeric_limits<double>::infinity();
    const Interval I(vec({0.0}), vec({1.0}));
    check(test::raises([&] { Interval(vec({0.0}), vec({inf})).quad_map({Tensor({{1.0}})}); },
                       Error::wrong_value),
          "quad_map: an unbounded interval");
    check(test::raises([&] { I.quad_map(Interval(vec({0.0}), vec({inf})), {Tensor({{1.0}})}); },
                       Error::wrong_value),
          "quad_map: an unbounded second interval");
    check(test::raises([&] { I.quad_map({Tensor({{1.0, 0.0}, {0.0, 1.0}})}); },
                       Error::dimension_mismatch),
          "quad_map: a matrix of the wrong size");
    check(test::raises(
              [&] { I.quad_map(Interval(vec({0.0, 0.0}), vec({1.0, 1.0})), {Tensor({{1.0}})}); },
              Error::dimension_mismatch, "quad_map: the intervals differ"),
          "quad_map: a second interval of another dimension");
    ChecksScope off(false);
    check(close(I.quad_map({Tensor({{1.0}})}).sup(), std::vector<double>{1}, 1e-14),
          "quad_map: checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        quad_map_by_hand(b);
        quad_map_is_the_hull_of_the_zonotope_map(b);
    });
    checks_and_their_switch();
    return test::finish("interval quad_map");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
