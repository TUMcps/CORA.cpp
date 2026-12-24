// test_lean_nn_zono_lines - the lines that priv_other_line picks against CORALean
//
// Bit for bit on lean against nnLayer.relaxation, by the name of the activation and with both
// methods: sign, floor, the square, exp, 1 / max(x, 1), x^3, 1 / x, sin and cos over intervals
// (narrow ones and intervals of many periods), the sigmoid's and tanh's line of "bounds" (points,
// a few ulps, far tails too), and the monotone lines of softplus, root and inv_sqrt_root on
// intervals of every scale. Another backend compares the values at the interval's ends.

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       23-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: tests the choice of verify's lines (CORA has no zonotope line of these)
// CORA.cpp: coracpp/neuralNetwork/zono_lines
// CORA.cpp: coracpp/neuralNetwork/zono_bounds_line
// ORACLE: coracpp/neuralNetwork/zono_lines
// ORACLE: nn/layers/nonlinear/nnSigmoidLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "nn_line_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;
namespace lines = test::nn_lines;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Intervals for sin and cos: ends up to 1000, widths from 1e-9 to many periods, and around pi / 2.
std::pair<Tensor, Tensor> aux_trig_boxes(oracle::Random &rnd, int64_t n) {
    std::vector<double> l, u;
    for (int64_t i = 0; i < n; ++i) {
        const double a = rnd.uniform(-1000.0, 1000.0), w = std::pow(10.0, rnd.uniform(-9.0, 2.5));
        l.push_back(a);
        u.push_back(a + w);
    }
    // an interval of 50 periods, one at the maximum of sin, one ending a hair past it
    l.insert(l.end(), {-157.0, 1.5707963267948966, 1.0});
    u.insert(u.end(), {157.0, 1.5707963267948966, 1.5707963267948968});
    const auto m = int64_t(l.size());
    return {Tensor::from_data(l, {m, 1}), Tensor::from_data(u, {m, 1})};
}

/// Intervals for exp: u at most 40 (no overflow), widths from 0 to 30, and two subnormal widths.
std::pair<Tensor, Tensor> aux_exp_boxes(oracle::Random &rnd, int64_t n) {
    std::vector<double> l, u;
    for (int64_t i = 0; i < n; ++i) {
        const double a = rnd.uniform(-30.0, 30.0), w = std::pow(10.0, rnd.uniform(-9.0, 1.4));
        l.push_back(a);
        u.push_back(std::min(a + w, 40.0));
    }
    l.insert(l.end(), {0.5, 1e-310, -700.0});
    u.insert(u.end(), {0.5, 2e-310, -690.0});
    const auto m = int64_t(l.size());
    return {Tensor::from_data(l, {m, 1}), Tensor::from_data(u, {m, 1})};
}

/// Intervals for the sigmoid and tanh: widths from 1e-15 to 100 around centers up to 40, points,
/// widths of 1 and 3 ulps, intervals that end at zero, far tails.
std::pair<Tensor, Tensor> aux_smooth_boxes(oracle::Random &rnd, int64_t n) {
    std::vector<double> l, u;
    for (int64_t i = 0; i < n; ++i) {
        const double a = rnd.uniform(-40.0, 40.0), w = std::pow(10.0, rnd.uniform(-15.0, 2.0));
        l.push_back(a);
        u.push_back(a + w);
    }
    const double next = std::nextafter(0.7, 1.0);
    l.insert(l.end(), {0.7, 0.7, 0.7, -2.0, 0.0, -1e-20, -50.0, 30.0});
    u.insert(u.end(), {0.7, next, next + 2.0 * (next - 0.7), 0.0, 3.0, 1e-20, -45.0, 50.0});
    const auto m = int64_t(l.size());
    return {Tensor::from_data(l, {m, 1}), Tensor::from_data(u, {m, 1})};
}

/// The line of the activation, picked by its name with both methods, against the oracle's kind.
void aux_kind(const std::string &kind, Activation a, const Tensor &l, const Tensor &u,
              const std::string &slope = "") {
    const lean::NnLine line = slope.empty() ? lean::relaxation(kind, l, u)
                                            : lean::relaxation(kind, l, u, Tensor(), slope);
    for (const std::string method : {"bounds", "singh"}) {
        lines::check(kind + " with " + method, priv_other_line(a, l, u, method), line, l, u);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("nnLayer.relaxation")) {
        return 0;
    }
    oracle::run("nnLayer.relaxation", [&](oracle::Random &rnd) {
        for (const int64_t n : {1, 6, 40}) {
            // the lines on every interval
            const auto [l, u] = lines::boxes(rnd, n);
            aux_kind("sign", Activation::sign, l, u);
            aux_kind("square", Activation::square, l, u);
            aux_kind("reciprocal", Activation::reciprocal, l, u);
            aux_kind("cube", Activation::cube, l, u);
            // 1 / x on intervals above zero
            const Tensor pl = l.abs() + 1e-3, pu = pl + (u - l);
            aux_kind("inverse", Activation::inverse, pl, pu);
            // sin and cos on the same intervals, and on intervals of up to many periods
            const auto [tl, tu] = aux_trig_boxes(rnd, n);
            for (const auto &[bl, bu] : {std::pair{l, u}, std::pair{tl, tu}}) {
                aux_kind("sin", Activation::sin, bl, bu);
                aux_kind("cos", Activation::cos, bl, bu);
            }
            // exp without an overflow
            const auto [el, eu] = aux_exp_boxes(rnd, n);
            aux_kind("exp", Activation::exp, el, eu);
        }
        // the reciprocal's value at 1, an ulp above the value at u in exact arithmetic the same
        const Tensor hl = Tensor::from_data({0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5}, {7, 1}),
                     hu = Tensor::from_data({24.5, 49.0, 53.5, 80.5, 93.5, 98.5, 1.5}, {7, 1});
        aux_kind("reciprocal", Activation::reciprocal, hl, hu);
        // the floor, and the sigmoid's and tanh's line of "bounds" on intervals of a few ulps too
        for (const int64_t n : {1, 6, 40}) {
            const auto [l, u] = lines::boxes(rnd, n);
            aux_kind("floor", Activation::floor, l, u);
            const auto [sl, su] = aux_smooth_boxes(rnd, n);
            for (const auto &[kind, a] : std::vector<std::pair<std::string, Activation>>{
                     {"sigmoid", Activation::sigmoid}, {"tanh", Activation::tanh}}) {
                lines::check(kind + " with bounds", priv_other_line(a, sl, su, "bounds"),
                             lean::relaxation(kind, sl, su, Tensor(), "bounds"), sl, su);
            }
        }
        // the monotone lines: Singh's in both methods, on intervals of every scale
        for (const int64_t n : {1, 6, 60}) {
            for (const auto &[kind, a] : std::vector<std::pair<std::string, Activation>>{
                     {"softplus", Activation::softplus},
                     {"root", Activation::root},
                     {"invSqrt", Activation::inv_sqrt_root}}) {
                const auto [l, u] = lines::monotone_boxes(rnd, n, a);
                aux_kind(kind, a, l, u, "singh");
            }
        }
    });
    return test::finish("the lines by the activation's name against CORALean");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
