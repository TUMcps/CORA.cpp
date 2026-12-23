// nn_line_testing - the intervals and the comparison of the tests of the activations' lines
//
// See also: test_lean_nn_relaxation.cpp, test_lean_nn_zono_lines.cpp

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_layers.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace test::nn_lines {

namespace oracle = test::oracle;
using cora::Tensor;
using cora::nn::Activation;
using cora::nn::PrivLine;

/// Intervals [l, u] as columns (n, 1): random ones of every scale, plus points and intervals at
/// zero.
inline std::pair<Tensor, Tensor> boxes(oracle::Random &rnd, int64_t n) {
    std::vector<double> l, u;
    for (int64_t i = 0; i < n; ++i) {
        const double scale = std::pow(10.0, double(i % 7) - 3.0);
        const double a = rnd.scalar() * scale, b = rnd.scalar() * scale;
        l.push_back(std::min(a, b));
        u.push_back(std::max(a, b));
    }
    // a point, an interval ending at zero, one starting at zero
    l.insert(l.end(), {0.75, -2.0, 0.0});
    u.insert(u.end(), {0.75, 0.0, 3.0});
    const auto m = int64_t(l.size());
    return {Tensor::from_data(l, {m, 1}), Tensor::from_data(u, {m, 1})};
}

/// Intervals for the monotone lines: softplus anywhere up to 40, root at x >= 0 and inv_sqrt_root
/// at x > 0 from 1e-6 to 1e4; widths from 1e-9 (1e-8 off lean, where an ulp of torch's sqrt moves
/// the line fitted to a narrower interval beyond tol) to 100 times the scale, plus points, edges.
inline std::pair<Tensor, Tensor> monotone_boxes(oracle::Random &rnd, int64_t n, Activation a) {
    const double narrowest = oracle::pass() == "lean" ? -9.0 : -8.0;
    std::vector<double> l, u;
    for (int64_t i = 0; i < n; ++i) {
        if (a == Activation::softplus) {
            const double x = rnd.uniform(-40.0, 30.0);
            l.push_back(x);
            u.push_back(std::min(x + std::pow(10.0, rnd.uniform(narrowest, 1.5)), 40.0));
        } else {
            const double x = std::pow(10.0, rnd.uniform(-6.0, 4.0));
            l.push_back(x);
            u.push_back(x + x * std::pow(10.0, rnd.uniform(narrowest, 2.0)));
        }
    }
    // a point, then the intervals at the edges of each domain
    if (a == Activation::softplus) {
        l.insert(l.end(), {0.75, -2.0, 0.0, -700.0, -1e-300});
        u.insert(u.end(), {0.75, 0.0, 3.0, -690.0, 1e-300});
    } else if (a == Activation::root) {
        l.insert(l.end(), {4.0, 0.0, 0.0, 0.0});
        u.insert(u.end(), {4.0, 0.0, 3.0, 1e-300});
    } else {
        l.insert(l.end(), {4.0, 1e-6, 0.5});
        u.insert(u.end(), {4.0, 1e-6 * (1.0 + std::pow(10.0, narrowest)), 1e4});
    }
    const auto m = int64_t(l.size());
    return {Tensor::from_data(l, {m, 1}), Tensor::from_data(u, {m, 1})};
}

/// The line against the oracle's over the intervals [l, u]: bit for bit on lean; on another backend
/// by its values at both ends and its radius within the pass's tolerance of the line's scale (an
/// ulp of exp makes a narrow interval's slope ill-conditioned, not its values).
inline void check(const std::string &kind, const PrivLine &line, const cora::lean::NnLine &lean,
                  const Tensor &l, const Tensor &u) {
    if (oracle::pass() == "lean") {
        // + 0.0: the wire prints -0 as 0 (a ReLU off below has the zero line -0)
        oracle::check(kind + " slope", line.slope + 0.0, lean.slope);
        oracle::check(kind + " offset", line.offset + 0.0, lean.offset);
        oracle::check(kind + " radius", line.radius + 0.0, lean.error);
        return;
    }
    // the values at the ends and the radius, per interval
    const std::vector<double> lv = l.data(), uv = u.data(), m = line.slope.data(),
                              o = line.offset.data(), r = line.radius.data();
    const std::vector<double> m2 = lean.slope.gather().data(), o2 = lean.offset.gather().data(),
                              r2 = lean.error.gather().data();
    const double tol = cora::resolve_tol(oracle::tolerance());
    bool ok = m.size() == m2.size() && o.size() == o2.size() && r.size() == r2.size();
    for (std::size_t i = 0; ok && i < m.size(); ++i) {
        const double scale = std::max(
            {1.0, std::abs(m[i] * lv[i]), std::abs(m[i] * uv[i]), std::abs(o[i]), std::abs(r[i])});
        const auto near = [&](double a, double b) { return std::abs(a - b) <= tol * scale; };
        ok = near(m[i] * lv[i] + o[i], m2[i] * lv[i] + o2[i]) &&
             near(m[i] * uv[i] + o[i], m2[i] * uv[i] + o2[i]) && near(r[i], r2[i]);
    }
    test::check(ok, oracle::op_name() + ": " + kind + ", the oracle's line within tol on " +
                        oracle::pass());
}

} // namespace test::nn_lines

// ---------------------------------------  END OF CODE  ---------------------------------------- //
