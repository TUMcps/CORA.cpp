// test_lean_nn_backward_lines - the planes and lines of the backward pass against CORALean
//
// Bit for bit against the oracle, every rounding cost of CORALean's definitions zero at nearest:
// the planes above and below a product at mixes in [0, 1] and beyond (nnLayer.productPlanes) and a
// softmax's upper line, also at sums without one (nnLayer.softmaxUpperLine).

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: tests verify's backward lines (CORA has no backward pass through these layers)
// ORACLE: coracpp/neuralNetwork/product_planes
// ORACLE: coracpp/neuralNetwork/softmax_upper_line

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/nonlinear/exp.h"
#include "cora/nn/layer/nonlinear/reciprocal.h"
#include "cora/nn/neural_network/neural_network.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The planes of products on zonotopes with an interval center, above and below.
void product_planes(oracle::Random &rnd) {
    for (const auto &[n, q] : std::vector<std::pair<int64_t, int64_t>>{{1, 1}, {3, 4}, {6, 9}}) {
        const Tensor c = rnd.vector(2 * n), G = rnd.matrix(2 * n, q);
        const Tensor dr = rnd.vector(2 * n).abs() * 0.1;
        const Tensor r = G.abs().sum(1, true) + dr, l = c - r, u = c + r * 0.75;
        const Tensor mix = rnd.vector(n).abs() * 1.5, side = rnd.vector(n) + 0.5;
        // CORA.cpp's batch: one set, one row of the sign of `up`
        const auto row = [](const Tensor &t) { return t.reshape({1, t.numel()}); };
        const PrivLine line =
            priv_product_line(row(c), G.matrix_transpose().expand_dims(0), row(dr));
        for (const bool up : {false, true}) {
            const Tensor lam = row(c).full_like({1, 1, 2 * n}, up ? -1.0 : 1.0);
            const ProductPlanes P = priv_product_planes(
                row(l), row(u), line.slope, line.offset - line.radius, line.offset + line.radius,
                lam, mix.reshape({1, 1, n}), side.reshape({1, 1, n}));
            const lean::NnPlanes lean = lean::product_planes(c, G, dr, l, u, mix, side, up);
            oracle::check("plane slope a", P.sa.reshape({n, 1}), lean.slope_a);
            oracle::check("plane slope b", P.sb.reshape({n, 1}), lean.slope_b);
            oracle::check("plane offset", P.off.reshape({n, 1}), lean.offset);
        }
    }
}

/// A softmax's upper line; a sum whose lower bound is not positive has none.
void softmax_line(oracle::Random &rnd) {
    for (const auto &[n, m] :
         std::vector<std::pair<int64_t, int64_t>>{{1, 1}, {2, 1}, {5, 3}, {8, 8}}) {
        const Tensor W = rnd.matrix(m, n).abs(), b = rnd.vector(m).abs() * 0.1;
        const NeuralNetwork nn(
            {{rnd.matrix(n, n), Tensor::zeros({n})}, Exp(), {W, b.squeeze(-1)}, Reciprocal()});
        const ZonoNet net(nn, kInf, kInf, "singh", "length");
        for (const double width : {0.0, 1e-9, 0.5, 4.0}) {
            const Tensor ld = rnd.vector(n) - 1.0, ud = ld + rnd.vector(n).abs() * width;
            const Tensor lc = W.matmul(ld.exp()) + b, uc = W.matmul(ud.exp()) + b;
            // the first row's sum at the wide intervals down to zero: no line
            const Tensor first = lc.arange_like(m).reshape({m, 1}).equal(0.0 * lc);
            const Tensor l = width == 4.0 ? Tensor::where(first, 0.0 * lc, lc) : lc;
            const SoftmaxLine line =
                priv_softmax_line(net, 1, l.reshape({1, m}), uc.reshape({1, m}), ld.reshape({1, n}),
                                  ud.reshape({1, n}));
            const lean::NnSoftmaxLine lean = lean::softmax_upper_line(W, b, l, uc, ld, ud);
            const std::vector<double> ok = line.ok.data();
            bool same = ok.size() == lean.exists.size();
            for (std::size_t i = 0; same && i < ok.size(); ++i) {
                same = (ok[i] > 0) == lean.exists[i];
            }
            test::check(same, "the rows with a line are the oracle's");
            oracle::check("softmax line offset", line.a.reshape({m, 1}), lean.offset);
            oracle::check("softmax line scale", line.g.reshape({m, 1}), lean.scale);
            // without a line in any row the oracle has no exponentials to give
            if (line.ok.max().item() > 0) {
                oracle::check("softmax line exps", line.e0.reshape({n, 1}), lean.e);
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("nnLayer.productPlanes", product_planes);
    oracle::run("nnLayer.softmaxUpperLine", softmax_line);
    return test::finish("the lines of the backward pass against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
