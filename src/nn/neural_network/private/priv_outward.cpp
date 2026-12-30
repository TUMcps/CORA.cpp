// priv_outward - what the steps of verify's bounds may round, as an addition to a radius or offset
//
// See priv_outward.h. The products are the usual sums of products, in any order, with or without
// fused multiply-adds, and a kernel may flush to zero; none is a fast (Strassen-like) product. The
// formulas are derived by hand (docs/nn_verification.md, "Outward rounding"), not proven.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA rounds to nearest and does not count the error
// CORA.cpp: coracpp/neuralNetwork/outward_rounding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/neural_network/private/priv_outward.h"

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/layer/private/priv_linear_plan.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kUnit = 0x1p-53;    ///< the relative error of an operation to nearest
constexpr double kLeast = 0x1p-1022; ///< the least normal number: what is lost by a flush to zero

/// Raises unless M is in float64, whose unit the formulas have.
void aux_check_dtype(const Tensor &M) {
    if (M.dtype() != DType::float64) { // NOLINT(backend): kUnit is float64's
        CORA_FAIL(Error::not_supported, "outward rounding is in float64");
    }
}

/// The products behind an entry of the layer's map, at most.
double aux_terms(const Layer &layer) {
    if (!layer.plan) {
        return double(layer.inputs());
    }
    // a convolution by its patches or its folds, a gather by one factor
    const LinearPlan &plan = *layer.plan;
    if (!plan.conv) {
        return 1.0;
    }
    return double(plan.transposed ? plan.fold * plan.cout : plan.offsets * plan.cin);
}

/// The computed sum |c| + sum_i |G_i| + dr + more of a set (the last two if defined).
Tensor aux_size(const Tensor &c, const Tensor &G, const Tensor &dr, const Tensor &more) {
    Tensor size = c.abs() + G.abs().sum(1);
    for (const Tensor &radius : {dr, more}) {
        size = radius.defined() ? size + radius : size;
    }
    return size;
}

/// The sizes behind an entry of a layer's linear part, and the terms that they sum.
struct LinearSize {
    Tensor size;
    double terms;
};

/// |W| sizes[0] + |b| and the residuals' shares |R_i| sizes[i + 1] of layer k.
LinearSize aux_linear_size(const ZonoNet &net, std::size_t k, const std::vector<Tensor> &sizes) {
    // (the windows' net has a bias per set, with an axis for the rows)
    const Tensor bias = net.b[k].abs();
    LinearSize s{net.map_abs(k, sizes[0]) + (bias.ndim() == 3 ? bias.squeeze(1) : bias),
                 aux_terms(net.maps[k]) + 1.0};
    for (std::size_t i = 0; i < net.residuals[k].size(); ++i) {
        s.size = s.size + net.residual(k, i, sizes[i + 1], true, false);
        const auto &map = net.residuals[k][i].map;
        s.terms += map ? aux_terms(*map) : 1.0;
    }
    return s;
}

/// The sizes of a product layer's output [a o b; 0] at the sizes m of [a; b].
Tensor aux_product_size(const Tensor &m) {
    const auto [a, b] = priv_halves(m, -1);
    return Tensor::concat({priv_rounded_up(1.0, a.multiply(b)), b.zeros_like()}, -1);
}

/// The entries of `sizes` (of each output, the input first) that layer k reads.
std::vector<Tensor> aux_read(const ZonoNet &net, std::size_t k, const std::vector<Tensor> &sizes) {
    std::vector<Tensor> read{sizes[std::size_t(net.sources[k] + 1)]};
    for (const auto &r : net.residuals[k]) {
        read.push_back(sizes[std::size_t(r.source + 1)]);
    }
    return read;
}

/// The sizes of the input (undefined: no activation) and of the output of layer k's activation, at
/// its input's bounds and the sizes of the outputs before it.
std::pair<Tensor, Tensor> aux_layer_sizes(const ZonoNet &net, std::size_t k,
                                          const std::vector<Tensor> &sizes,
                                          const std::pair<Tensor, Tensor> &bounds) {
    const Activation act = net.activations[k];
    if (act == Activation::identity) {
        const LinearSize s = aux_linear_size(net, k, aux_read(net, k, sizes));
        return {Tensor(), priv_rounded_up(s.terms, s.size)};
    }
    // refused: an activation without a formula
    if (act != Activation::relu && act != Activation::product) {
        CORA_FAIL(Error::not_supported, "outward rounding has no formula for the activation");
    }
    // a ReLU's output is at most its input
    const Tensor m = bounds.first.abs().maximum(bounds.second.abs());
    return {m, act == Activation::product ? aux_product_size(m) : m};
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The helper --------------------------------------------------------------------------------------

Tensor priv_rounding(double terms, double operations, const Tensor &M) {
    // 1. in float64 alone; the relative error of the sums, without the factor 2
    aux_check_dtype(M);
    const double share = (terms + 4.0) * kUnit;

    // 2. the formula holds for so many terms only
    if (!(share <= 0x1p-10)) {
        return M.full_like(M.shape(), kInf);
    }

    // 3. the relative errors, and what is lost by flushes to zero
    const Tensor e = M * (2.0 * share) + 4.0 * operations * kLeast;

    // 4. no bound where the sizes are not finite (NaN too)
    return Tensor::where(M.less(M.full_like({1}, kInf)), e, e.full_like({1}, kInf));
}

Tensor priv_rounded_up(double terms, const Tensor &S) {
    // 1. the sum and its own error
    return S + priv_rounding(terms, terms, S);
}


// The set -----------------------------------------------------------------------------------------

Tensor priv_set_size(const Tensor &c, const Tensor &G, const Tensor &dr, const Tensor &more) {
    // 1. the center, the generators and the radii, their sum rounded up
    return priv_rounded_up(double(G.shape()[1]) + 3.0, aux_size(c, G, dr, more));
}

Tensor priv_linear_rounding(const ZonoNet &net, std::size_t k, const std::vector<Tensor> &sizes,
                            int64_t rows) {
    // 1. the sizes through the weights, and the bias
    const LinearSize s = aux_linear_size(net, k, sizes);

    // 2. the center, each generator and the radius have so many terms each
    const auto r = double(rows);
    return priv_rounding(s.terms + r + 4.0, s.terms * (r + 2.0), s.size);
}

Tensor priv_interval_rounding(const Tensor &c, const Tensor &G, const Tensor &dr) {
    // 1. one sum over the generators, the center and the radius
    const double terms = double(G.shape()[1]) + 3.0;
    return priv_rounding(terms, terms, aux_size(c, G, dr, Tensor()));
}

Tensor priv_relu_ends_rounding(const Tensor &a, const Tensor &l, const Tensor &u) {
    // 1. the ends of relu(z) - a z at l, 0 and u
    const Tensor size = (a.abs() + 1.0).multiply(l.abs().maximum(u.abs()));
    const Tensor e = priv_rounding(8.0, 8.0, size);

    // 2. a stable neuron's line is exact
    return Tensor::where(priv_crossing(l, u), e, e.zeros_like());
}

PrivLine priv_rounded_relu_line(const PrivLine &line, const Tensor &l, const Tensor &u) {
    // 1. the error to the radius
    return {line.slope, line.offset, line.radius + priv_relu_ends_rounding(line.slope, l, u)};
}

Tensor priv_activation_rounding(Activation act, const PrivLine &line, const Tensor &c,
                                const Tensor &G, const Tensor &dr) {
    // 1. the sizes of the image (a product's: of both its terms), its offset and its error
    const Tensor M = priv_slope_times(act, line.slope.abs(), priv_set_size(c, G, dr)) +
                     line.offset.abs() + line.radius.abs();

    // 2. the center, each generator and the radius
    const auto r = double(G.shape()[1]);
    return priv_rounding(r + 6.0, 3.0 * r + 6.0, M);
}


// The rows ----------------------------------------------------------------------------------------

Tensor priv_output_rounding(const Tensor &c, const Tensor &G, const Tensor &dr,
                            const Tensor &abs_AT, const Tensor &b) {
    // 1. the sizes through |A|, and the offsets
    const Tensor M = priv_set_size(c, G, dr).matmul(abs_AT) + b.abs();

    // 2. the sums over the outputs and the generators, and the subtraction
    const auto n = double(abs_AT.shape()[0]), r = double(G.shape()[1]);
    return priv_rounding(2.0 * n + r + 4.0, n * (r + 2.0) + 2.0, M);
}

Tensor priv_lower_minus(const Tensor &v, const Tensor &b, bool outward) {
    // 1. to nearest
    const Tensor lower = v - b;

    // 2. less the error of this subtraction and the next
    return outward ? lower - priv_rounding(2.0, 2.0, v.abs() + b.abs()) : lower;
}


// The backward pass -------------------------------------------------------------------------------

PrivBackwardRounding::PrivBackwardRounding(const ZonoNet &net, std::size_t top, const Tensor &x,
                                           const Tensor &rad,
                                           const std::vector<std::pair<Tensor, Tensor>> &bounds)
    : net_(net), reach_(x.abs() + rad) {
    // 1. the input's sizes
    sizes_.push_back(priv_rounded_up(2.0, reach_));

    // 2. those of each layer's activation's input and output
    for (std::size_t k = 0; k < top; ++k) {
        auto [input, output] = aux_layer_sizes(net, k, sizes_, bounds[k]);
        inputs_.push_back(std::move(input));
        sizes_.push_back(std::move(output));
    }
}

void PrivBackwardRounding::activation(std::size_t k, const Tensor &lam, const Tensor &a,
                                      const Tensor &o, const Tensor &beta) {
    // 1. the sizes of the activation's input, and of the lines on it
    const Tensor &m = inputs_[k];
    const Tensor lines = priv_slope_times(net_.activations[k], a.abs(), m) + o.abs();

    // 2. the slopes' products and the offsets' sum
    const auto n = double(lam.shape()[2]);
    aux_add(lam, priv_rounding(n + 6.0, 4.0, lines), n + 4.0, {m});

    // 3. the multipliers beside them
    if (beta.defined()) {
        aux_add(beta, priv_rounding(n + 6.0, 4.0, m), 1.0, {m});
    }
}

void PrivBackwardRounding::linear(std::size_t k, const Tensor &lam) {
    // 1. the sizes of what the layer reads
    const std::vector<Tensor> read = aux_read(net_, k, sizes_);

    // 2. a coefficient sums over the outputs, and over the layers that read the same output
    const double n = double(lam.shape()[2]) + double(net_.W.size());
    aux_add(lam, priv_rounding(n + 4.0, n, aux_linear_size(net_, k, read).size), n, read);
}

void PrivBackwardRounding::constant(const Tensor &c) {
    // 1. its size
    constants_ = constants_.defined() ? constants_ + c.abs() : c.abs();
    count_ += 1.0;
}

Tensor PrivBackwardRounding::lost(const Tensor &lam) const {
    // 1. the sizes of the input interval's sum and of the constants
    const auto n = double(lam.shape()[2]);
    Tensor M = lam.abs().matmul(reach_.expand_dims(-1)).squeeze(-1);
    M = constants_.defined() ? M + constants_ : M;

    // 2. their rounding
    const Tensor e = priv_rounding(2.0 * n + count_ + 4.0, 2.0 * n + count_, M);

    // 3. with the shares of the steps, rounded up
    return priv_rounded_up(widest_ + n + count_ + 8.0, lost_.defined() ? lost_ + e : e);
}

void PrivBackwardRounding::aux_add(const Tensor &lam, const Tensor &e, double n,
                                   const std::vector<Tensor> &m) {
    // 1. the relative errors
    Tensor share = lam.abs().matmul(e.expand_dims(-1)).squeeze(-1);

    // 2. a flush to zero: at most `least` in each coefficient, and in each term of the constant
    for (const Tensor &size : m) {
        share = share + (size.sum(-1, true) + double(lam.shape()[2])) * (4.0 * n * kLeast);
    }

    // 3. the sum and its additions
    lost_ = lost_.defined() ? lost_ + share : share;
    count_ += 1.0 + double(m.size());

    // 4. the most terms of one of its entries: of the coefficients' product
    widest_ = std::max(widest_, double(lam.shape()[2]));

    // 5. and of the sums of the sizes
    for (const Tensor &size : m) {
        widest_ = std::max(widest_, double(size.shape()[1]));
    }
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
