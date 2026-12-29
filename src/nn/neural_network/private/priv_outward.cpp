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

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/layer/private/priv_linear_plan.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kUnit = 0x1p-53;    ///< the relative error of an operation to nearest
constexpr double kLeast = 0x1p-1022; ///< the least normal number: what is lost by a flush to zero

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

} // namespace


// ===========================================  MAIN  =========================================== //

// The helper --------------------------------------------------------------------------------------

Tensor priv_rounding(double terms, double operations, const Tensor &M) {
    // 1. the relative error of the sums, without the factor 2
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
    // 1. the sizes through |W|, and the bias
    Tensor M = net.map_abs(k, sizes[0]) + net.b[k].abs();
    double terms = aux_terms(net.maps[k]) + 1.0;

    // 2. those of the residuals
    for (std::size_t i = 0; i < net.residuals[k].size(); ++i) {
        M = M + net.residual(k, i, sizes[i + 1], true, false);
        const auto &map = net.residuals[k][i].map;
        terms += map ? aux_terms(*map) : 1.0;
    }

    // 3. the center, each generator and the radius have so many terms each
    const auto r = double(rows);
    return priv_rounding(terms + r + 4.0, terms * (r + 2.0), M);
}

Tensor priv_interval_rounding(const Tensor &c, const Tensor &G, const Tensor &dr) {
    // 1. one sum over the generators, the center and the radius
    const double terms = double(G.shape()[1]) + 3.0;
    return priv_rounding(terms, terms, aux_size(c, G, dr, Tensor()));
}

PrivLine priv_rounded_relu_line(const PrivLine &line, const Tensor &l, const Tensor &u) {
    // 1. the ends of relu(z) - a z at l, 0 and u
    const Tensor size = (line.slope.abs() + 1.0).multiply(l.abs().maximum(u.abs()));
    const Tensor e = priv_rounding(8.0, 8.0, size);

    // 2. a stable neuron's slope is 0 or 1 and its line exact
    const Tensor cross = priv_crossing(l, u);
    return {line.slope, line.offset, line.radius + Tensor::where(cross, e, e.zeros_like())};
}

Tensor priv_activation_rounding(const PrivLine &line, const Tensor &c, const Tensor &G,
                                const Tensor &dr) {
    // 1. the sizes of the image, its offset and its error
    const Tensor M =
        line.slope.abs().multiply(priv_set_size(c, G, dr)) + line.offset.abs() + line.radius.abs();

    // 2. the center, each generator and the radius
    const auto r = double(G.shape()[1]);
    return priv_rounding(r + 6.0, 3.0 * r + 6.0, M);
}


// The rows ----------------------------------------------------------------------------------------

Tensor priv_output_rounding(const Tensor &c, const Tensor &G, const Tensor &dr,
                            const Tensor &abs_AT, const Tensor &b) {
    // 1. the sizes through |A|, and the offsets
    const Tensor M = priv_set_size(c, G, dr).matmul(abs_AT) + b.abs();

    // 2. the sums over the outputs and the generators
    const auto n = double(abs_AT.shape()[0]), r = double(G.shape()[1]);
    return priv_rounding(n + r + 4.0, n * (r + 2.0), M);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
