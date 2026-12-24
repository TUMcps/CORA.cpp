// priv_crown_same_forms - the copies among the operands of a product layer, for CROWN's bounds
//
// A gather often writes the same number into several operands of a product. The copies have the
// same affine form of the earlier activations' outputs and of the input: CROWN bounds one of them
// (priv_zono_bounds.cpp), and the others take its bounds, wider by 8 ulps, cut with their own.
//
// Syntax:
//           std::vector<int64_t> same = priv_same_forms(net, k, x, max_bytes);
//           priv_copy_bounds(same, rec, l, u);
//
// Inputs:
//           net - the batched network
//           k - the product layer
//           x - the centers of the inputs (their dtype and device)
//           max_bytes - the most bytes the rows of the forms may hold
//           rec - the zonotope's record of the layer
//           l - the layer's lower bounds, those of the first copies done
//           u - its upper bounds, the same
//
// Outputs:
//           same - per neuron the first one of its form (empty: not looked for)
//
// See also: priv_zono_bounds.cpp, priv_zono_batch.h

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's verify takes the zonotope's own bounds
// CORA.cpp: coracpp/neuralNetwork/crown_same_forms

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The affine forms of layer k's input neurons in the earlier activations' outputs and the input:
/// a row per neuron, its constant last; undefined where the rows need more than max_bytes.
Tensor aux_form_rows(const ZonoNet &net, std::size_t k, const Tensor &x, int64_t max_bytes) {
    const int64_t n = net.widths[k];
    int64_t held = 8 * n * n; // the bytes of the rows so far
    if (held > max_bytes) {
        return {};
    }
    // the unit rows and their constants
    std::vector<Tensor> lams(k + 1), parts;
    Tensor constant = x.zeros_like({1, n});
    const Tensor eye = x.eye_like(n).expand_dims(0);
    constant = constant + eye.multiply(net.b[k]).sum(-1);
    net.linear_t(k, eye, lams);
    // back through the linear layers, stopped at each activation's output
    for (std::size_t j = k; j-- > 0;) {
        Tensor lam = std::move(lams[j + 1]);
        if (!lam.defined()) {
            continue;
        }
        held += 8 * n * lam.shape()[2];
        if (held > max_bytes) {
            return {};
        }
        if (net.activations[j] != Activation::identity) {
            parts.push_back(lam);
            continue;
        }
        constant = constant + lam.multiply(net.b[j]).sum(-1);
        net.linear_t(j, lam, lams);
    }
    if (lams[0].defined()) {
        parts.push_back(lams[0]);
    }
    parts.push_back(constant.expand_dims(-1));
    return Tensor::concat(parts, -1).squeeze(0);
}

/// Per row its weighted sum (xorshift weights): equal rows have equal sums.
std::vector<double> aux_row_sums(const Tensor &rows, const Tensor &x) {
    const int64_t m = rows.shape()[1];
    std::vector<double> weights(static_cast<std::size_t>(m));
    uint64_t state = 88172645463325252ULL;
    for (double &w : weights) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        w = double(state >> 11) / 9007199254740992.0 + 0.5;
    }
    return rows.matmul(Tensor::like(x, weights, {m, 1})).squeeze(-1).data();
}

/// Per row the first one equal to it: equal sums are compared row by row.
std::vector<int64_t> aux_first_equal(const Tensor &rows, const Tensor &x) {
    // per sum its first row
    const std::vector<double> sums = aux_row_sums(rows, x);
    std::map<double, int64_t> first;
    std::vector<int64_t> same(sums.size());
    for (std::size_t i = 0; i < same.size(); ++i) {
        same[i] = first.emplace(sums[i], int64_t(i)).first->second;
    }
    // a row that differs from its sum's first keeps itself
    const std::vector<double> equal = rows.take(same, 0).equal(rows).min(-1).data();
    for (std::size_t i = 0; i < same.size(); ++i) {
        if (equal[i] <= 0) {
            same[i] = int64_t(i);
        }
    }
    return same;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<int64_t> priv_same_forms(const ZonoNet &net, std::size_t k, const Tensor &x,
                                     int64_t max_bytes) {
    // 1. the forms, a row per neuron
    const Tensor rows = aux_form_rows(net, k, x, max_bytes);

    // 2. per neuron the first one of its form; not looked for beyond the memory
    return rows.defined() ? aux_first_equal(rows, x) : std::vector<int64_t>{};
}

void priv_copy_bounds(const std::vector<int64_t> &same, const ZonoLayerRecord &rec, Tensor &l,
                      Tensor &u) {
    // 1. the bounded copy's, 8 ulps wider (their size is not proven), cut with the record's
    const Tensor wide = (l.abs() + u.abs()).take(same, -1) * (8.0 * machine_eps(l.dtype()));
    l = (l.take(same, -1) - wide).maximum(rec.l);
    u = (u.take(same, -1) + wide).minimum(rec.u);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
