// priv_crown_same_forms - the copies among the operands of a product layer, for CROWN's bounds
//
// A gather often writes the same number into several operands of a product. Two neurons are copies
// where the linear layers above only pick entries (rows with the single entry 1 and no bias) of a
// layer that stores the same row and bias for both (CORALean: CrownNet.sameForm): their values are
// the same for every input. CROWN bounds one of them (priv_zono_bounds.cpp), and the others take
// its bounds as they are, cut with their own. No sum is compared, whose rounding could agree.
//
// Syntax:
//           std::vector<int64_t> same = priv_same_forms(net, k, x, max_bytes);
//           priv_copy_bounds(same, rec, l, u);
//
// Inputs:
//           net - the batched network
//           k - the product layer
//           x - the centers of the inputs (their dtype and device)
//           max_bytes - the most bytes the rows of a layer may hold
//           rec - the zonotope's record of the layer
//           l - the layer's lower bounds, those of the first copies done
//           u - its upper bounds, the same
//
// Outputs:
//           same - per neuron the first one that is the same, itself without one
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
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Neurons of layer k in their order, each with the neuron of an earlier layer that it picks.
using Picks = std::map<int64_t, int64_t>;

/// Per row the input that it picks: its only entry is a one and its bias zero; else -1.
std::vector<int64_t> aux_picks(const Tensor &rows, const Tensor &bias) {
    const Tensor zero = rows.zeros_like({1}), one = zero + 1.0;
    // a single entry, which is a one, and no bias
    const Tensor single = rows.not_equal(zero).sum(-1).equal(one);
    const std::vector<double> pick =
        single.multiply(rows.max(-1).equal(one)).multiply(bias.equal(zero)).data();
    const std::vector<double> at = rows.argmax(-1).data();
    std::vector<int64_t> input(pick.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = pick[i] > 0 ? int64_t(at[i]) : -1;
    }
    return input;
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

/// Per row the first one equal to it: the sums only preselect, the numbers themselves decide. A
/// row whose sum is not finite keeps itself.
std::vector<int64_t> aux_first_equal(const Tensor &rows, const Tensor &x) {
    // per sum its first row
    const std::vector<double> sums = aux_row_sums(rows, x);
    std::map<double, int64_t> first;
    std::vector<int64_t> same(sums.size());
    for (std::size_t i = 0; i < same.size(); ++i) {
        same[i] =
            std::isfinite(sums[i]) ? first.emplace(sums[i], int64_t(i)).first->second : int64_t(i);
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
    // 1. every neuron is the same as itself, and picks itself at layer k
    std::vector<int64_t> same(static_cast<std::size_t>(net.widths[k]));
    std::map<int64_t, Picks, std::greater<>> todo;
    for (std::size_t i = 0; i < same.size(); ++i) {
        same[i] = int64_t(i);
        todo[int64_t(k)][int64_t(i)] = int64_t(i);
    }

    // 2. down through the linear layers, the last one first
    while (!todo.empty()) {
        const std::size_t j = std::size_t(todo.begin()->first);
        std::vector<int64_t> neurons, picks;
        for (const auto &[neuron, pick] : todo.begin()->second) {
            neurons.push_back(neuron);
            picks.push_back(pick);
        }
        todo.erase(todo.begin());

        // 3. the outputs that the layer reads; not looked for beyond the memory
        const int64_t width = net.widths[j];
        std::vector<int64_t> sources{net.sources[j]};
        for (const Residual &r : net.residuals[j]) {
            sources.push_back(r.source);
        }
        int64_t entries = width;
        for (const int64_t s : sources) {
            entries += s < 0 ? net.n0 : net.widths[std::size_t(s)];
        }
        if (8 * int64_t(neurons.size()) * entries > max_bytes) {
            continue;
        }

        // 4. the stored rows of the picked neurons, a part per output
        const Tensor hot = x.eye_like(width).take(picks, 0);
        std::vector<Tensor> parts{net.map_t(j, hot)};
        for (std::size_t i = 0; i < net.residuals[j].size(); ++i) {
            parts.push_back(net.residual(j, i, hot, false, true));
        }

        // 5. the first neuron of the same rows and bias
        const Tensor bias = net.b[j].reshape({width}).take(picks, 0);
        const Tensor rows = Tensor::concat(parts, -1);
        const std::vector<int64_t> first =
            aux_first_equal(Tensor::concat({rows, bias.expand_dims(-1)}, -1), x);
        for (std::size_t i = 0; i < first.size(); ++i) {
            same[std::size_t(neurons[i])] = neurons[std::size_t(first[i])];
        }

        // 6. on with those that pick an entry of a linear layer's output
        const std::vector<int64_t> input = aux_picks(rows, bias);
        for (std::size_t i = 0; i < input.size(); ++i) {
            int64_t entry = input[i];
            for (std::size_t s = 0; s < parts.size() && entry >= 0; ++s) {
                const int64_t size = parts[s].shape()[1], from = sources[s];
                if (entry < size && from >= 0 &&
                    net.activations[std::size_t(from)] == Activation::identity) {
                    todo[from][neurons[i]] = entry;
                }
                entry -= size;
            }
        }
    }

    // 7. per neuron the first one
    return same;
}

void priv_copy_bounds(const std::vector<int64_t> &same, const ZonoLayerRecord &rec, Tensor &l,
                      Tensor &u) {
    // 1. the bounded copy's, cut with the record's
    l = l.take(same, -1).maximum(rec.l);
    u = u.take(same, -1).minimum(rec.u);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
