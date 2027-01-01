// refine - raises the orders of the polynomials of the activations where the heuristic is large
//
// After an evaluation each neuron has a heuristic, by default the radius of its approximation
// error. The type "all" raises every refinable neuron by one (to at most max_order); "layer" raises
// the layer whose heuristic has the largest 2-norm, among the layers below max_order; "neuron"
// raises the neurons whose heuristic exceeds gamma times the largest one, in the layer of that
// neuron. The heuristic "sensitivity" is the 2-norm per neuron of the derivative of the outputs
// with respect to the neuron's input at x, "both" multiplies it with the errors, "random" draws
// from the seed. order_pattern gives the orders of the refinable layers' neurons, and without
// orders all 1; the orders are an argument, not a layer's state. Raises Error::wrong_value if
// max_order is below 1.
//
// Syntax:
//           pattern = nn.order_pattern(orders);
//           orders = nn.refine(orders, nn.approx_errors(X));
//           orders = nn.refine(orders, errors);
//           orders = nn.refine(orders, errors, {.max_order = 4, .type = RefineType::neuron});
//
// Inputs:
//           nn - the network
//           orders - the orders per layer: none (order 1), one value, or one per neuron
//           errors - the approximation errors per layer, one value per neuron (approx_errors)
//           X - the input set, a polynomial zonotope
//           options - the RefineOptions: the maximal order max_order, what is refined (type), the
//             heuristic and the factor gamma of the neuron type; optional
//
// Outputs:
//           pattern - the orders of the neurons of every refinable layer
//           orders - the orders after the step, one entry per neuron of every layer
//
// See also: cora/nn/neural_network/neural_network.h, evaluate.cpp
//
// References:
//    [1] T. Ladner, M. Althoff. "Automatic abstraction refinement in neural network verification
//        using sensitivity analysis", HSCC 2023.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       13-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: nn/@neuralNetwork/refine.m
// CORA: nn/@neuralNetwork/getRefinableLayers.m
// CORA: nn/@neuralNetwork/getOrderPattern.m
// CORA: nn/@neuralNetwork/resetApproxOrder.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/refine_options.h"
#include "nn/neural_network/private/priv_layers.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The orders of a layer of n neurons: none is 1, one value is every neuron's, n values as they
/// are, any other count takes the largest.
std::vector<int> aux_expand(const std::vector<int> &given, int64_t n) {
    if (given.empty()) {
        return std::vector<int>(std::size_t(n), 1);
    }
    if (int64_t(given.size()) == n) {
        return given;
    }
    return std::vector<int>(std::size_t(n), *std::max_element(given.begin(), given.end()));
}


// The candidates ----------------------------------------------------------------------------------

/// One candidate of the neuron-wise refinement: the heuristic, the layer, the neuron.
struct Candidate {
    double heuristic;
    std::size_t layer, neuron;
};


// The steps ---------------------------------------------------------------------------------------

/// The orders of every neuron of the layers, the given ones completed.
std::vector<std::vector<int>> aux_neuron_orders(const std::vector<Layer> &layers,
                                                const std::vector<std::vector<int>> &orders) {
    std::vector<std::vector<int>> out;
    out.reserve(layers.size());
    for (std::size_t k = 0; k < layers.size(); ++k) {
        out.push_back(
            aux_expand(k < orders.size() ? orders[k] : std::vector<int>{}, layers[k].outputs()));
    }
    return out;
}

/// The heuristic of every layer by the chosen source: the errors as given, the norms of the
/// sensitivities at x, their product, or uniform draws.
std::vector<std::vector<double>> aux_source(const std::vector<std::vector<double>> &errors,
                                            const std::vector<std::vector<double>> &norms,
                                            const std::vector<std::vector<int>> &out,
                                            const RefineOptions &options) {
    std::vector<std::vector<double>> heu(out.size());
    Rng rng(options.seed);
    for (std::size_t k = 0; k < out.size(); ++k) {
        heu[k] = k < errors.size() ? errors[k] : std::vector<double>{};
        heu[k].resize(out[k].size(), 0.0);
        if (options.heuristic == RefineHeuristic::sensitivity) {
            heu[k] = norms[k];
        } else if (options.heuristic == RefineHeuristic::both) {
            for (std::size_t j = 0; j < heu[k].size(); ++j) {
                heu[k][j] *= norms[k][j];
            }
        } else if (options.heuristic == RefineHeuristic::random) {
            heu[k] = rng.uniform(heu[k].size(), 0.0, 1.0);
        }
    }
    return heu;
}

/// Whether the heuristic reads the sensitivities.
bool aux_needs_point(const RefineOptions &options) {
    return options.heuristic == RefineHeuristic::sensitivity ||
           options.heuristic == RefineHeuristic::both;
}

/// The heuristic of the neurons of the refinable layers; layer_bias counts earlier layers more.
std::vector<std::vector<double>>
aux_neuron_heuristic(std::size_t num_layers, const std::vector<int64_t> &refinable,
                     const std::vector<std::vector<double>> &heuristic,
                     const std::vector<std::vector<int>> &out, const RefineOptions &options) {
    std::vector<std::vector<double>> heu(num_layers);
    for (std::size_t i = 0; i < refinable.size(); ++i) {
        const std::size_t k = std::size_t(refinable[i]);
        heu[k] = k < heuristic.size() ? heuristic[k] : std::vector<double>{};
        heu[k].resize(out[k].size(), 0.0);
        // layer_bias: earlier layers count more
        if (options.heuristic == RefineHeuristic::layer_bias) {
            for (double &v : heu[k]) {
                v /= double(i + 1);
            }
        }
    }
    return heu;
}

/// Every refinable neuron by one, up to max_order.
std::vector<std::vector<int>> aux_refine_all(std::vector<std::vector<int>> out,
                                             const std::vector<int64_t> &refinable, int max_order) {
    for (const int64_t k : refinable) {
        for (int &order : out[std::size_t(k)]) {
            order = std::min(order + 1, max_order);
        }
    }
    return out;
}

/// The layer of the largest norm among those below max_order: all its neurons by one.
std::vector<std::vector<int>> aux_refine_layer(std::vector<std::vector<int>> out,
                                               const std::vector<std::vector<double>> &heu,
                                               const std::vector<int64_t> &refinable,
                                               int max_order) {
    std::vector<std::pair<double, std::size_t>> rows;
    for (const int64_t k : refinable) {
        const std::vector<int> &o = out[std::size_t(k)];
        double norm = 0;
        for (const double v : heu[std::size_t(k)]) {
            norm += v * v;
        }
        norm = std::sqrt(norm);
        if (*std::max_element(o.begin(), o.end()) < max_order && norm > 0) {
            rows.emplace_back(norm, std::size_t(k));
        }
    }
    // largest norm first, the earlier layer on ties
    std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    if (!rows.empty()) {
        for (int &order : out[rows.front().second]) {
            ++order;
        }
    }
    return out;
}

/// The neurons above gamma times the largest heuristic, in the layer of the largest, by one.
std::vector<std::vector<int>> aux_refine_neurons(std::vector<std::vector<int>> out,
                                                 const std::vector<std::vector<double>> &heu,
                                                 const std::vector<int64_t> &refinable,
                                                 const RefineOptions &options) {
    std::vector<Candidate> rows;
    for (const int64_t k : refinable) {
        for (std::size_t j = 0; j < out[std::size_t(k)].size(); ++j) {
            if (out[std::size_t(k)][j] < options.max_order && heu[std::size_t(k)][j] > 0) {
                rows.push_back({heu[std::size_t(k)][j], std::size_t(k), j});
            }
        }
    }
    std::sort(rows.begin(), rows.end(), [](const Candidate &a, const Candidate &b) {
        if (a.heuristic != b.heuristic) {
            return a.heuristic > b.heuristic;
        }
        return a.layer != b.layer ? a.layer < b.layer : a.neuron < b.neuron;
    });
    if (rows.empty()) {
        return out;
    }
    // the layer of the largest heuristic, with the neurons above gamma times it
    const double largest = rows.front().heuristic;
    const std::size_t layer = rows.front().layer;
    for (const Candidate &c : rows) {
        if (c.heuristic > options.gamma * largest && c.layer == layer) {
            ++out[c.layer][c.neuron];
        }
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeuralNetwork::refine are wrong.
void aux_check_inputs(const NeuralNetwork &nn, const RefineOptions &options) {
    if (aux_needs_point(options)) {
        if (!options.x.defined() || !(options.x.shape() == Shape{nn.input_dim()})) {
            CORA_FAIL(Error::wrong_value, "'sensitivity' and 'both' need the point x (" +
                                              std::to_string(nn.input_dim()) + ") in the options");
        }
        if (!(nn.is_dense() && nn.is_chain())) {
            CORA_FAIL(Error::not_supported, "the sensitivity needs a chain of matrices");
        }
    }
    if (!(options.max_order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "max_order must be at least 1, got " + std::to_string(options.max_order));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// RefinableLayers ---------------------------------------------------------------------------------

std::vector<int64_t> NeuralNetwork::refinable_layers() const {
    // check inputs
    InputChecks checks;

    // 1. the layers with a nonlinear activation
    std::vector<int64_t> out;
    // 2. the nonlinear layers
    for (std::size_t k = 0; k < pairs_.activations.size(); ++k) {
        if (pairs_.activations[k] != Activation::identity) {
            out.push_back(int64_t(k));
        }
    }
    // 3. the layers
    return out;
}


// OrderPattern ------------------------------------------------------------------------------------

std::vector<std::vector<int>>
NeuralNetwork::order_pattern(const std::vector<std::vector<int>> &orders) const {
    // check inputs
    InputChecks checks;

    // 1. the orders of each refinable layer's neurons
    std::vector<std::vector<int>> out;
    // 2. the orders of the refinable layers
    for (const int64_t k : refinable_layers()) {
        out.push_back(
            aux_expand(std::size_t(k) < orders.size() ? orders[std::size_t(k)] : std::vector<int>{},
                       pairs_.layers[std::size_t(k)].outputs()));
    }
    // 3. the orders
    return out;
}


// Refine ------------------------------------------------------------------------------------------

std::vector<std::vector<int>>
NeuralNetwork::refine(const std::vector<std::vector<int>> &orders,
                      const std::vector<std::vector<double>> &heuristic,
                      const RefineOptions &options) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, options);
    }

    // 1. the orders of every neuron
    const std::vector<std::vector<int>> out = aux_neuron_orders(pairs_.layers, orders);
    // 2. the layers that can be refined
    const std::vector<int64_t> refinable = refinable_layers();
    // 3. the heuristic of their neurons, from its source
    const std::vector<std::vector<double>> norms =
        aux_needs_point(options)
            ? priv_neuron_sensitivity(pairs_.layers, pairs_.activations, options.x)
            : std::vector<std::vector<double>>{};
    const std::vector<std::vector<double>> heu = aux_neuron_heuristic(
        pairs_.layers.size(), refinable, aux_source(heuristic, norms, out, options), out, options);
    // 4. the type of refinement: all neurons if the heuristic asks for it
    const RefineType type =
        options.heuristic == RefineHeuristic::all ? RefineType::all : options.type;
    // 5. refine every neuron, the neurons of the largest layer, or the largest neurons
    return type == RefineType::all     ? aux_refine_all(out, refinable, options.max_order)
           : type == RefineType::layer ? aux_refine_layer(out, heu, refinable, options.max_order)
                                       : aux_refine_neurons(out, heu, refinable, options);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
