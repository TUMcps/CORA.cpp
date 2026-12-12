// explain_options - the options of explain
//
// The options of NeuralNetwork::explain: which features of an input can be freed (set to their
// interval) while the network keeps its class. The features are tried in an order (sensitivity,
// in-order or snake) on the network itself or on reduced ones, refined on failure; the result, an
// Explanation, lists the freed features, the order and the seconds per feature. A regression
// network is verified when the radius of its output is at most output_threshold.
//
// Syntax:
//           ExplainOptions options{.method = "abstract+refine"};
//           Explanation e = nn.explain(x, label, epsilon, options);
//
// Options:
//           method - "standard" or "abstract+refine"; default: "standard"
//           feat_order_method - "sensitivity", "in-order" or "snake"; default: "sensitivity"
//           feat_order - the order of the features, used if set; default: empty
//           refine_method - "all" or "rand"; default: "all"
//           input_size - the input (C, H, W): a feature is a pixel; empty: a value; default: empty
//           refine_steps - the reduction rates, ascending; empty: 0.1, ..., 1; default: empty
//           bucket_type - "static" or "dynamic"; default: "static"
//           output_threshold - the radius of a regression network's output at most; default: 0
//           timeout - the seconds after which no further feature is tried; default: inf
//           seed - the seed of the random rate and the reduction; default: 1
//
// See also: neural_network.h, reduce_options.h
//
// References: none (the options of a call, not a method)

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/explain.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cora::nn {
/// explain's options (no verbose output, no plots). Freed features keep the class if the network
/// on the input's interval with them moved, as a zonotope (poly_method regression by default), has
/// every logit difference <= 0; a regression network: output radius <= output_threshold.
struct ExplainOptions {
    /// "standard" (the network itself) or "abstract+refine" (reduced networks, refined on failure).
    std::string method = "standard";
    /// "sensitivity", "in-order" or "snake" (input_neuron_order); feat_order, if set, is used.
    std::string feat_order_method = "sensitivity";

    /// The order of the features.
    std::vector<int64_t> feat_order = {};
    /// "all" (the next reduction rate of refine_steps) or "rand" (a random rate); "sensitivity"
    /// is not supported.
    std::string refine_method = "all";
    /// The input (C, H, W): a feature is a pixel, freed in all channels at once; empty: a value.
    std::vector<int64_t> input_size = {};
    /// The reduction rates of abstract+refine, ascending (1: the original network); empty:
    /// 0.1, 0.2, ..., 1.
    std::vector<double> refine_steps = {};
    /// "static" or "dynamic" buckets of the reduction.
    std::string bucket_type = "static";
    /// A regression network is verified if the radius of its output interval is at most this.
    double output_threshold = 0.0;
    /// Seconds: stop when freeing the next feature would take longer in total (the rule of the
    /// search).
    double timeout = std::numeric_limits<double>::infinity();
    /// The seed of the random rate and of the reduction.
    uint64_t seed = 1;
};

/// The features that can be freed (in the order they were tried), the order itself, and the seconds
/// to try each feature (NaN for those not reached).
struct Explanation {
    /// The indices of the freed neurons.
    std::vector<int64_t> freed;
    /// The order of the features.
    std::vector<int64_t> feat_order;
    /// The times of the steps.
    std::vector<double> times;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
