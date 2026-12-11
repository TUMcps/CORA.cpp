// reduce_options - the options of the reduction of a network
//
// The options of compute_reduced_network, which merges neurons of a network into buckets: the
// buckets are dynamic (the shuffled centers) or static, with a tolerance, input compression and the
// target rate of the reduction. Choose dynamic buckets for a network whose neurons are similar.
//
// Syntax:
//           ReducedNetwork r = nn.compute_reduced_network(X, ReduceOptions{.min_searches = 20});
//
// Options:
//           dynamic_buckets - the buckets are chosen dynamically; default: false
//           bucket_tol - the tolerance of the buckets (none: 0.01; one, or per layer); default:
//             empty
//           input_compression - the input is compressed; default: false
//           reduction_rate - the target rate (none, one, or per layer); default: empty
//           min_searches - the smallest number of searches; >= 0; default: 10
//           seed - the seed of the shuffle; default: 1
//
// See also: neural_network.h, explain_options.h
//
// References: none (the options of a call, not a method)

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA reads these from a struct of name-value pairs

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>
#include <vector>

namespace cora::nn {
/// The options of compute_reduced_network: dynamic buckets (the shuffled centers) or the
/// static ones, the tolerance (none: 0.01; one, or per layer), input compression, the target rate
/// (none, one, or per layer), the least searches, the seed of the shuffle.
struct ReduceOptions {
    /// Whether the buckets of the neurons are chosen dynamically.
    bool dynamic_buckets = false;

    /// The tolerances of the buckets.
    std::vector<double> bucket_tol = {};
    /// Whether the input is compressed.
    bool input_compression = false;

    /// The rate of the reduction of the generators.
    std::vector<double> reduction_rate = {};
    /// The smallest number of searches.
    int min_searches = 10;
    /// The seed of the random choices.
    uint64_t seed = 1;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
