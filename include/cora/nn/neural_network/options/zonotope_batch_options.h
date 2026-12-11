// zonotope_batch_options - the options of the batched zonotope propagation
//
// The options of evaluate_zonotope_batch, the propagation of a batch of zonotopes in rows that
// training uses: how many approximation errors get a generator, the line of an activation, the
// order of the errors, and whether the lines are held for autograd. The result, a ZonotopeBatch,
// holds the centers, the generators and the radius of the interval center. Choose "bounds" for
// speed and "singh" for tighter lines.
//
// Syntax:
//           ZonotopeBatchOptions options{.num_approx_err = 100};
//           ZonotopeBatch Y = nn.evaluate_zonotope_batch(c, G, options);
//
// Options:
//           num_approx_err - the most errors per activation layer that get a generator; default:
//             inf (all)
//           poly_method - the line of an activation, "bounds" or "singh"; default: "bounds"
//           approx_error_order - which errors get a generator: "sequential", "length" or
//             "sensitivity*length"; default: "sequential"
//           hold_lines - the lines are detached for autograd; default: false
//
// See also: neural_network.h, nn_options.h
//
// References: none (the options of a call, not a method)

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/evaluateZonotopeBatch.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <limits>
#include <string>

namespace cora::nn {
/// The options of evaluate_zonotope_batch.
struct ZonotopeBatchOptions {
    /// The most approximation errors per activation layer that get a generator; the rest go to
    /// the radius dr of the interval center (inf: all).
    double num_approx_err = std::numeric_limits<double>::infinity();
    /// The line of an activation: "bounds" (the default) or "singh".
    std::string poly_method = "bounds";
    /// Which errors get a generator: "sequential", "length" or "sensitivity*length".
    std::string approx_error_order = "sequential";
    /// Whether the lines (slope, offset and error of every activation, functions of the neurons'
    /// bounds) are held for autograd: detached, so the gradient is that of the held lines, not the
    /// exact one; the values are the same. False: autograd differentiates through them.
    bool hold_lines = false;
};

/// A batch of B zonotopes in rows: the centers c (B, n), the generators G (B, q, n), and the
/// radius dr (B, n) of the interval center (undefined when every error has a generator).
struct ZonotopeBatch {
    /// The center of the zonotope.
    Tensor c;
    /// The generators of the zonotope.
    Tensor G;
    /// The radii of the remaining generators.
    Tensor dr;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
