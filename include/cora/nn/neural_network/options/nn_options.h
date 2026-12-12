// nn_options - how a set goes through the activations of a network
//
// The options of NeuralNetwork::evaluate on sets and of evaluate_with_input: how the error of the
// approximation of an activation enters the set (independent generators, or new factors), the
// polynomial that approximates it (PolyMethod), the order of every neuron, and the limits on the
// number of generators. PolyMethod singh is the tightest parallelogram of a ReLU [1]; regression
// approximates sigmoid and tanh by a least-squares line, bounds is the cheapest. Choose a higher
// order and generator limit only for polynomial zonotopes.
//
// Syntax:
//           NnOptions options;
//           options.poly_method = PolyMethod::regression;
//           Zonotope Y = nn.evaluate(X, options);
//
// Options:
//           add_approx_error_to_gi - the errors are independent generators (true) or new factors;
//             default: true
//           poly_method - the polynomial of an activation; default: singh
//           regression_error - the error of poly_method regression, extremum or bracket; default:
//             extremum
//           orders - the order per layer and neuron; empty: 1; default: empty
//           num_generators - the most generators of a set; >= 0, 0: no limit; default: 0
//           max_gens_post - the most generators after the powers; -1: 100 * num_generators;
//             default: -1
//           do_pre_order_reduction - reduce the generators before the powers; default: true
//           remove_gi - the independent generators become dependent; default: not
//             add_approx_error_to_gi
//           use_approx_error - add the errors of the activations to the set; default: true
//           bound_approx - the bounds of a constrained zonotope from the box of its factors;
//             default: true
//
// See also: neural_network.h, refine_options.h
//
// References:
//    [1] G. Singh et al. "Fast and effective robustness certification", NeurIPS 2018.

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA keeps these options in a struct of name-value pairs without checks

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::nn {
/// The polynomial over a neuron's range (the poly_method): at order 1 singh or regression; of
/// higher order (polynomial zonotopes only) any, singh only for a ReLU of order 2.
enum class PolyMethod {
    /// The polynomial approximation of Singh et al.
    singh,
    /// The polynomial approximation by regression.
    regression,
    /// The polynomial approximation by ridge regression.
    ridge_regression,
    /// The polynomial approximation by a Bernstein polynomial.
    bernstein,
    /// The polynomial approximation by a Taylor polynomial.
    taylor,
    /// The polynomial approximation by the bounds of the activation.
    bounds,
    /// The approximation by throw and catch.
    throw_catch
};

/// The error of the regression line: extremum (the default), that of the ends and the stationary
/// points; bracket, the looser one of the derivative bracket.
enum class RegressionError {
    /// The extremum of the approximation.
    extremum,
    /// The bracket of the approximation.
    bracket,
};

/// What evaluate_with_input does with the error of the activations.
struct NnOptions {
    /// true: the errors are independent generators (add_approx_error_to_GI); false: new factors
    /// with their own identifiers, dependent generators.
    bool add_approx_error_to_gi = true;
    /// The polynomial method that approximates the activations.
    PolyMethod poly_method = PolyMethod::singh;
    /// the error of poly_method regression (sigmoid and tanh)
    RegressionError regression_error = RegressionError::extremum;
    /// The order per layer and neuron: none is 1, one value is every
    /// neuron's, a list of the size of the layer is one per neuron.
    std::vector<std::vector<int>> orders = {};
    /// The most generators the sets in the network may have; 0: no limit.
    /// The longest stay, the others become a box added as the error.
    int64_t num_generators = 0;
    /// The most generators after the powers; -1: 100 * num_generators.
    int64_t max_gens_post = -1;
    /// Whether the generators are reduced before the powers so that their number stays in reach
    /// of max_gens_post.
    bool do_pre_order_reduction = true;
    /// Whether the independent generators become dependent ones with factors of their own
    /// (remove_gi); unset: not add_approx_error_to_gi.
    std::optional<bool> remove_gi = std::nullopt;
    /// Whether the errors of the activations are added to the set.
    bool use_approx_error = true;
    /// Whether a constrained zonotope's neuron bounds come from the box of its factors instead
    /// of two linear programs.
    bool bound_approx = true;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
