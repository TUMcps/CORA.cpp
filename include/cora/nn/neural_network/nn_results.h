// nn_results - the results of single operations of a NeuralNetwork: bounds, regions, gradients
//
// The input intervals of an activation's neurons (NnBounds, of propagate_bounds), the polynomial of
// an activation over one region of its inputs with its error (RegionPoly, of find_region_polys),
// and the gradients of a loss in the weights of a dense network (WeightGradients, of the
// backpropagations). ReducedNetwork, the result of compute_reduced_network, holds a network and
// stands in reduced_network.h.
//
// Syntax:
//           std::vector<NnBounds> bounds = nn.propagate_bounds(bounds, i);
//           WeightGradients weights;
//
// Outputs:
//           bounds - the input interval of every activation layer
//           weights - the gradients in W and b, one entry per layer
//
// See also: neural_network.h, reduced_network.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the result structs of single operations, moved out of the network's header (#484)

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <vector>

namespace cora::nn {
/// The input intervals of an activation layer's neurons: undefined, or with a NaN, for none.
struct NnBounds {
    /// The lower bounds of the interval.
    Tensor l;
    /// The upper bounds of the interval.
    Tensor u;
};

/// A polynomial p (highest power first) with |a(x) - p(x)| <= d on [l, u].
struct RegionPoly {
    /// The lower end of the interval of the approximation.
    double l;
    /// The upper end of the interval of the approximation.
    double u;
    /// The coefficients of the approximating polynomial.
    std::vector<double> p;
    /// The error of the approximation.
    double d;
};

/// The gradients of a loss in the weights of a dense network, one per layer: W (out, in) and b
/// (out) (what the layers accumulate while the gradient goes back).
struct WeightGradients {
    /// The weight matrices.
    std::vector<Tensor> W;
    /// The bias vectors.
    std::vector<Tensor> b;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
