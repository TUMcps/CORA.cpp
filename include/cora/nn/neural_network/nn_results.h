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
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: the result structs of single operations, moved out of the network's header (#484)

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <array>
#include <cstdint>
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

/// The choices of the heuristics in one run of verify's bounding "conzonotope", which the oracle
/// takes from here (lean::verify_zonotack): per batch and open set a list of choices.
struct NnVerifyChoices {
    /// The splits of each open set: input factors {g}, neurons {l, i} (neuron i before ReLU l).
    std::vector<std::vector<std::vector<std::vector<int64_t>>>> splits;
    /// The neurons {l, i} with ReLU rows.
    std::vector<std::vector<std::vector<std::vector<int64_t>>>> relu_neurons;
};

/// One search of relu-bab on a frozen zonotope, which the oracle bounds again
/// (lean::verify_relu_bab): the order of the splits, the chords' slopes and each node's
/// multipliers.
struct NnReluBabGuide {
    /// A bounded node: a side per split (true: at least zero), per row of the polytope its
    /// multipliers (three per neuron of the node, neuron by neuron) and the best row's bound.
    struct Node {
        /// The side of each split on the way to the node (true: at least zero).
        std::vector<bool> path;
        /// The multipliers of each row of the polytope.
        std::vector<std::vector<double>> rows;
        /// The bound of the best row.
        double bound = 0;
    };
    /// The case of the searched interval and the searched polytope.
    int64_t box_case = 0, polytope = 0;
    /// The crossing neurons {l, i} in the order of the splits.
    std::vector<std::array<int64_t, 2>> order;
    /// The slope of each one's chord.
    std::vector<double> slopes;
    /// The bounded nodes.
    std::vector<Node> nodes;
};

/// The numbers at which the steps in the search dtype of crown-bab or affine-bab ended, one search
/// each; the oracle bounds the nodes at them (lean::verify_crown_bab).
struct NnVerifyGuide {
    /// The case of the searched interval.
    int64_t box_case = 0;
    /// The searched polytope (-1: the roots of all open rows).
    int64_t polytope = -1;
    /// Whether the search is the one on the affine forms.
    bool affine = false;
    /// crown-bab: per node, row and ReLU layer the lower slopes (empty: no crossing neuron).
    std::vector<std::vector<std::vector<std::vector<double>>>> alpha;
    /// crown-bab: the multipliers of the splits, as alpha.
    std::vector<std::vector<std::vector<std::vector<double>>>> beta;
    /// affine-bab: per node whether its bound is evaluated in float64.
    std::vector<bool> evaluated;
    /// affine-bab: per node the multipliers of one side of the splits.
    std::vector<std::vector<double>> p;
    /// affine-bab: per node the multipliers of the other side.
    std::vector<std::vector<double>> q;
    /// The lower bound of each row at the root of the search.
    std::vector<double> root;
    /// The polytopes whose rows root holds, polytope by polytope (polytope -1 only).
    std::vector<int64_t> polytopes;
    /// Per node the lower bound of each row (affine-bab: +inf an empty node, -inf not evaluated).
    std::vector<std::vector<double>> bounds;
};

/// The bounds of the inputs of the ReLU layers that a search over ReLU splits starts from.
struct NnLayerBounds {
    /// The case of the searched interval.
    int64_t box_case = 0;
    /// Per ReLU layer the bounds of the zonotope, before the rounds of CROWN's bounds.
    std::vector<Tensor> zonotope_l, zonotope_u;
    /// Per ReLU layer the bounds after the rounds.
    std::vector<Tensor> l, u;
    /// Per ReLU layer the bounds of the zonotope propagated at those, at which it takes its lines.
    std::vector<Tensor> enclosed_l, enclosed_u;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
