// composite - parallel paths whose outputs are added or concatenated, a layer of a neural network
//
//           y = P_1(x) + ... + P_m(x)  (add),  y = [P_1(x); ...; P_m(x)]  (concat)
//
// A layer of several steps of a network's list (layer.h): every path, a list of layers itself
// (activations, nested composites and the empty path, the identity, included), reads the same
// input, the output of the layer before; 'add' sums the paths' outputs, 'concat' joins them along a
// dimension of their output shapes (default: flat vectors). The network's layers form a graph (a
// layer reads one source and any residuals), so the composite expands into the pairs of the paths
// and one aggregation layer that reads the last layer of each path: for 'add' the identity of the
// first path plus the others as identity residuals, for 'concat' each path embedded at its place by
// a gather. Points, batches of zonotopes and verify take the graph. Raises
// Error::wrong_input_in_constructor if there is no path, the output shapes are not one per path,
// the paths of an add differ in their output size, or the shapes of a concat do not fit.
//
// Syntax:
//           L = Composite(paths, aggregation);
//           L = Composite(paths, aggregation, output_shapes);
//           L = Composite(paths, aggregation, output_shapes, concat_dim);
//
// Inputs:
//           paths - the paths, each a list of layers; an empty path is the identity
//           aggregation - how the outputs are joined: Aggregation::add or Aggregation::concat
//           output_shapes - the shape of each path's output; optional, default: its size
//           concat_dim - the dimension joined; optional, default: 0
//
// Outputs:
//           L - the layer, an entry of a network's list
//
// See also: layer.h, cora/nn/neural_network/neural_network.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       23-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/other/nnCompositeLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/layer.h"

#include <cstdint>
#include <vector>

namespace cora::nn {
/// How a composite layer joins the outputs of its paths.
enum class Aggregation {
    /// The outputs of the paths are added.
    add,
    /// The outputs of the paths are concatenated.
    concat,
};

/// Parallel paths on the same input whose outputs are added or concatenated (a residual block is
/// a path and the empty path): a layer of several steps.
struct Composite : AnyLayer {
    /// The paths, each a list of layers (empty: the identity), joined by the aggregation; the
    /// output shapes (default: flat vectors) are joined along concat_dim.
    Composite(const std::vector<std::vector<AnyLayer>> &paths, Aggregation aggregation,
              const std::vector<std::vector<int64_t>> &output_shapes = {}, int64_t concat_dim = 0);
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
