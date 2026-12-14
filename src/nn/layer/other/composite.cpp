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

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/other/composite.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/gather.h"
#include "cora/nn/layer/linear/identity.h"
#include "global/format.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The shapes --------------------------------------------------------------------------------------

/// The product of the shape's entries.
int64_t aux_count(const std::vector<int64_t> &shape) {
    return std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<int64_t>());
}

/// The joined shape of the branches' shapes along dim (the ranks and the other dimensions match).
std::vector<int64_t> aux_joined(const std::vector<std::vector<int64_t>> &shapes, int64_t dim) {
    std::vector<int64_t> joined = shapes[0];
    for (std::size_t i = 1; i < shapes.size(); ++i) {
        joined[std::size_t(dim)] += shapes[i][std::size_t(dim)];
    }
    return joined;
}

/// The gather index of branch i: output position of each element of the branch's output (C
/// order) in the joined shape, -1 elsewhere.
std::vector<int64_t> aux_embedding(const std::vector<int64_t> &shape,
                                   const std::vector<int64_t> &joined, int64_t dim, int64_t shift) {
    std::vector<int64_t> index(std::size_t(aux_count(joined)), -1);
    const std::size_t rank = shape.size();
    for (int64_t j = 0; j < aux_count(shape); ++j) {
        // the multi-index of element j, then its place in the joined shape
        int64_t rest = j, out = 0, stride = 1;
        for (std::size_t d = rank; d-- > 0;) {
            const int64_t a = rest % shape[d];
            rest /= shape[d];
            out += (a + (int64_t(d) == dim ? shift : 0)) * stride;
            stride *= joined[d];
        }
        index[std::size_t(out)] = j;
    }
    return index;
}


// The steps ---------------------------------------------------------------------------------------

/// The output size of each branch: that of its last layer, the input size for an empty branch.
std::vector<int64_t> aux_branch_sizes(const std::vector<Block> &branches, int64_t input_size) {
    std::vector<int64_t> sizes;
    sizes.reserve(branches.size());
    for (const Block &branch : branches) {
        sizes.push_back(branch.layers.empty() ? input_size : branch.layers.back().outputs());
    }
    return sizes;
}

/// The output shapes of the branches: flat vectors if none are given.
std::vector<std::vector<int64_t>> aux_output_shapes(const std::vector<std::vector<int64_t>> &given,
                                                    const std::vector<int64_t> &sizes) {
    std::vector<std::vector<int64_t>> shapes = given;
    if (shapes.empty()) {
        for (const int64_t size : sizes) {
            shapes.push_back({size});
        }
    }
    return shapes;
}

/// Appends the layers of the branch to the block, from their local sources (-1: the input) to
/// absolute ones; returns the branch's last layer (the input for an empty branch).
int64_t aux_append_branch(Block &block, const Block &branch, int64_t previous) {
    const int64_t offset = previous + 1 + int64_t(block.layers.size());
    const auto absolute = [&](int64_t source) { return source < 0 ? previous : offset + source; };
    for (std::size_t j = 0; j < branch.layers.size(); ++j) {
        Layer layer = branch.layers[j];
        layer.source = layer.source == kPrevious ? (j == 0 ? previous : offset + int64_t(j) - 1)
                                                 : absolute(layer.source);
        for (Residual &r : layer.residuals) {
            r.source = absolute(r.source);
        }
        block.layers.push_back(layer);
        block.activations.push_back(branch.activations[j]);
    }
    // an empty branch is the input itself
    return branch.layers.empty() ? previous : offset + int64_t(branch.layers.size()) - 1;
}

/// Appends the layers of all branches to the block; returns the last layer of each branch.
std::vector<int64_t> aux_append_branches(Block &block, const std::vector<Block> &branches,
                                         int64_t previous) {
    std::vector<int64_t> tails;
    tails.reserve(branches.size());
    for (const Block &branch : branches) {
        tails.push_back(aux_append_branch(block, branch, previous));
    }
    return tails;
}

/// The sum of the branches: the first is the layer's source, the others its residuals.
Layer aux_add_layer(const std::vector<int64_t> &tails, const std::vector<int64_t> &sizes) {
    Layer join = Identity(sizes[0]);
    join.source = tails[0];
    for (std::size_t i = 1; i < tails.size(); ++i) {
        join.residuals.push_back({tails[i], nullptr});
    }
    return join;
}

/// The concatenation of the branches along concat_dim: each branch embedded at its place in the
/// joined vector, the first as the layer's source, the others as residuals.
CORA_FROM_NUMBERS Layer aux_concat_layer(const std::vector<int64_t> &tails,
                                         const std::vector<int64_t> &sizes,
                                         const std::vector<std::vector<int64_t>> &output_shapes,
                                         int64_t concat_dim) {
    // the shapes of the branches and the joined shape
    const std::vector<std::vector<int64_t>> shapes = aux_output_shapes(output_shapes, sizes);
    const std::vector<int64_t> joined = aux_joined(shapes, concat_dim);
    const Tensor zeros = Tensor::zeros({aux_count(joined)});
    Layer join;
    // each branch embedded at its place along concat_dim
    int64_t shift = 0;
    for (std::size_t i = 0; i < shapes.size(); ++i) {
        const Layer embed =
            Gather(aux_embedding(shapes[i], joined, concat_dim, shift), sizes[i], zeros);
        shift += shapes[i][std::size_t(concat_dim)];
        if (i == 0) {
            join = embed;
            join.source = tails[0];
        } else {
            join.residuals.push_back({tails[i], std::make_shared<Layer>(embed)});
        }
    }
    return join;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the branches of an add differ in output size.
void aux_check_sizes(const std::vector<int64_t> &sizes) {
    for (const int64_t size : sizes) {
        if (!(size == sizes[0])) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "the branches of an add have the same output size, got " +
                          std::to_string(sizes[0]) + " and " + std::to_string(size));
        }
    }
}

/// Raises if the output shapes do not fit the outputs of their branches, the concat dimension is
/// none of theirs, or they differ in rank or in a dimension that is not joined.
void aux_check_shapes(const std::vector<std::vector<int64_t>> &shapes,
                      const std::vector<int64_t> &sizes, int64_t concat_dim) {
    for (std::size_t i = 0; i < shapes.size(); ++i) {
        if (!(aux_count(shapes[i]) == sizes[i])) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "the output shape " + shape_text(shapes[i]) + " does not fit the " +
                          std::to_string(sizes[i]) + " outputs of branch " + std::to_string(i));
        }
    }
    if (!(concat_dim >= 0 && concat_dim < int64_t(shapes[0].size()))) {
        CORA_FAIL(Error::wrong_input_in_constructor, "the concat dimension is a dimension of the "
                                                     "output shapes, got " +
                                                         std::to_string(concat_dim));
    }

    // the ranks agree, and so do the dimensions that are not joined
    for (const std::vector<int64_t> &shape : shapes) {
        if (!(shape.size() == shapes[0].size())) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "the branches' output shapes need the same rank, got " +
                          shape_text(shapes[0]) + " and " + shape_text(shape));
        }
        for (std::size_t d = 0; d < shape.size(); ++d) {
            if (!(int64_t(d) == concat_dim || shape[d] == shapes[0][d])) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          "the output shapes differ in a dimension "
                          "that is not joined: " +
                              shape_text(shapes[0]) + " and " + shape_text(shape));
            }
        }
    }
}

/// Raises if there is no path, or the output shapes are not one per path (or none).
void aux_check_inputs(const std::vector<std::vector<AnyLayer>> &paths,
                      const std::vector<std::vector<int64_t>> &output_shapes) {
    if (!(!paths.empty() && (output_shapes.empty() || output_shapes.size() == paths.size()))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "a composite needs paths and one output shape per path (or none), got " +
                      std::to_string(paths.size()) + " paths and " +
                      std::to_string(output_shapes.size()) + " shapes");
    }
}


// The composite -----------------------------------------------------------------------------------

/// The pairs of the composite after the layer `previous`: the pairs of each path on its own
/// numbering (-1: the input), then joined into one block with the aggregation layer.
Block aux_steps(const std::vector<std::vector<AnyLayer>> &paths, Aggregation aggregation,
                const std::vector<std::vector<int64_t>> &output_shapes, int64_t concat_dim,
                int64_t n, int64_t previous) {
    // the pairs of each path (an empty path is the input itself)
    std::vector<Block> branches;
    branches.reserve(paths.size());
    for (const std::vector<AnyLayer> &path : paths) {
        branches.push_back(path.empty() ? Block{} : AnyLayer::pairs(path, n));
    }
    // the sizes and the shapes of the branches fit their aggregation
    const std::vector<int64_t> sizes = aux_branch_sizes(branches, n);
    if (aggregation == Aggregation::add) {
        aux_check_sizes(sizes);
    } else {
        aux_check_shapes(aux_output_shapes(output_shapes, sizes), sizes, concat_dim);
    }
    // the branches' layers on absolute sources, then the aggregation with the identity
    Block block;
    const std::vector<int64_t> tails = aux_append_branches(block, branches, previous);
    block.layers.push_back(aggregation == Aggregation::add
                               ? aux_add_layer(tails, sizes)
                               : aux_concat_layer(tails, sizes, output_shapes, concat_dim));
    block.activations.push_back(Activation::identity);
    return block;
}

/// The number of inputs of the composite: those of the first linear layer or sized layer at the
/// start of a path (-1: none, the layer before gives it).
int64_t aux_size(const std::vector<std::vector<AnyLayer>> &paths) {
    for (const std::vector<AnyLayer> &path : paths) {
        if (path.empty()) {
            continue;
        }
        const AnyLayer &front = path.front();
        if (front.is_linear() && front.map().source == kPrevious) {
            return front.map().inputs();
        }
        if (!front.is_linear() && front.size() >= 1) {
            return front.size();
        }
    }
    return -1;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Composite::Composite(const std::vector<std::vector<AnyLayer>> &paths, Aggregation aggregation,
                     const std::vector<std::vector<int64_t>> &output_shapes, int64_t concat_dim)
    : AnyLayer(Activation::identity, "composite", aux_size(paths)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(paths, output_shapes);
    }

    // 1. the pairs of the paths and the aggregation, once the input size is known
    steps_ = [paths, aggregation, output_shapes, concat_dim](int64_t n, int64_t previous) {
        return aux_steps(paths, aggregation, output_shapes, concat_dim, n, previous);
    };
    // 2. the paths and the aggregation as given, for the display
    paths_ = std::make_shared<const std::vector<std::vector<AnyLayer>>>(paths);
    aggregation_ = aggregation;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
