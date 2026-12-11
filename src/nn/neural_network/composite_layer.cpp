// composite_layer - a composite layer: parallel branches whose outputs are added or joined
//
// A composite layer applies several branches (each a list of layers) to the same input and
// aggregates their outputs: 'add' sums them, 'concat' joins them along a dimension of their
// output shapes. This port's layers form a graph (a layer reads one source and any residuals), so
// the composite is lowered to the branches' layers and one aggregation layer that reads the last
// layer of each branch: for 'add' the identity of the first branch plus the others as identity
// residuals, for 'concat' each branch embedded at its place in the joined vector by a gather
// (zeros elsewhere). Points, batches of zonotopes and verify take the graph; a set evaluation of
// a chain does not (as for residuals in general). A branch without layers is the skip connection.
// Raises Error::wrong_input_in_constructor if a branch has no layers and activations alike, the
// branches of an add differ in their output size, an output shape does not fit its branch's
// outputs, the concat dimension is no dimension of the output shapes, the output shapes differ in
// rank or in a dimension that is not joined, or the input size is below 1.
//
// Syntax:
//           block = NeuralNetwork::composite_layer(branches, aggregation, input_size);
//           block = NeuralNetwork::composite_layer(branches, aggregation, input_size,
//             output_shapes);
//           block = NeuralNetwork::composite_layer(branches, aggregation, input_size,
//             output_shapes, concat_dim);
//           block = NeuralNetwork::composite_layer(branches, aggregation, input_size,
//             output_shapes, concat_dim, previous);
//           NeuralNetwork nn(NeuralNetwork::composite_layer({b1, b2}, Aggregation::add, n));
//
// Inputs:
//           branches - blocks whose sources are -1 (the input) or their own layers
//           aggregation - add or concat
//           input_size - the number of values the branches read
//           output_shapes - the shape of each branch's output (optional, default: its size)
//           concat_dim - the dimension joined; optional, default 0
//           previous - the layer the composite reads; optional, default -1
//
// Outputs:
//           block - the layers of all branches and the aggregation, with their activations
//
// See also: cora/nn/neural_network/neural_network.h, nonlinear_layers.cpp
//
// References: none (a layer of the toolbox, no paper's algorithm)

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/other/nnCompositeLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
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

using Layer = NeuralNetwork::Layer;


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
std::vector<int64_t> aux_branch_sizes(const std::vector<NeuralNetwork::Block> &branches,
                                      int64_t input_size) {
    std::vector<int64_t> sizes;
    sizes.reserve(branches.size());
    for (const NeuralNetwork::Block &branch : branches) {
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
int64_t aux_append_branch(NeuralNetwork::Block &block, const NeuralNetwork::Block &branch,
                          int64_t previous) {
    const int64_t offset = previous + 1 + int64_t(block.layers.size());
    const auto absolute = [&](int64_t source) { return source < 0 ? previous : offset + source; };
    for (std::size_t j = 0; j < branch.layers.size(); ++j) {
        Layer layer = branch.layers[j];
        layer.source = layer.source == NeuralNetwork::kPrevious
                           ? (j == 0 ? previous : offset + int64_t(j) - 1)
                           : absolute(layer.source);
        for (NeuralNetwork::Residual &r : layer.residuals) {
            r.source = absolute(r.source);
        }
        block.layers.push_back(layer);
        block.activations.push_back(branch.activations[j]);
    }
    // an empty branch is the input itself
    return branch.layers.empty() ? previous : offset + int64_t(branch.layers.size()) - 1;
}

/// Appends the layers of all branches to the block; returns the last layer of each branch.
std::vector<int64_t> aux_append_branches(NeuralNetwork::Block &block,
                                         const std::vector<NeuralNetwork::Block> &branches,
                                         int64_t previous) {
    std::vector<int64_t> tails;
    tails.reserve(branches.size());
    for (const NeuralNetwork::Block &branch : branches) {
        tails.push_back(aux_append_branch(block, branch, previous));
    }
    return tails;
}

/// The sum of the branches: the first is the layer's source, the others its residuals.
Layer aux_add_layer(const std::vector<int64_t> &tails, const std::vector<int64_t> &sizes) {
    Layer join = Layer::identity(sizes[0]);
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
            Layer::gather(aux_embedding(shapes[i], joined, concat_dim, shift), sizes[i], zeros);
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

/// Raises if a branch has no activation for a layer or the other way round.
void aux_check_branch(const NeuralNetwork::Block &branch) {
    if (!(branch.layers.size() == branch.activations.size())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("composite_layer: a layer and an activation each"));
    }
}

/// Raises if the branches of an add differ in output size.
void aux_check_sizes(const std::vector<int64_t> &sizes) {
    for (const int64_t size : sizes) {
        if (!(size == sizes[0])) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "composite_layer: the branches of an add have the same output size, got " +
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
                      "composite_layer: the output shape " + shape_text(shapes[i]) +
                          " does not fit the " + std::to_string(sizes[i]) + " outputs of branch " +
                          std::to_string(i));
        }
    }
    if (!(concat_dim >= 0 && concat_dim < int64_t(shapes[0].size()))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "composite_layer: the concat dimension is a dimension of the "
                  "output shapes, got " +
                      std::to_string(concat_dim));
    }

    // the ranks agree, and so do the dimensions that are not joined
    for (const std::vector<int64_t> &shape : shapes) {
        if (!(shape.size() == shapes[0].size())) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "composite_layer: the branches' output shapes need the same rank, got " +
                          shape_text(shapes[0]) + " and " + shape_text(shape));
        }
        for (std::size_t d = 0; d < shape.size(); ++d) {
            if (!(int64_t(d) == concat_dim || shape[d] == shapes[0][d])) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          "composite_layer: the output shapes differ in a dimension "
                          "that is not joined: " +
                              shape_text(shapes[0]) + " and " + shape_text(shape));
            }
        }
    }
}

/// Raises if the inputs of NeuralNetwork::composite_layer are wrong: no branch, an input size below
/// 1, output shapes that are not one per branch, a branch without an activation for a layer or the
/// other way round, and the sizes and shapes of the branches.
void aux_check_inputs(const std::vector<NeuralNetwork::Block> &branches, int64_t input_size,
                      const std::vector<std::vector<int64_t>> &output_shapes,
                      Aggregation aggregation, int64_t concat_dim) {
    if (!(!branches.empty() && input_size >= 1 &&
          (output_shapes.empty() || output_shapes.size() == branches.size()))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "composite_layer: branches, an input size >= 1 and one output shape per "
                  "branch (or none), got " +
                      std::to_string(branches.size()) + " branches");
    }
    for (const NeuralNetwork::Block &branch : branches) {
        aux_check_branch(branch);
    }
    const std::vector<int64_t> sizes = aux_branch_sizes(branches, input_size);
    if (aggregation == Aggregation::add) {
        aux_check_sizes(sizes);
    } else {
        aux_check_shapes(aux_output_shapes(output_shapes, sizes), sizes, concat_dim);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The composite -----------------------------------------------------------------------------------

CORA_FROM_NUMBERS NeuralNetwork::Block NeuralNetwork::composite_layer(
    const std::vector<Block> &branches, Aggregation aggregation, int64_t input_size,
    const std::vector<std::vector<int64_t>> &output_shapes, int64_t concat_dim, int64_t previous) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(branches, input_size, output_shapes, aggregation, concat_dim);
    }

    // 1. the block of the branches' layers
    Block block;
    // 2. the layers of each branch on absolute sources; the last layer of each
    const std::vector<int64_t> tails = aux_append_branches(block, branches, previous);
    // 3. the output size of each branch
    const std::vector<int64_t> sizes = aux_branch_sizes(branches, input_size);
    // 4. the aggregation layer: the first branch is its source, the others its residuals
    block.layers.push_back(aggregation == Aggregation::add
                               ? aux_add_layer(tails, sizes)
                               : aux_concat_layer(tails, sizes, output_shapes, concat_dim));
    // 5. the identity as its activation
    block.activations.push_back(Activation::identity);
    // 6. the block
    return block;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
