// layer - a layer of a neural network: a linear map, an activation, or a layer of several steps
//
//           y = W x + b  (a linear layer),  y = a(x)  (an activation, neuron by neuron)
//
// A network is the list of its layers, as the user writes it: NeuralNetwork({Conv2d(...), ReLU(),
// Linear(W, b), Softmax()}). Layer is a linear map: the weights W (out, in) and the bias b (out),
// or a convolution or a gather (a plan, never a matrix); Linear, Conv2d, Gather, Identity,
// BatchNorm, ... derive from it and only add constructors. AnyLayer is one entry of the list, named
// by its class: a linear layer, an activation (ReLU, Sigmoid, ...: its size from the layer before,
// an argument only at the start of a network), or a layer of several steps (Softmax, MaxPool2d,
// Composite, ...). The network keeps the list as given and evaluates it as pairs (linear map,
// Activation): a linear layer and the activation after it are one pair, two linear layers in a row
// get the identity as the activation between them, an activation without a linear layer before it
// gets the identity map, and a layer of several steps expands into its pairs (AnyLayer::pairs).
//
// Syntax:
//           AnyLayer L = Linear(W, b);
//           AnyLayer L = {W, b};
//           AnyLayer L = ReLU();
//           Block B = AnyLayer::pairs(layers);
//           Block B = AnyLayer::pairs(layers, size);
//
// Inputs:
//           W - weights (out, in)
//           b - bias (out)
//           layers - the layers of a network, first to last
//           size - the number of inputs of the list; optional, default: from its first layer
//
// Outputs:
//           L - one layer of a network's list
//           B - the pairs (linear map, activation) of the list
//
// See also: cora/nn/neural_network/neural_network.h, linear.h, relu.h, composite.h
//
// References: none (the layers of a network, no paper's algorithm)

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nnLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <array>
#include <concepts>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {
class NeuralNetwork;

/// The source of a layer that reads the layer before (Layer::source).
inline constexpr int64_t kPrevious = -2;

/// The activation of a pair (linear map, activation), neuron by neuron: the tag the algorithms
/// switch on; a network's list names it by its class (ReLU(), Sigmoid(), ...).
enum class Activation {
    /// The identity.
    identity,
    /// The rectified linear unit.
    relu,
    /// The logistic sigmoid.
    sigmoid,
    /// The hyperbolic tangent.
    tanh,
    /// The square.
    square,
    /// The sign.
    sign,
    /// The exponential.
    exp,
    /// The reciprocal 1 / max(x, 1).
    reciprocal,
    /// The product [a o b; 0] of the halves (verify only).
    product,
    /// The floor.
    floor,
    /// The cube.
    cube,
    /// The inverse 1 / x (x > 0).
    inverse,
    /// The sine.
    sin,
    /// The cosine.
    cos,
    /// The softplus.
    softplus,
    /// The root sqrt x (x >= 0).
    root,
    /// The inverse square root x^(-1/2) (x > 0).
    inv_sqrt_root,
    /// The group sort (points only: Layer::group_size).
    group_sort
};

/// The index lists and kernel matrices of a convolution or a gather (priv_linear_plan.h).
struct LinearPlan;

struct Conv2dOptions;
struct Layer;

/// A residual input of a layer: the output of layer `source` (-1: the network's input) through its
/// own linear map (null: the identity), added to the layer's linear part.
struct Residual {
    /// The layer that the residual connection reads from.
    int64_t source = -1;
    /// The map that the residual is passed through.
    std::shared_ptr<const Layer> map = nullptr;
};

/// A linear layer: the weights W (out, in) and the bias b (out), or a convolution or a gather
/// (plan, never a matrix), of the output of layer source (-1: the input), plus the residuals' maps
/// of their sources (the network adds their biases into b).
struct Layer {
    /// The name of a layer of this class in a network's list (AnyLayer::name).
    static constexpr const char *kName = "layer";

    /// The weight matrix of the layer.
    Tensor W;
    /// The bias vector of the layer.
    Tensor b;
    /// The plan of the linear map of the layer.
    std::shared_ptr<const LinearPlan> plan = nullptr;
    /// The layer that the input comes from.
    int64_t source = kPrevious;

    /// The residual connections that are added to the input.
    std::vector<Residual> residuals = {};
    /// The group of Activation::group_sort: consecutive neurons sorted ascending together.
    int64_t group_size = 2;

    /// The layer with its convolution by Tensor::conv2d and conv_transpose2d (torch's own, on CUDA
    /// cuDNN's) instead of the patches' products: the same map, other rounding. Another layer:
    /// itself.
    Layer native_convolution(bool on = true) const;
    /// A convolution's shape: 0 unless the layer is one (not transposed).
    int64_t conv_channels(bool out) const;

    /// The number of pixels of the input or the output of a convolution.
    int64_t conv_pixels(bool out) const;
    /// The sorted input pixels that a convolution's output pixels read.
    std::vector<int64_t> conv_reads(const std::vector<int64_t> &out_pixels) const;

    /// The number of inputs of the layer.
    int64_t inputs() const;

    /// The number of outputs of the layer.
    int64_t outputs() const;

    /// The shape of the input or the output (out): (channels, height, width) of a convolution or
    /// its transpose, else (inputs) or (outputs).
    std::vector<int64_t> shape(bool out) const;
    /// The entries per row of a product's largest intermediate (a convolution's patches).
    int64_t work() const;
    /// W times each row of x (..., in) without the bias.
    Tensor rows(const Tensor &x) const { return aux_product(x, false, false); }

    /// The product of the absolute values of the rows with x.
    Tensor abs_rows(const Tensor &x) const { return aux_product(x, true, false); }

    /// The product of the transposed rows with y.
    Tensor rows_t(const Tensor &y) const { return aux_product(y, false, true); }

    /// The product of the transposed absolute values of the rows with y.
    Tensor abs_rows_t(const Tensor &y) const { return aux_product(y, true, true); }
    /// The layer in the dtype, on the device (empty: where it is).
    Layer to(DType dtype, const std::string &device = "") const;
    /// The matrix W (out, in), built from the unit vectors for a convolution or a gather.
    Tensor dense() const;
    /// Whether every entry of W is at least 0 (a convolution's kernel, a gather's factors).
    bool nonnegative() const;

  protected:
    /// ONNX's Conv of the input (channels, height, width) (Conv2d); check_bias: the bias has one
    /// entry per output.
    static Layer aux_conv2d_layer(const Tensor &kernel, const Tensor &bias,
                                  const std::vector<int64_t> &input, const Conv2dOptions &options,
                                  bool check_bias = true);
    /// ONNX's ConvTranspose (ConvTranspose2d): the transpose of the convolution from its output.
    static Layer aux_conv_transpose2d_layer(const Tensor &kernel, const Tensor &bias,
                                            const std::vector<int64_t> &output,
                                            const Conv2dOptions &options);
    /// The gather of the inputs index (Gather), times the factors scale (undefined: 1).
    static Layer aux_gather_layer(const std::vector<int64_t> &index, int64_t inputs,
                                  const Tensor &bias, const Tensor &scale);

  private:
    Tensor aux_product(const Tensor &x, bool absolute, bool transposed) const;
    Tensor aux_windows(const Tensor &x, bool absolute, bool transposed) const;
};

/// The pairs (linear map, activation) that a network stores: the layers with their activations,
/// one each, numbered from the one after the layer they read (-1: the input).
struct Block {
    /// The layers of the block.
    std::vector<Layer> layers;
    /// The activations of the block.
    std::vector<Activation> activations;
};

/// The pairs of a layer of several steps that reads n values from the layer `previous`.
using LayerSteps = std::function<Block(int64_t n, int64_t previous)>;

/// How a composite layer joins the outputs of its paths (defined in composite.h).
enum class Aggregation;

/// One layer of a network's list: a linear layer (Linear, Conv2d, ...), an activation (ReLU, ...)
/// or a layer of several steps (Softmax, MaxPool2d, Composite, ...).
class AnyLayer {
  public:
    // Construction --------------------------------------------------------------------------------

    /// A linear layer: Linear, Conv2d, Gather, Identity, BatchNorm, ... (every Layer), named by its
    /// class (L::kName).
    template <class L>
        requires std::derived_from<L, Layer>
    AnyLayer(L map) : AnyLayer(Layer(std::move(map)), L::kName) {}

    /// The short form of Linear(W, b): the weights W (out, in) and the bias b (out).
    AnyLayer(const Tensor &W, const Tensor &b);


    // Basic ---------------------------------------------------------------------------------------

    /// Whether it is a linear layer (map holds it).
    bool is_linear() const { return linear_; }

    /// The linear map of a linear layer.
    const Layer &map() const { return map_; }

    /// The activation of an activation layer (identity for the others).
    Activation activation() const { return activation_; }

    /// The number of its inputs; -1: those of the layer before.
    int64_t size() const { return size_; }

    /// The name of the layer's class in snake case: "linear", "conv2d", "relu", "softmax", ...;
    /// "layer" for a plain Layer.
    const std::string &name() const { return name_; }

    /// Whether it is a layer of several steps (Softmax, MaxPool2d, Composite, ...).
    bool has_steps() const { return static_cast<bool>(steps_); }

    /// The paths of a composite, each a list of layers (empty: the identity); none for another.
    const std::vector<std::vector<AnyLayer>> &paths() const {
        static const std::vector<std::vector<AnyLayer>> none;
        return paths_ ? *paths_ : none;
    }

    /// How a composite joins its paths (the first value, add, for another layer).
    Aggregation aggregation() const { return aggregation_; }


    // Operations ----------------------------------------------------------------------------------

    /// The pairs (linear map, activation) of the layers, first to last; size gives the inputs where
    /// the first layer does not (an activation at the start of a network).
    static Block pairs(const std::vector<AnyLayer> &layers, int64_t size = -1);

  protected:
    /// A linear layer of the name (the network names the maps of its pairs).
    AnyLayer(Layer map, std::string name);
    friend class NeuralNetwork;

    /// An activation neuron by neuron on size values (-1: as many as the layer before gives),
    /// or the steps of a layer of several steps.
    AnyLayer(Activation activation, std::string name, int64_t size, LayerSteps steps = {});

    /// The steps of a layer of several steps (unset: none).
    LayerSteps steps_;
    /// The group of Activation::group_sort.
    int64_t group_size_ = 2;
    /// The paths of a composite (null: none).
    std::shared_ptr<const std::vector<std::vector<AnyLayer>>> paths_ = nullptr;
    /// How a composite joins its paths.
    Aggregation aggregation_{};

  private:
    bool linear_ = false;
    Layer map_;
    Activation activation_ = Activation::identity;
    int64_t size_ = -1;
    std::string name_;
};

namespace detail {
/// Tag of the constructor of NeuralNetwork from its pairs (linear map, activation), as the
/// library's own algorithms build a network: the maps and the activations, one each.
struct Pairs {};
} // namespace detail

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
