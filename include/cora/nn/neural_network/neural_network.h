// neural_network - a feed-forward network of affine layers and activations, on points and sets
//
//           N(x) = h_K  with  h_0 = x,  h_k = a_k(W_k h_(k-1) + b_k)  for k = 1, ..., K
//
// Layer k maps h to a_k(W_k h + b_k) with the activation a_k (see Activation: identity, ReLU,
// sigmoid, tanh, x^2, sign, exp, ...); without activations given, every layer but the last is
// followed by max(., 0). A set that goes through the network comes out as a zonotope (or polynomial
// zonotope) that contains the outputs of all its points: an affine layer maps it exactly, and an
// activation is enclosed neuron by neuron by one line and an error (poly_method "singh", order 1:
// the tightest parallelogram of a ReLU, [Singh et al., NeurIPS 2018, Thm. 3.1 and 3.2] for sigmoid
// and tanh; for x^2 the secant slope l + u). On a polynomial zonotope the factors stay,
// evaluate_with_input returns the pairs (x, N(x)), and a neuron may have an order k
// (NnOptions::orders), raised by refine. For points and verify, a layer may be a convolution or a
// gather (conv2d.cpp) and form a graph (a ResNet's residuals).
//
// Syntax:
//           NeuralNetwork nn(layers);
//           NeuralNetwork nn(layers, activations);
//           NeuralNetwork nn(block);
//           NeuralNetwork nn = NeuralNetwork::random(options);
//           Tensor y = nn.evaluate(x);
//           Zonotope Y = nn.evaluate(X);
//           PolyZonotope XY = nn.evaluate_with_input(PolyZonotope(X));
//
// Inputs:
//           layers - the layers, first to last: each a matrix W (out, in) with a bias b (out), a
//             convolution or a gather; each layer's inputs match the outputs of its source and
//             residuals, and every layer but the last is read by a later one
//           activations - the activation of every layer, the last one included (one per layer)
//           block - layers with their activations, as the layers of Block (exp, softmax, max
//             pooling, softplus, root, group sort, composite) build them
//           options - the sizes of a random network, see RandomOptions
//           x - points (N, in)
//           X - the input set, a zonotope or a polynomial zonotope of dimension in
//
// Outputs:
//           nn - the network of the layers; the layers followed by a ReLU except the last if no
//             activations are given
//           y - the outputs at the points (N, out)
//           Y - a zonotope that contains the outputs of every point of X
//           XY - a polynomial zonotope of the pairs (x, N(x)) for x in X
//
// See also: cora/cont_set/zonotope/zonotope.h, cora/cont_set/poly_zonotope/poly_zonotope.h
//
// References:
//    [1] T. Ladner, M. Althoff. "Automatic abstraction refinement in neural network verification
//        using sensitivity analysis", HSCC 2023.
//    [2] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/neuralNetwork.m
// CORA: nn/@neuralNetwork/refine.m
// CORA: nn/@neuralNetwork/getRefinableLayers.m
// CORA: nn/@neuralNetwork/getNumNeurons.m
// CORA: nn/@neuralNetwork/getNumParams.m
// CORA: nn/layers/linear/nnLinearLayer.m
// CORA: nn/layers/linear/nnIdentityLayer.m
// CORA: nn/layers/linear/nnElementwiseAffineLayer.m
// CORA: nn/layers/linear/nnBatchNormLayer.m
// CORA: nn/layers/linear/nnAvgPool2DLayer.m
// CORA: nn/layers/linear/nnLipConstrLinearLayer.m
// CORA: nn/layers/nonlinear/nnExpLayer.m
// CORA: nn/layers/nonlinear/nnSoftmaxLayer.m
// CORA: nn/layers/nonlinear/nnMaxPool2DLayer.m
// CORA: nn/@neuralNetwork/evaluateZonotopeBatch.m
// CORA: nn/@neuralNetwork/backprop.m
// CORA: nn/layers/nonlinear/@nnActivationLayer/evaluateTaylm.m
// CORA: nn/layers/nonlinear/@nnActivationLayer/evaluateConZonotope.m
// CORA: nn/@neuralNetwork/backpropIntervalBatch.m
// CORA: nn/@neuralNetwork/propagateBounds.m
// CORA: nn/@neuralNetwork/getInputNeuronOrder.m
// CORA: nn/@neuralNetwork/getNormalForm.m
// CORA: nn/@neuralNetwork/verify.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/taylm/taylm.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/neural_network/verify.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {
// The activations ---------------------------------------------------------------------------------

/// A layer's function: square, sign, reciprocal 1 / max(x, 1), product [a o b; 0] (verify only),
/// floor, cube, inverse 1 / x (x > 0), sin, cos, softplus, root sqrt x (x >= 0), inv_sqrt_root
/// x^(-1/2) (x > 0), group_sort (points only: Layer::group_size).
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
    /// The reciprocal.
    reciprocal,
    /// The product of the inputs.
    product,
    /// The floor.
    floor,
    /// The cube.
    cube,
    /// The inverse.
    inverse,
    /// The sine.
    sin,
    /// The cosine.
    cos,
    /// The softplus.
    softplus,
    /// The root.
    root,
    /// The inverse square root.
    inv_sqrt_root,
    /// The group sort.
    group_sort
};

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

/// What refine raises: all neurons, the layer of the largest heuristic, or the neurons of
/// the layer of the neuron of the largest heuristic whose heuristic is above gamma times it.
enum class RefineType {
    /// Refine all layers.
    all,
    /// Refine one layer.
    layer,
    /// Refine one neuron.
    neuron,
};

/// The heuristic of refine: the approximation errors, those divided by the (1-based) index of the
/// refinable layer, or none (every neuron counts, with type all).
enum class RefineHeuristic {
    /// Pick by the approximation error.
    approx_error,
    /// Pick by the bias of the layer.
    layer_bias,
    /// Pick all.
    all,
};


// The options -------------------------------------------------------------------------------------

/// The error of the regression line: extremum (the default), that of the ends and the stationary
/// points; bracket, the looser one of the derivative bracket.
enum class RegressionError {
    /// The extremum of the approximation.
    extremum,
    /// The bracket of the approximation.
    bracket,
};

/// The sizes of NeuralNetwork::random (0: drawn at random), the activation of every layer and the
/// seed.
struct RandomOptions {
    /// The number of inputs.
    int64_t inputs = 0;
    /// The number of outputs.
    int64_t outputs = 0;
    /// The number of layers.
    int64_t layers = 0;
    /// The number of hidden neurons per layer.
    int64_t hidden = 0;
    /// The activation of the hidden layers.
    Activation activation = Activation::sigmoid;
    /// The seed of the random weights.
    uint64_t seed = 1;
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


// The refinement ----------------------------------------------------------------------------------

/// How refine raises the orders.
struct RefineOptions {
    /// The maximal order of the polynomial.
    int max_order = 5;
    /// What the refinement refines.
    RefineType type = RefineType::layer;
    /// How the refinement picks what to refine.
    RefineHeuristic heuristic = RefineHeuristic::approx_error;
    /// The factor gamma of the refinement.
    double gamma = 0.1;
};


// The batches -------------------------------------------------------------------------------------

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

/// The input intervals of an activation layer's neurons: undefined, or with a NaN, for none.
struct NnBounds {
    /// The lower bounds of the interval.
    Tensor l;
    /// The upper bounds of the interval.
    Tensor u;
};

/// How a composite layer joins the outputs of its branches.
enum class Aggregation {
    /// The outputs of the branches are added.
    add,
    /// The outputs of the branches are concatenated.
    concat,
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


// Reduction ---------------------------------------------------------------------------------------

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

/// The options of explain (no verbose output, no plots). A set of freed features keeps the class
/// if the network on the interval of the input with them moved, as a zonotope (poly_method
/// regression, the default), has every logit difference at most 0; a regression network: output
/// radius <= output_threshold.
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

struct ReducedNetwork;

/// The gradients of a loss in the weights of a dense network, one per layer: W (out, in) and b
/// (out) (what the layers accumulate while the gradient goes back).
struct WeightGradients {
    /// The weight matrices.
    std::vector<Tensor> W;
    /// The bias vectors.
    std::vector<Tensor> b;
};


// The network -------------------------------------------------------------------------------------

/// A feed-forward network of affine layers and activations, on points and sets.
class NeuralNetwork {
  public:
    /// A 2-D convolution's strides, dilations, pads (top, left, bottom, right) and groups.
    struct Conv2d {
        /// The stride of the convolution.
        std::array<int64_t, 2> stride{1, 1};

        /// The dilation of the convolution.
        std::array<int64_t, 2> dilation{1, 1};

        /// The padding of the convolution: top, left, bottom, right.
        std::array<int64_t, 4> pads{0, 0, 0, 0};
        /// The number of groups of the convolution.
        int64_t groups = 1;
    };

    /// The index lists and kernel matrices of a convolution or a gather (conv2d.cpp).
    struct LinearPlan;

    /// The source of a layer that reads the layer before (Layer::source).
    static constexpr int64_t kPrevious = -2;

    struct Layer;

    /// A residual input of a layer: the output of layer `source` (-1: the network's input)
    /// through its own linear map (null: the identity), added to the layer's linear part.
    struct Residual {
        /// The layer that the residual connection reads from.
        int64_t source = -1;
        /// The map that the residual is passed through.
        std::shared_ptr<const Layer> map = nullptr;
    };

    /// One layer: the weights W (out, in) and the bias b (out), or a convolution or a gather
    /// (plan, never a matrix: conv2d.cpp), of the output of layer source (-1: the input), plus
    /// the residuals' maps of their sources (the network adds their biases into b).
    struct Layer {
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

        /// ONNX's Conv of the input (channels, height, width) in C order: kernel (out, in /
        /// groups, kh, kw), the bias one entry per output (out channels times pixels).
        static Layer conv2d(const Tensor &kernel, const Tensor &bias,
                            const std::vector<int64_t> &input, const Conv2d &spec,
                            bool check_bias = true);
        /// ONNX's ConvTranspose (kernel (in, out / groups, kh, kw)): the transpose of the conv2d
        /// from its output (channels, height, width) back to its input, with the same spec.
        static Layer conv_transpose2d(const Tensor &kernel, const Tensor &bias,
                                      const std::vector<int64_t> &output, const Conv2d &spec);
        /// Output i is input index[i] (negative: 0) times scale[i] (undefined: 1), plus the bias;
        /// an input may repeat.
        static Layer gather(const std::vector<int64_t> &index, int64_t inputs, const Tensor &bias,
                            const Tensor &scale = Tensor());

        /// A convolution on windows side by side (conv2d.cpp): window w maps its `m_in` input
        /// pixels `in_pixels[w m_in + t]` (sorted, then -1: none) to its `m_out` output pixels;
        /// rows (windows, ..., cin m_in) to (windows, ..., cout m_out), channel-major, no bias.
        static Layer conv_windows(const Layer &conv, const std::vector<int64_t> &out_pixels,
                                  int64_t m_out, const std::vector<int64_t> &in_pixels,
                                  int64_t m_in);
        /// A gather per window: output s of window w is its input `index[w m + s]` (-1: 0) of
        /// `inputs`; rows (windows, ..., inputs) to (windows, ..., m). No bias (zeros like `like`).
        static Layer gather_windows(const std::vector<int64_t> &index, int64_t m, int64_t inputs,
                                    const Tensor &like);
        /// The layer with its convolution by Tensor::conv2d and conv_transpose2d (torch's own, on
        /// CUDA cuDNN's) instead of the patches' products: the same map, other rounding (the
        /// products of radii gain its slack). Another layer: itself.
        Layer native_convolution(bool on = true) const;
        /// A convolution's shape: 0 unless the layer is one (not transposed).
        int64_t conv_channels(bool out) const;

        /// The number of pixels of the input or the output of a convolution.
        int64_t conv_pixels(bool out) const;
        /// The sorted input pixels that a convolution's output pixels read.
        std::vector<int64_t> conv_reads(const std::vector<int64_t> &out_pixels) const;

        /// A linear layer: W (out, in) and b (out).
        static Layer linear(const Tensor &W, const Tensor &b);
        /// The identity layer on n values.
        static Layer identity(int64_t n);
        /// An elementwise affine layer: scale .* x + offset on n values; scale and offset are
        /// one entry (all values) or n entries.
        static Layer elementwise_affine(const Tensor &scale, const Tensor &offset, int64_t n);
        /// A batch normalization layer in inference mode on the input (channels, height, width):
        /// (x - mean) / sqrt(var + epsilon) .* scale + offset per channel, folded into one map.
        static Layer batch_norm(const Tensor &scale, const Tensor &offset, const Tensor &mean,
                                const Tensor &var, const std::vector<int64_t> &input,
                                double epsilon = numerics::kBatchNormEpsilon);
        /// An average pooling layer: the mean of each pool window per channel (a depthwise
        /// convolution); an empty stride is the pool size.
        static Layer avg_pool2d(const std::array<int64_t, 2> &pool,
                                const std::vector<int64_t> &input,
                                const std::array<int64_t, 2> &stride = {0, 0},
                                const std::array<int64_t, 4> &pads = {0, 0, 0, 0});
        /// A Lipschitz-constrained linear layer: N (W x + b), N = diag(1 / max(1, |W| 1 / lambda)).
        static Layer lip_constr_linear(const Tensor &W, const Tensor &b, double lambda = 1.0);

        /// The number of inputs of the layer.
        int64_t inputs() const;

        /// The number of outputs of the layer.
        int64_t outputs() const;
        /// The entries per row of a product's largest intermediate (a convolution's patches).
        int64_t work() const;
        /// W times each row of x (..., in) without the bias; |W|; W^T times rows (..., out); |W|^T.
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

      private:
        Tensor aux_product(const Tensor &x, bool absolute, bool transposed) const;
        Tensor aux_windows(const Tensor &x, bool absolute, bool transposed) const;
    };

    /// A nonlinear layer that is lowered to several layers (as the ONNX front end does), with its
    /// activations: a network of the block, or the layers after layer `previous`
    /// of a larger one (their sources are absolute: -1 is the network's input).
    struct Block {
        /// The layers of the block.
        std::vector<Layer> layers;
        /// The activations of the block.
        std::vector<Activation> activations;
    };

    /// The exponential layer on n values: exp of each, after the layer `previous`.
    static Block exp_layer(int64_t n, int64_t previous = -1);
    /// The softmax layer on n values, exp(x_i - max x) / sum_j exp(x_j - max x): as
    /// 1 / sum_j exp(x_j - x_i), the differences exp layer then the sums and 1 / max(s, 1), which
    /// is the same function (two layers).
    static Block softmax_layer(int64_t n, int64_t previous = -1);
    /// The max pooling layer on the input (channels, height, width) in C order, for a pool
    /// (kh, kw): max(a, b) = b + relu(a - b) over the window's items in pairs, round by round (an
    /// empty stride is the pool size).
    static Block max_pool2d_layer(const std::array<int64_t, 2> &pool,
                                  const std::vector<int64_t> &input,
                                  const std::array<int64_t, 2> &stride = {0, 0},
                                  int64_t previous = -1);

    /// The softplus layer on n values, log(1 + e^(k x)) / k: k x, softplus, 1 / k (sharpness
    /// k > 0; two layers unless k is 1).
    static Block softplus_layer(int64_t n, double sharpness = 1.0, int64_t previous = -1);
    /// The root layer, sqrt x (x >= 0), on n values.
    static Block root_layer(int64_t n, int64_t previous = -1);

    /// The block of the inverse square root with n inputs, after the layer previous.
    static Block inv_sqrt_root_layer(int64_t n, int64_t previous = -1);
    /// The group sort layer on n values: groups of group_size consecutive neurons sorted
    /// ascending. Points and backprop only; there is no set version.
    static Block group_sort_layer(int64_t n, int64_t group_size = 2, int64_t previous = -1);
    /// A composite layer: the branches (blocks whose sources are -1 for the input, or
    /// their own layers) on the same input of input_size values, their outputs added or
    /// concatenated along concat_dim of the output shapes (default: flat vectors), as a graph.
    static Block composite_layer(const std::vector<Block> &branches, Aggregation aggregation,
                                 int64_t input_size,
                                 const std::vector<std::vector<int64_t>> &output_shapes = {},
                                 int64_t concat_dim = 0, int64_t previous = -1);
    /// The generator reduction of a batch: of the batch's generators keep the max_gens - n first of
    /// the ascending lengths, the others become the box
    /// diag(sum |g|); (B, max_gens, n). A batch with at most max_gens - n generators is kept.
    static ZonotopeBatch reduce_generators(const ZonotopeBatch &Z, int64_t max_gens);
    /// The merge buckets of an activation layer: its values at -inf and inf that are finite
    /// (the ReLU's: 0).
    static std::vector<double> merge_buckets(Activation activation);
    /// The regions of [-inf, inf] with a polynomial of the order each (the
    /// regression fit) whose error is below tol, from (pStart, dStart) below l_max to (pEnd, dEnd)
    /// above u_max.
    static std::vector<RegionPoly>
    find_region_polys(Activation activation, double tol, int order, double l_max, double u_max,
                      const std::vector<double> &p_start, double d_start,
                      const std::vector<double> &p_end, double d_end);

    /// A random dense network: layers of random affine maps (entries in
    /// [-1, 1)), each followed by the activation.
    static NeuralNetwork random(const RandomOptions &options = {});

    /// The network of a block.
    explicit NeuralNetwork(const Block &block) : NeuralNetwork(block.layers, block.activations) {}

    /// The network of the layers, first to last; each layer's inputs must match the outputs of
    /// its source and residuals, and every layer but the last must be read by a later one. Every
    /// layer but the last is followed by a ReLU.
    explicit NeuralNetwork(const std::vector<Layer> &layers);

    /// The same with the activation of every layer (one per layer, the last one included).
    NeuralNetwork(std::vector<Layer> layers, std::vector<Activation> activations);

    /// The number of layers.
    int64_t num_layers() const { return static_cast<int64_t>(layers_.size()); }

    /// The number of inputs.
    int64_t input_dim() const { return layers_.front().inputs(); }

    /// The number of outputs.
    int64_t output_dim() const { return layers_.back().outputs(); }
    /// Whether every layer is a matrix (the set operations other than verify need that).
    bool is_dense() const;
    /// Whether every layer reads the layer before only (the set operations other than verify and
    /// the points need that).
    bool is_chain() const;
    /// The output layer k reads: the index of a layer, -1 for the network's input.
    int64_t source(std::size_t k) const;

    /// The layers of the network.
    const std::vector<Layer> &layers() const { return layers_; }

    /// The activations of the network.
    const std::vector<Activation> &activations() const { return activations_; }

    /// The number of neurons in front of each layer and after the last, (num_layers + 1)
    /// entries.
    std::vector<int64_t> num_neurons() const;

    /// The learnable parameters of a dense network: the entries of all W and b.
    int64_t num_params() const;

    /// The outputs at the points, the rows of x (N, in): (N, out).
    Tensor evaluate(const Tensor &x) const;

    /// A zonotope that contains the outputs of every point of X (which may be a batch). Only the
    /// poly_method of the options is used.
    sets::Zonotope evaluate(const sets::Zonotope &X, const NnOptions &options = {}) const;

    /// A polynomial zonotope that contains the outputs of every point of X: the output rows of
    /// evaluate_with_input.
    sets::PolyZonotope evaluate(const sets::PolyZonotope &X, const NnOptions &options = {}) const;

    /// The set of the pairs (x, N(x)) for x in X, a zonotope of dimension in + out: the generators
    /// of X stay the first ones, so the output depends on the same factors.
    /// The generator of an exact neuron is not added.
    sets::Zonotope evaluate_with_input(const sets::Zonotope &X,
                                       const NnOptions &options = {}) const;

    /// The same for a polynomial zonotope: the factors and the exponents of X stay, the outputs
    /// are exact linear images in them, and the errors of the activations are added by options.
    sets::PolyZonotope evaluate_with_input(const sets::PolyZonotope &X,
                                           const NnOptions &options = {}) const;

    /// The outputs on Taylor models, one per input: per neuron the
    /// polynomial of poly_method and orders over its bounds, the error as the remainder. A chain.
    std::vector<sets::Taylm> evaluate_taylm(const std::vector<sets::Taylm> &x,
                                            const NnOptions &options = {}) const;

    /// A constrained zonotope that contains the outputs of every point of X: a chain of identity
    /// and ReLU layers, an unstable ReLU a new factor.
    sets::ConZonotope evaluate_con_zonotope(const sets::ConZonotope &X,
                                            const NnOptions &options = {}) const;

    /// A batch of zonotopes through the network, an activation by its line: the sets (B, n) and (B,
    /// q, n), a graph or a chain, any layer.
    ZonotopeBatch evaluate_zonotope_batch(const Tensor &c, const Tensor &G,
                                          const ZonotopeBatchOptions &options = {}) const;

    /// The gradients at the input sets (c, G) of a loss with the gradients grad_c (B, m), grad_gen
    /// (B, q + errors, m), grad_dr (B, m) at the output of evaluate_zonotope_batch. exact: through
    /// the lines' bounds, else the lines are held.
    ZonotopeBatch backprop_zonotope_batch(const Tensor &c, const Tensor &G, const Tensor &grad_c,
                                          const Tensor &grad_gen, const Tensor &grad_dr = Tensor(),
                                          const ZonotopeBatchOptions &options = {},
                                          bool exact = false) const;
    /// The same with the gradients in the weights ('sum': the
    /// center's term g_c c^T plus the generators' g_G G^T summed over the batch, the bias from the
    /// center).
    ZonotopeBatch backprop_zonotope_batch(const Tensor &c, const Tensor &G, const Tensor &grad_c,
                                          const Tensor &grad_gen, const Tensor &grad_dr,
                                          const ZonotopeBatchOptions &options, bool exact,
                                          WeightGradients &weights) const;

    /// The gradient of the loss at the input (B, in) for the loss's gradient grad_out (B, out) at
    /// the output of the network at the points x (B, in); the weights are not
    /// updated. A chain of any layers but a product.
    Tensor backprop(const Tensor &x, const Tensor &grad_out) const;

    /// The interval [yl, yu] (B, out) of the outputs over the interval [l, u] (B, in) by interval
    /// arithmetic (Gowal et al. 2019): a layer's midpoint through W, its radius through |W|.
    /// Differentiable on the torch backend, in the weights too.
    std::pair<Tensor, Tensor> evaluate_interval_batch(const Tensor &l, const Tensor &u) const;

    /// The bounds [gl, gu] (B, in) of the gradients at the input over the interval [l, u] (B, in)
    /// from the bounds (B, out) at the output (Gowal et al. 2019):
    /// each layer's input interval is that of interval arithmetic.
    std::pair<Tensor, Tensor> backprop_interval_batch(const Tensor &l, const Tensor &u,
                                                      const Tensor &gl, const Tensor &gu) const;
    /// The same with the gradients in the weights:
    /// dW = (gu + gl) mu^T + (gu - gl) r^T .* sign(W), db = sum (gu + gl) of the layer's input
    /// interval).
    std::pair<Tensor, Tensor> backprop_interval_batch(const Tensor &l, const Tensor &u,
                                                      const Tensor &gl, const Tensor &gu,
                                                      WeightGradients &weights) const;

    /// The propagation of bounds as a function: the bounds (one per layer; those of a layer without
    /// an activation are never read) after the bounds of layer i's activation input went through
    /// the layers up to the next activation, whose bounds are set or intersected.
    std::vector<NnBounds> propagate_bounds(std::vector<NnBounds> bounds, int64_t i) const;

    /// The order of the input neurons (0-based, a pixel is y * W + x): "in-order", "snake" or
    /// "sensitivity" (the least mean absolute Jacobian at x first); input_size is (C, H, W).
    std::vector<int64_t> input_neuron_order(const std::string &method, const Tensor &x,
                                            const std::vector<int64_t> &input_size = {}) const;

    /// The same function with the linear layers merged, so that every activation follows one
    /// linear layer; a chain of dense layers or convolutions.
    NeuralNetwork normal_form() const;

    /// The reduced network of the normal form: neurons whose output range lies within a
    /// bucket's tolerance are merged away, their range added to the next layer as an interval;
    /// the set X through the reduced network is in the result (a chain of ReLU, sigmoid, tanh).
    ReducedNetwork compute_reduced_network(const sets::Zonotope &X,
                                           const ReduceOptions &options = {}) const;

    /// The FGSM attack: the points x (B, in) moved by epsilon along the sign of the
    /// gradient of the loss whose derivative at the output is softmax(y) - t (t (B, out)). A mask
    /// (in) of 0 and 1 keeps the features with 0 in place; without one all of them move.
    Tensor compute_fgsm_attack(const Tensor &x, const Tensor &t, double epsilon,
                               const Tensor &mask = Tensor()) const;

    /// A minimal abductive explanation of the point x (in) of class label within
    /// the noise radius epsilon, as the features that can be freed (Bassan et al., ICML 2025).
    /// The network needs to be a chain of dense layers or convolutions (normal_form).
    Explanation explain(const Tensor &x, int64_t label, double epsilon,
                        const ExplainOptions &options = {}) const;


    // The weights ------------------------------------------------------------------------------

    /// The network with the weights of the dense layers `which` (empty: all) drawn again, and
    /// their biases 0: "glorot" uniform in +-1 / sqrt(inputs), "shi" normal
    /// with the standard deviation sqrt(2 pi) / inputs. Other layers keep their weights.
    NeuralNetwork init_weights(const std::string &method = "glorot", uint64_t seed = 1,
                               const std::vector<int64_t> &which = {}) const;

    /// The network with every weight in the dtype, on the device (empty: where it is).
    /// The copy of a network is the copy constructor.
    NeuralNetwork to(DType dtype, const std::string &device = "") const;

    /// The orders of the refinable layers' neurons; orders are indexed by
    /// layer as NnOptions::orders, and without them every order is 1 (resetApproxOrder).
    std::vector<std::vector<int>>
    order_pattern(const std::vector<std::vector<int>> &orders = {}) const;

    /// The layers that refine can raise: those with an activation other than the identity, as
    /// indices into layers().
    std::vector<int64_t> refinable_layers() const;

    /// The approximation errors of the activations when X goes through the network: per layer,
    /// the radius of each neuron (empty for a layer that is not refinable).
    std::vector<std::vector<double>> approx_errors(const sets::PolyZonotope &X,
                                                   const NnOptions &options = {}) const;

    /// The orders after one step of refine: orders as NnOptions::orders, heuristic the values per
    /// layer and neuron (approx_errors); the result has one entry per neuron of every layer.
    std::vector<std::vector<int>> refine(const std::vector<std::vector<int>> &orders,
                                         const std::vector<std::vector<double>> &heuristic,
                                         const RefineOptions &options = {}) const;

    /// The Jacobian (out, in) of the network at the point x (in), by the chain rule; the mean of
    /// its absolute values over the outputs is the sensitivity of each input.
    Tensor sensitivity(const Tensor &x) const;

    /// Verifies a VNN-COMP property within timeout seconds: "sat" with a counterexample
    /// that confirm accepts (unset: the float64 output check), "unsat" or "unknown" (verify.h).
    NnVerifyResult verify(const NnProperty &property, double timeout,
                          const NnVerifyOptions &options = {}, const ConfirmFn &confirm = {}) const;

  private:
    std::vector<Layer> layers_;
    std::vector<Activation> activations_;
};


// The reduced network -----------------------------------------------------------------------------

/// The result of compute_reduced_network: the merged layers, each layer's error interval
/// d = center +- radius (added after its affine map), the neurons
/// merged per layer (1), the rate of neurons that stay, and the set X through the reduced network.
struct ReducedNetwork {
    /// The network.
    NeuralNetwork net;
    /// The centers of the offsets of the layers.
    std::vector<Tensor> offset_center;
    /// The radii of the offsets of the layers.
    std::vector<Tensor> offset_radius;
    /// The merged layers.
    std::vector<Tensor> merged;
    /// The rate of the reduction of the generators.
    std::vector<double> reduction_rate;
    /// The output set.
    sets::Zonotope output;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
