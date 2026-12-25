// neural_network - the oracle's layers and networks on a zonotope (CORALean)
//
// Syntax:
//           lean::Zonotope Y = lean::evaluate_network({lean::NnLayer::linear(W, b),
//                                                     lean::NnLayer::relu()}, X, "singh");
//           lean::Zonotope Y = lean::evaluate_graph({{W1, b1}, {W2, b2, -2, {{-1}}}}, X);
//
// Meaning:
//           nnLayer.evaluateZonotope and neuralNetwork.evaluate: the layers of CORALean in order
//           on the zonotope, each activation by its relaxation at poly_method "singh" (CORA's
//           line) or "curvature" (CORALean's tighter sigmoid and tanh); the layer "poly" (the
//           fit of order k given) on a polynomial zonotope by nnLayer.evaluatePolyZonotope;
//           nnLayer.relaxation, the line of an activation over intervals; nn_evaluate_taylm the
//           layers on Taylor models (neuralNetwork.evaluateTaylm); neuralNetwork.evaluateGraph:
//           a graph network (sources, residuals) in the order of CORA.cpp's ZonoNet::forward,
//           the radii of the interval center as the error interval; the forms (merge buckets, group
//           sort, generator reduction, normal form) and the passes of a ReLU chain (propagate
//           bounds, the gradients at an interval and at a point, the sensitivity); batch gradients,
//           FGSM, the input order, the structure, the weights, the orders, the system, explain,
//           the reduced network, the constrained zonotope and a ReLU's region polynomials
//
// See also: lean/request.h, cora/nn/neural_network/neural_network.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       12-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/taylm.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/sets/zonotope/zonotope.h"

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// verify's types (cora/nn/neural_network/verify.h), by reference only
namespace cora::nn {
struct HeuristicInputs;
struct NnProperty;
struct NnVerifyOptions;
} // namespace cora::nn

namespace cora::lean {
// Layers and their lines --------------------------------------------------------------------------

/// One layer of the oracle: a kind and its weights.
struct NnLayer {
    /// The kind: "linear", "relu", "leakyRelu", "sigmoid", "tanh", "sign", "floor", "square",
    /// "poly", "conv", "convTranspose", or a line's (NnLayer::line).
    std::string kind;
    /// The weights W: of a linear layer; of a poly layer the coefficients (n, k + 1, lowest first).
    cora::Tensor W;
    /// The bias b: of a linear layer; of a poly layer the errors.
    cora::Tensor b;
    /// The slope of a leakyRelu layer.
    double alpha = 0.01;
    /// The depth of the exponential's reduction of a sigmoid or tanh layer.
    int k = 3;
    /// The geometry of a conv layer: kshape, input, stride, dilation, pads and groups; of a
    /// convTranspose layer with `output` for `input`.
    Json geometry;
    /// The activations that evaluate_taylm uses: none, one, or one per neuron.
    std::vector<int> order;

    /// A linear layer W x + b.
    static NnLayer linear(const cora::Tensor &W, const cora::Tensor &b);

    /// A ReLU layer.
    static NnLayer relu();

    /// A leaky ReLU layer with the slope alpha.
    static NnLayer leaky_relu(double alpha);

    /// A sigmoid layer.
    static NnLayer sigmoid();

    /// A tanh layer.
    static NnLayer tanh();

    /// A sign layer.
    static NnLayer sign();

    /// A floor layer.
    static NnLayer floor();

    /// A square layer.
    static NnLayer square();
    /// ONNX's Conv of the input (C, H, W): the kernel (out, C / groups, kh, kw), one bias per
    /// output (CORA.cpp's Layer::conv2d).
    static NnLayer conv(const cora::Tensor &kernel, const cora::Tensor &bias,
                        const std::vector<int64_t> &input, const nn::Conv2dOptions &spec);

    /// The transpose of that Conv: from its outputs to `output` (C, H, W), its input image, one
    /// bias per entry of it (CORA.cpp's ConvTranspose2d; an output padding only enlarges `output`).
    static NnLayer conv_transpose(const cora::Tensor &kernel, const cora::Tensor &bias,
                                  const std::vector<int64_t> &output,
                                  const nn::Conv2dOptions &spec);

    /// A polynomial layer with the coefficients coeffs and the dimensions d.
    static NnLayer poly(const cora::Tensor &coeffs, const cora::Tensor &d);
    /// CORA.cpp's activation with a line of its own, the relaxation of nnLayer.relaxation at every
    /// neuron's interval: "exp", "reciprocal", "cube", "inverse", "softplus", "root" or "invSqrt";
    /// the monotone lines take the regression slope at poly_method "regression", else Singh's.
    static NnLayer line(const std::string &kind);
    /// CORA.cpp's port's linear layers as it folds them (fields in `geometry`): scale .* x +
    /// offset; batch norm per channel of (C, H, W); the pool windows' means; the rows of W x + b
    /// over max(|W_i| 1 / lambda, 1).
    static NnLayer elementwise_affine(const cora::Tensor &scale, const cora::Tensor &offset);

    /// A batch normalization layer of a scale and an offset.
    static NnLayer batch_norm(const cora::Tensor &scale, const cora::Tensor &offset,
                              const cora::Tensor &mean, const cora::Tensor &var,
                              const std::vector<int64_t> &input, double epsilon);

    /// An average pooling layer of a pool size on an input.
    static NnLayer avg_pool(const std::array<int64_t, 2> &pool, const std::vector<int64_t> &input,
                            const std::array<int64_t, 2> &stride,
                            const std::array<int64_t, 4> &pads);

    /// A Lipschitz linear layer W x + b with the constant lambda.
    static NnLayer lip_linear(const cora::Tensor &W, const cora::Tensor &b, double lambda);
};


// Lines of the neurons ----------------------------------------------------------------------------

/// A line per neuron: slope x + offset +- error.
struct NnLine {
    /// The slope of the bound.
    Tensor slope;
    /// The offset of the bound.
    Tensor offset;
    /// The error of the bound.
    Tensor error;
};

/// nnLayer.relaxation: the line of `kind` ("sign", "square", "relu", "sin", "cos", an NnLayer::line
/// kind) over each interval [l_i, u_i] (columns); relu: alpha the crossing neurons' slopes;
/// softplus, root, invSqrt: method "regression" or "singh" (empty: the oracle's default).
NnLine relaxation(const std::string &kind, const cora::Tensor &l, const cora::Tensor &u,
                  const cora::Tensor &alpha = cora::Tensor(), const std::string &method = "");

/// nnLayer.productLine: the line of a_i b_i on the zonotope of center c (2 n, 1), generators G
/// (2 n, q) (a its first n rows), interval radii dr (2 n, 1; undefined: none): slope (2 n), offset,
/// error (n).
NnLine product_line(const cora::Tensor &c, const cora::Tensor &G,
                    const cora::Tensor &dr = cora::Tensor());

/// The planes of the pairs: a_i b_i is on one side of slope_a a_i + slope_b b_i + offset.
struct NnPlanes {
    /// The slopes in the first factors.
    Tensor slope_a;
    /// The slopes in the second factors.
    Tensor slope_b;
    /// The offsets.
    Tensor offset;
};

/// nnLayer.productPlanes: the planes above (`up`) or below a_i b_i on the zonotope of product_line
/// at the bounds [l, u] (2 n, 1), mixed with McCormick's by mix and side (n, 1).
NnPlanes product_planes(const cora::Tensor &c, const cora::Tensor &G, const cora::Tensor &dr,
                        const cora::Tensor &l, const cora::Tensor &u, const cora::Tensor &mix,
                        const cora::Tensor &side, bool up);

/// nnLayer.productBackward: the rows Lambda (R, 2 n) on the outputs of the products, a constant of
/// zero, through the planes of product_planes (mix, side (R, n)) or, without mix, through the line
/// of product_line: the rows (R, 2 n) on the operands and the constants (R, 1).
std::pair<Tensor, Tensor> product_backward(const cora::Tensor &c, const cora::Tensor &G,
                                           const cora::Tensor &dr, const cora::Tensor &l,
                                           const cora::Tensor &u, const cora::Tensor &Lambda,
                                           const cora::Tensor &mix = cora::Tensor(),
                                           const cora::Tensor &side = cora::Tensor());

/// The lines above 1 / s_i, s = W exp(d) + b: offset_i - scale_i sum_t W_it e_t d_t.
struct NnSoftmaxLine {
    /// Whether the line of each row exists.
    std::vector<bool> exists;
    /// The offset of each row.
    Tensor offset;
    /// The scale of each row's slopes.
    Tensor scale;
    /// The exponentials at the middle of the arguments' bounds.
    Tensor e;
};

/// nnLayer.softmaxUpperLine: the sums in [l, u] (m, 1), their arguments in [ld, ud] (n, 1);
/// W (m, n) and b (m, 1) are not negative.
NnSoftmaxLine softmax_upper_line(const cora::Tensor &W, const cora::Tensor &b,
                                 const cora::Tensor &l, const cora::Tensor &u,
                                 const cora::Tensor &ld, const cora::Tensor &ud);

/// nnLayer.polyError: the fits coeffs (n, k + 1), the constant first, of relu, sigmoid or tanh over
/// [l, u] (columns): the coefficients with the constant moved, and d (n, 1), over `cells` cells.
std::pair<Tensor, Tensor> poly_error(const std::string &activation, const cora::Tensor &coeffs,
                                     const cora::Tensor &l, const cora::Tensor &u, int64_t cells);

/// nnLayer.softmaxSumBounds: the interval (inf, sup) of W exp(d) + b for l <= d <= u (columns).
std::pair<Tensor, Tensor> softmax_sum_bounds(const cora::Tensor &W, const cora::Tensor &b,
                                             const cora::Tensor &l, const cora::Tensor &u);

/// A layer of neuralNetwork.backwardBound: an affine map, or a ReLU with the interval [l, u] of its
/// inputs and optionally the slopes alpha of its crossing neurons.
struct CrownLayer {
    /// The kind of the layer: "linear" or "relu".
    std::string kind;
    /// The weights W of the layer.
    cora::Tensor W;
    /// The bias b of the layer.
    cora::Tensor b;
    /// The lower bounds l of the input of the layer.
    cora::Tensor l;
    /// The upper bounds u of the input of the layer.
    cora::Tensor u;
    /// The slopes alpha of the lower bound.
    cora::Tensor alpha;

    /// A linear layer of the CROWN bound.
    static CrownLayer linear(const cora::Tensor &W, const cora::Tensor &b);

    /// A ReLU layer of the CROWN bound, from the bounds l and u of its input.
    static CrownLayer relu(const cora::Tensor &l, const cora::Tensor &u,
                           const cora::Tensor &alpha = cora::Tensor());
};
/// neuralNetwork.backwardBound: CROWN's lower bound (q, 1) of every row of C (q, m) on the outputs
/// over the interval |x' - x| <= r (columns), CORA.cpp's priv_backward_lower.
Tensor backward_bound(const std::vector<CrownLayer> &layers, const cora::Tensor &x,
                      const cora::Tensor &r, const cora::Tensor &C);


// Networks on sets and Taylor models --------------------------------------------------------------

/// The layers as the wire's list, and in `dtype` the scalar type of their weights.
Json layers_json(const std::vector<NnLayer> &layers, std::string &dtype);

/// The layer on the zonotope; regression_error ("bracket" or "extremum", empty: the oracle's
/// default) applies to poly_method "regression" only.
Zonotope evaluate_layer(const NnLayer &layer, const Zonotope &Z,
                        const std::string &poly_method = "singh",
                        const std::string &regression_error = "");

/// The layers in order on the zonotope.
Zonotope evaluate_network(const std::vector<NnLayer> &layers, const Zonotope &Z,
                          const std::string &poly_method = "singh",
                          const std::string &regression_error = "");

/// The layer "poly" on the polynomial zonotope: each neuron's fit by the powers of its row, the
/// equal exponents added, the errors as independent generators.
PolyZonotope evaluate_layer(const NnLayer &layer, const PolyZonotope &P);

/// The range [l, u], (n, 1) each, of the inputs of an activation layer on the polynomial zonotope:
/// a generator of only even exponents is in [0, 1] times its value.
std::pair<cora::Tensor, cora::Tensor> input_range(const PolyZonotope &P);

/// The exact parts of a polynomial zonotope: the center, the dependent and independent generators.
struct NnPolyResult {
    /// The center c of the zonotope.
    cora::Tensor c;
    /// The generators G of the zonotope.
    cora::Tensor G;
    /// The independent generators GI of the zonotope.
    cora::Tensor GI;
};

/// The layers in order on the polynomial zonotope (c, G, GI) of the identity exponents, with the
/// error of each activation in the box ("box") or in independent generators ("GI").
NnPolyResult evaluate_network_poly(const std::vector<NnLayer> &layers, const cora::Tensor &c,
                                   const cora::Tensor &G, const cora::Tensor &GI,
                                   const std::string &poly_method, const std::string &error_form,
                                   const std::string &regression_error = "");

/// neuralNetwork.evaluateTaylm: the layers in order on one Taylor model per input (all over the
/// same variables), each activation per neuron by its fit of the layer's order; one model per
/// output. Order 1 of every activation at singh or regression, order 2 of relu at singh.
std::vector<Taylm> nn_evaluate_taylm(const std::vector<NnLayer> &layers,
                                     const std::vector<Taylm> &x,
                                     const std::string &poly_method = "singh",
                                     const std::string &regression_error = "");

/// A residual of a graph layer: the output of layer `source` (-1: the input) through R (undefined:
/// the identity).
struct NnGraphResidual {
    /// The layer that the residual connection reads from.
    int64_t source = -1;

    /// The matrix R that the residual is multiplied by.
    cora::Tensor R = {};
};

/// A graph layer: W times the output `source` (-1: the input, kPrevious: the one before), plus b
/// and the residuals, then the activation; its errors as generators ("all") or in the error
/// interval. activation: "identity", "relu", "sign", "square" or "product" (of the halves).
struct NnGraphLayer {
    /// The source that stands for the previous layer.
    static constexpr int64_t kPrevious = -2;
    /// The weights W of the layer.
    cora::Tensor W;
    /// The bias b of the layer.
    cora::Tensor b;
    /// The layer that the input comes from.
    int64_t source = kPrevious;

    /// The residual connections that are added to the input.
    std::vector<NnGraphResidual> residuals = {};
    /// The activation of the layer.
    std::string activation = "identity";
    /// The slots of the generators that the layer touches.
    std::string slots = "all";
};

/// The graph network on the zonotope (neuralNetwork.evaluateGraph): the last layer's output, the
/// radii of its interval center in the error interval.
Zonotope evaluate_graph(const std::vector<NnGraphLayer> &layers, const Zonotope &Z);

/// The graph network at the point x (n) as an interval, one point at nearest
/// (neuralNetwork.evaluatePoint); the layers' slots are not read.
Interval evaluate_point(const std::vector<NnGraphLayer> &layers, const cora::Tensor &x);

/// neuralNetwork.rootCheck: whether one zonotope of the box [lo, hi] (n, 1) excludes every polytope
/// A_p y <= b_p of K rows (A (P K, m), b (P K, 1)) by a row above `margin`.
bool root_check(const std::vector<NnGraphLayer> &layers, const cora::Tensor &lo,
                const cora::Tensor &hi, const cora::Tensor &A, const cora::Tensor &b, int64_t K,
                double margin);

/// neuralNetwork.isCounterexample: whether the point x (n) lies in the box [lo, hi] (C, n) of a
/// case and its output in a polytope A_p y <= b_p of K rows (A (P K, m), b (P K, 1)) of that case.
bool is_counterexample(const std::vector<NnGraphLayer> &layers, const cora::Tensor &x,
                       const cora::Tensor &lo, const cora::Tensor &hi, const cora::Tensor &A,
                       const cora::Tensor &b, int64_t K, const std::vector<int64_t> &cases);

/// The answer of one step of verify: "sat" with a point x (n), "unsat" or "unknown".
struct NnAnswer {
    /// The answer.
    std::string status = "unknown";
    /// The point of "sat".
    cora::Tensor x = {};
};

/// One step of verify: its answer, or the answers of the chunks of cases that it goes through.
struct NnStep {
    /// The answer of a step without chunks.
    NnAnswer answer;
    /// The cases of every chunk and its answer.
    std::vector<std::pair<std::vector<int64_t>, NnAnswer>> chunks = {};
    /// Whether the step goes through chunks, also through none.
    bool chunked = false;
};

/// neuralNetwork.combineVerdicts: verify's verdict from the answers of its steps in their order,
/// for "sat" with the point that was checked; the property as for is_counterexample.
NnAnswer combine_verdicts(const std::vector<NnGraphLayer> &layers, const std::vector<NnStep> &steps,
                          const cora::Tensor &lo, const cora::Tensor &hi, const cora::Tensor &A,
                          const cora::Tensor &b, int64_t K, const std::vector<int64_t> &cases);

/// The boxes and the chunks that verify takes for the cases of a property.
struct NnCases {
    /// The boxes of the bounds (C, n): each end with its nearest binary32 number.
    Tensor lo, hi;
    /// The boxes of the search (C, n): the binary32 numbers of the boxes.
    Tensor search_lo, search_hi;
    /// The cases of each chunk.
    std::vector<std::vector<int64_t>> chunks;
};

/// neuralNetwork.verifyCases: the boxes [lo, hi] (C, n), `cases` the case of each polytope of K
/// rows, at most max_rows rows a chunk.
NnCases verify_cases(const cora::Tensor &lo, const cora::Tensor &hi, int64_t K,
                     const std::vector<int64_t> &cases, int64_t max_rows);


// The forms and passes ----------------------------------------------------------------------------

/// nnLayer.mergeBuckets: the finite limits of the activation "relu", "sigmoid" or "tanh".
Tensor merge_buckets(const std::string &kind);

/// nnLayer.groupSort: the point x (n) with each group of `group` consecutive entries ascending.
Tensor group_sort(const cora::Tensor &x, int64_t group);

/// nnLayer.generatorReduction: the max_gens - n shortest generators by |g|_1 kept (ties by index),
/// the others summed into a box.
Zonotope generator_reduction(const Zonotope &Z, int64_t max_gens);

/// A layer of the oracle's normal form: W and b as intervals, and the name of its activation.
struct NnDense {
    /// The interval weights W of the layer.
    Interval W;
    /// The interval bias b of the layer.
    Interval b;
    /// The activation of the layer.
    std::string activation;
};

/// neuralNetwork.normalForm of a chain of dense layers: the linear layers up to each activation
/// fused, W_k W and W_k b + b_k (activations "relu", "sigmoid", "tanh", "identity" at the end).
std::vector<NnDense> normal_form(const nn::NeuralNetwork &nn);

/// The passes below take a chain of dense layers with ReLU or identity activations. The bounds of
/// propagateBounds are those of each layer's outputs ((n), undefined: none), as NeuralNetwork's.
std::vector<nn::NnBounds> propagate_bounds(const nn::NeuralNetwork &nn,
                                           const std::vector<nn::NnBounds> &bounds, int64_t i);

/// neuralNetwork.backpropIntervalBatch: the intervals of the input gradient's lower and upper bound
/// over the interval [l, u] (in) from the bounds [gl, gu] (out) at the output.
std::pair<Interval, Interval> backprop_interval(const nn::NeuralNetwork &nn, const cora::Tensor &l,
                                                const cora::Tensor &u, const cora::Tensor &gl,
                                                const cora::Tensor &gu);

/// neuralNetwork.backprop: the input gradient at the point x (in) of the output gradient g (out).
Interval backprop(const nn::NeuralNetwork &nn, const cora::Tensor &x, const cora::Tensor &g);

/// neuralNetwork.sensitivity: the interval enclosure of the Jacobian (out, in) at the point x (in).
Interval sensitivity(const nn::NeuralNetwork &nn, const cora::Tensor &x);

// The zonotope batch's gradients and the structure ------------------------------------------------

/// The gradients at an input zonotope's center (n) and generators (n, h), and the slopes of each
/// layer's ReLU lines (undefined for an identity layer).
struct NnZonoGrad {
    /// The center of the gradient.
    Interval g_c;
    /// The generators of the gradient.
    Interval g_gen;
    /// The slopes of the activations.
    std::vector<cora::Tensor> slopes;
};

/// neuralNetwork.backpropZonotopeBatch of a ReLU chain with the lines held: the zonotope (c (n),
/// G (n, h)) forward, every error a generator, then grad_c (k) and grad_gen (k, q) backward.
NnZonoGrad backprop_zonotope_batch(const nn::NeuralNetwork &nn, const cora::Tensor &c,
                                   const cora::Tensor &G, const cora::Tensor &grad_c,
                                   const cora::Tensor &grad_gen);

/// nnLayer.backpropZonotopeBatch: a linear layer's W' grad_c and W' grad_gen (c, G unused), or a
/// ReLU's slopes at the bounds of its input set (c, G) times grad_c and G's columns of grad_gen.
NnZonoGrad backprop_zonotope_batch_layer(const NnLayer &layer, const cora::Tensor &c,
                                         const cora::Tensor &G, const cora::Tensor &grad_c,
                                         const cora::Tensor &grad_gen);

/// neuralNetwork.computeFGSMAttack of a ReLU chain: x (n) moved by epsilon along the sign of the
/// gradient of the loss whose derivative at the output is softmax(y) - t.
Interval compute_fgsm_attack(const nn::NeuralNetwork &nn, const cora::Tensor &x,
                             const cora::Tensor &t, double epsilon);

/// neuralNetwork.getInputNeuronOrder (0-based): "in-order", "snake" or "sensitivity" at x; the
/// input size is (C, H, W) or empty.
std::vector<int64_t> input_neuron_order(const nn::NeuralNetwork &nn, const std::string &method,
                                        const cora::Tensor &x,
                                        const std::vector<int64_t> &input_size = {});

/// neuralNetwork.getNumNeurons, getNumParams and getRefinableLayers of a dense chain.
std::vector<int64_t> num_neurons(const nn::NeuralNetwork &nn);

/// The number of parameters of a network.
int64_t num_params(const nn::NeuralNetwork &nn);

/// The layers of a network that can be refined.
std::vector<int64_t> refinable_layers(const nn::NeuralNetwork &nn);

/// neuralNetwork.getOrderPattern: the orders of the refinable layers' neurons from those given per
/// layer (none: all 1).
std::vector<std::vector<int64_t>> order_pattern(const nn::NeuralNetwork &nn,
                                                const std::vector<std::vector<int64_t>> &orders);

/// The generator count of a zonotope batch, and per layer the first error generator and the count
/// of them (both 0 for a layer without an activation).
struct ZonoBatchCount {
    /// The number of generators.
    int64_t num_gen = 0;
    /// The errors of the generators, as pairs of numbers.
    std::vector<std::pair<int64_t, int64_t>> errors;
};

/// neuralNetwork.prepareForZonoBatchEval: the generators of the input (inf: its width) and of each
/// activation layer's errors (at most num_approx_err; inf: all).
ZonoBatchCount prepare_zono_batch_eval(const nn::NeuralNetwork &nn, double num_init_gens,
                                       double num_approx_err);


// The weights and the orders ----------------------------------------------------------------------

/// neuralNetwork.castWeights: every W and b of the dense chain rounded to nearest in the dtype
/// (e.g. "ieee:binary32", CORA's single), one (W, b) per layer.
std::vector<std::pair<cora::Tensor, cora::Tensor>> cast_weights(const nn::NeuralNetwork &nn,
                                                                const std::string &dtype);

/// neuralNetwork.resetApproxOrder: the order 1 of every neuron of the refinable layers.
std::vector<std::vector<int64_t>> reset_approx_order(const nn::NeuralNetwork &nn);

/// neuralNetwork.refine: the orders of every layer after one step, from the orders given per
/// layer and the heuristic per layer (empty: none); type "all", "layer" or "neuron", kind
/// "approx_error", "layer_bias" or "all".
std::vector<std::vector<int64_t>> refine(const nn::NeuralNetwork &nn,
                                         const std::vector<std::vector<int64_t>> &orders,
                                         const std::vector<std::vector<double>> &heuristic,
                                         const std::string &type, const std::string &kind,
                                         int64_t max_order, double gamma);

/// The sizes (inputs, outputs, layers, hidden) and the weights (intervals) of generateRandom.
struct NnRandom {
    /// The sizes of the network's input and its layers.
    std::array<int64_t, 4> sizes{};
    /// The bounds of the layers.
    std::vector<std::pair<Interval, Interval>> layers;
};

/// neuralNetwork.generateRandom on CORA.cpp's units: the sizes given (0: drawn from size_draws in
/// that order) and per layer the units of W (m, n) and b (m).
NnRandom generate_random(const std::array<int64_t, 4> &sizes, const std::vector<double> &size_draws,
                         const std::vector<std::pair<cora::Tensor, cora::Tensor>> &draws);

/// neuralNetwork.initWeights on CORA.cpp's draws: the new W (an interval) of every layer in which
/// (all if empty), none for a layer kept; per layer drawn again the units (glorot m n) or, with
/// normals, shi's m n standard normals, which the oracle only scales.
std::vector<std::optional<Interval>> init_weights(const nn::NeuralNetwork &nn,
                                                  const std::string &method,
                                                  const std::vector<int64_t> &which,
                                                  const std::vector<cora::Tensor> &draws,
                                                  bool normals = false);


// The explanation and the reduction ---------------------------------------------------------------

/// neuralNetwork.explain, CORA's method standard: the features (0-based) freed in the order.
std::vector<int64_t> explain(const nn::NeuralNetwork &nn, const cora::Tensor &x, int64_t label,
                             double epsilon, const std::vector<int64_t> &feat_order,
                             const std::vector<int64_t> &input_size = {},
                             double output_threshold = 0.0);

/// The reduced network of computeReducedNetwork: layers, error intervals (center, radius; none
/// for a layer without), merged neurons (none for the last), rates, the output set.
struct NnReduced {
    /// The weights and biases of the layers.
    std::vector<std::pair<cora::Tensor, cora::Tensor>> layers;
    /// The weights and biases of the layers that are merged, if any.
    std::vector<std::optional<std::pair<cora::Tensor, cora::Tensor>>> d;
    /// The groups of layers that are merged.
    std::vector<std::vector<int64_t>> merged;
    /// The rate of the bound.
    cora::Tensor rate;
    /// The zonotope of the input.
    Zonotope Z;
};

/// neuralNetwork.computeReducedNetwork with static buckets on a ReLU chain: the set Z, the
/// tolerances and the rates (one value or one per layer; empty: the defaults, no rate).
NnReduced compute_reduced_network(const nn::NeuralNetwork &nn, const cora::sets::Zonotope &Z,
                                  const std::vector<double> &bucket_tol,
                                  const std::vector<double> &rate, int64_t min_searches = 10);

/// The constrained zonotope of evaluateConZonotope (empty: the empty set).
struct NnConZono {
    /// Whether the set is empty.
    bool empty = false;
    /// The center c of the set.
    cora::Tensor c;
    /// The generators G of the set.
    cora::Tensor G;
    /// The matrix A of the constraints.
    cora::Tensor A;
    /// The offset b of the constraints.
    cora::Tensor b;
};

/// neuralNetwork.evaluateConZonotope of a ReLU chain on the zonotope c + G x (no constraints).
NnConZono evaluate_con_zonotope(const nn::NeuralNetwork &nn, const cora::Tensor &c,
                                const cora::Tensor &G);

/// nnLayer.findRegionPolys of a ReLU (nearest only): the regions between the two outer ones, each
/// with its polynomial (highest power first) and radius, sorted by l; the radius over `cells`.
std::vector<nn::RegionPoly> find_region_polys(double tol, int64_t order, double l_max, double u_max,
                                              int64_t cells);


// The verification --------------------------------------------------------------------------------

/// One set of a batch of neuralNetwork.verifyZonotack: its center x and radius r (n), its case
/// and the lower bounds of the rows of the unsafe polytopes over its output zonotope (P K).
struct NnVerifySet {
    /// The center of the interval.
    cora::Tensor x;
    /// The radius of the interval.
    cora::Tensor r;
    /// The lower bounds of the rows, polytope by polytope.
    cora::Tensor lower;
    /// The case of the interval.
    int64_t box_case = 0;
    /// The rows' lower bounds (P K) after each step on the slopes in which the set was open.
    std::vector<cora::Tensor> alpha_lower;
};

/// The run of neuralNetwork.verifyZonotack: "sat", "unsat" or "unknown", the counterexample and
/// its output (sat), the batches in order and the counts (CORA.cpp's names of the stats).
struct NnVerifyRun {
    /// The verdict.
    std::string status;
    /// The counterexample of "sat" (a binary32 point) and its output.
    cora::Tensor x, y;
    /// The sets of each batch.
    std::vector<std::vector<NnVerifySet>> batches;
    /// iterations, intervals, check_verified, empty_children, point_children, refined_children,
    /// queue_peak and relu_rows (CORA's ReLU rows, counted only).
    std::map<std::string, double> counts;
};

/// neuralNetwork.verifyZonotack (nearest only): Float.SetBasedNet.verify, CORA.cpp's verify on a
/// ReLU chain with binary32 intervals. `choices`: CORA.cpp's splits and neurons with ReLU rows
/// (none: the oracle's input splits, no ReLU rows).
NnVerifyRun verify_zonotack(const nn::NeuralNetwork &nn, const nn::NnProperty &property,
                            const nn::NnVerifyOptions &options,
                            const nn::NnVerifyChoices *choices = nullptr);

/// The run of neuralNetwork.verifyCrownBab: the verdict, the counterexample and its output (sat),
/// the counts open_polytopes, nodes, verified_nodes (affine_verified, affine_nodes with
/// affine_bab) and the least root margin of a search.
struct NnCrownBabRun {
    /// The verdict.
    std::string status;
    /// The counterexample and its output.
    cora::Tensor x, y;
    /// The counts.
    std::map<std::string, double> counts;
    /// The least root margin of a search, if there was one.
    std::optional<double> root_margin;
    /// Per interval the bounds of the ReLU layers' inputs.
    std::vector<nn::NnLayerBounds> layer_bounds;
    /// The searches in their order (polytope -1: the roots of all open rows), of each only its case
    /// and polytope and the bounds of its root and nodes.
    std::vector<nn::NnVerifyGuide> searches;
};

/// The run of neuralNetwork.verifyReluBab: the verdict, the counts of open polytopes and nodes and
/// the bound of every node (a node before its children, the child at most zero first).
struct NnReluBabRun {
    /// The verdict.
    std::string status;
    /// The number of polytopes left open and of bounded nodes.
    double open_polytopes = 0, nodes = 0;
    /// The bound of each node, search by search.
    std::vector<double> bounds;
    /// Per interval the bounds of the ReLU layers' inputs.
    std::vector<nn::NnLayerBounds> layer_bounds;
    /// A search: the case of its interval, its polytope and the number of its nodes.
    struct Search {
        /// The case of the interval and the polytope.
        int64_t box_case = 0, polytope = 0;
        /// The number of bounded nodes.
        int64_t nodes = 0;
    };
    /// The searches in their order.
    std::vector<Search> searches;
};
/// neuralNetwork.verifyReluBab (nearest only): CORALean's Float.SetBasedNet.verifyReluBab,
/// CORA.cpp's verify at refinement_method "relu-bab" at the guides' order, slopes and multipliers.
NnReluBabRun verify_relu_bab(const nn::NeuralNetwork &nn, const nn::NnProperty &property,
                             const nn::NnVerifyOptions &options,
                             const std::vector<nn::NnReluBabGuide> &guides);

/// neuralNetwork.verifyCrownBab (nearest only): Float.SetBasedNet.verifyCrownBab, CORA.cpp's
/// "crown-bab" (with affine_bab) on a ReLU chain without CROWN's windows or the closing attack.
/// The steps in float32 only choose numbers: the oracle bounds the nodes at `guides`. `frontier`:
/// the open nodes of crown-bab at most (affine-bab's limit is relu_bab_frontier_bytes).
NnCrownBabRun verify_crown_bab(const nn::NeuralNetwork &nn, const nn::NnProperty &property,
                               const nn::NnVerifyOptions &options,
                               const std::vector<nn::NnVerifyGuide> *guides = nullptr,
                               int64_t frontier = int64_t(1) << 30);

/// One descent of neuralNetwork.verifyPgd: per row its last point and best point (rows, n), its
/// best loss and whether it has one (false: CORA.cpp's infinity, the loss then 0).
struct NnPgdDescent {
    /// The last points and the best points.
    cora::Tensor x, best_x;
    /// The best losses.
    cora::Tensor best_loss;
    /// Whether a row has a best loss.
    std::vector<bool> best_set;
};

/// The run of neuralNetwork.verifyPgd: the counterexample and its output (if found), the counts,
/// every descent in order and the draws taken.
struct NnPgdRun {
    /// Whether the confirm check passed a point.
    bool found = false;
    /// The counterexample (a binary32 point) and its output.
    cora::Tensor x, y;
    /// The steps, the rows of the steps, the confirm checks and the draws taken.
    int64_t iterations = 0, evaluations = 0, candidates = 0, drawn = 0;
    /// The descents.
    std::vector<NnPgdDescent> descents;
};

// rounds, draws (a matrix each, in the attack's order), attack_batch: the deterministic mode
/// neuralNetwork.verifyPgd (nearest only): CORALean's Float.SetBasedNet.verifyPgd, CORA.cpp's
/// attack "pgd" ("fgsm" by its options) or "center" on a dense chain, binary32 intervals.
NnPgdRun verify_pgd(const nn::NeuralNetwork &nn, const nn::NnProperty &property,
                    const nn::NnVerifyOptions &options, const std::string &method, int64_t rounds,
                    int64_t attack_batch, const std::vector<cora::Tensor> &draws);

/// neuralNetwork.verifyHeuristic (nearest only): CORALean's Float.SetBasedNet.computeHeuristic on
/// one row (an undefined input is zero), the ids split before and the first id; the scores and
/// whether each neuron is a candidate (false: CORA's -inf, its score then 0).
std::pair<cora::Tensor, std::vector<bool>> verify_heuristic(const std::string &name,
                                                            const nn::HeuristicInputs &in,
                                                            const std::vector<int64_t> &splits,
                                                            int64_t first_id, bool only_unstable);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
