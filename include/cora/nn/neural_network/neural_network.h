// neural_network - a feed-forward network of affine layers and activations, on points and sets
//
//           N(x) = h_K  with  h_0 = x,  h_k = a_k(W_k h_(k-1) + b_k)  for k = 1, ..., K
//
// The network is the list of its layers as the user writes it (layer.h): linear layers (Linear,
// Conv2d, ...), activations (ReLU, Sigmoid, ...) and layers of several steps (Softmax, Composite);
// it keeps the list (layers) and evaluates its pairs (W_k, a_k) above (pairs). A set that goes
// through the network comes out as a zonotope (or polynomial zonotope) that contains the outputs of
// all its points: an affine layer maps it exactly, and an activation is enclosed neuron by neuron
// by one line and an error (poly_method "singh", order 1: the tightest parallelogram of a ReLU,
// [Singh et al., NeurIPS 2018, Thm. 3.1 and 3.2] for sigmoid and tanh; for x^2 the secant slope
// l + u). On a polynomial zonotope the factors stay, evaluate_with_input returns the pairs (x,
// N(x)), and a neuron may have an order k (NnOptions::orders), raised by refine. For points and
// verify, a layer may be a convolution or a gather (linear_map.cpp) and form a graph (a ResNet's
// residuals).
//
// Syntax:
//           NeuralNetwork nn(layers);
//           NeuralNetwork nn = NeuralNetwork::random(options);
//           Tensor y = nn.evaluate(x);
//           Zonotope Y = nn.evaluate(X);
//           PolyZonotope XY = nn.evaluate_with_input(PolyZonotope(X));
//
// Inputs:
//           layers - the layers, first to last: linear layers, activations and layers of several
//             steps (layer.h); (W, b) is Linear(W, b)
//           options - the sizes of a random network, see RandomOptions
//           x - points (N, in)
//           X - the input set, a zonotope or a polynomial zonotope of dimension in
//
// Outputs:
//           nn - the network of the layers
//           y - the outputs at the points (N, out)
//           Y - a zonotope that contains the outputs of every point of X
//           XY - a polynomial zonotope of the pairs (x, N(x)) for x in X
//
// See also: cora/nn/layer/layer.h, cora/sets/zonotope/zonotope.h
//
// References:
//    [1] T. Ladner, M. Althoff. "Automatic abstraction refinement in neural network verification
//        using sensitivity analysis", HSCC 2023.
//    [2] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/neuralNetwork.m
// CORA: nn/@neuralNetwork/refine.m
// CORA: nn/@neuralNetwork/getRefinableLayers.m
// CORA: nn/@neuralNetwork/getNumNeurons.m
// CORA: nn/@neuralNetwork/getNumParams.m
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

#include "cora/global/display.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/options/explain_options.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/options/random_options.h"
#include "cora/nn/neural_network/options/reduce_options.h"
#include "cora/nn/neural_network/options/refine_options.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "cora/nn/neural_network/verify.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {
struct ReducedNetwork;

/// A feed-forward network of affine layers and activations, on points and sets.
class NeuralNetwork {
  private:
    // Data ----------------------------------------------------------------------------------------

    std::vector<AnyLayer> layers_; ///< the layers as the user gave them, first to last
    Block pairs_;                  ///< the pairs (linear map, activation) that the algorithms read

  public:
    // Construction --------------------------------------------------------------------------------

    /// The network of the layers, first to last: linear layers, activations and layers of several
    /// steps; an activation takes its size from the layer before, at the start from its argument.
    explicit NeuralNetwork(const std::vector<AnyLayer> &layers);

    /// The network of its pairs, as the library's algorithms build one: the activation of every
    /// linear map (one each, the last one included); each map's inputs match the outputs of its
    /// source and residuals. Its layers() are the maps and the activations in turn.
    NeuralNetwork(detail::Pairs pairs, std::vector<Layer> layers,
                  std::vector<Activation> activations);

    /// A random dense network: layers of random affine maps (entries in [-1, 1)), each followed by
    /// the activation.
    static NeuralNetwork random(const RandomOptions &options = {});


    // Basic ---------------------------------------------------------------------------------------

    /// The layers, first to last, as given to the constructor.
    const std::vector<AnyLayer> &layers() const { return layers_; }

    /// The pairs (linear map, activation) that the algorithms evaluate (AnyLayer::pairs); the
    /// indices of source, num_neurons, NnOptions::orders and refinable_layers count them.
    const Block &pairs() const { return pairs_; }

    /// The number of inputs.
    int64_t input_dim() const { return pairs_.layers.front().inputs(); }

    /// The shape of the inputs: (channels, height, width) if the first layer is a convolution, else
    /// (n). Points and sets are vectors of the entries in C order.
    std::vector<int64_t> input_shape() const { return pairs_.layers.front().shape(false); }

    /// The number of outputs.
    int64_t output_dim() const { return pairs_.layers.back().outputs(); }

    /// Whether every linear map is a matrix (the set operations other than verify need that).
    bool is_dense() const;

    /// Whether every pair reads the pair before only (the set operations other than verify and
    /// the points need that).
    bool is_chain() const;

    /// The output pair k reads: the index of a pair, -1 for the network's input.
    int64_t source(std::size_t k) const;

    /// The number of neurons in front of each pair and after the last, (pairs + 1) entries.
    std::vector<int64_t> num_neurons() const;

    /// The learnable parameters of a dense network: the entries of all W and b.
    int64_t num_params() const;

    /// The block that operator<< prints: the sizes, the input, the layers as a table (at most
    /// options.max_rows rows, a composite's paths nested), the output.
    std::string display(const DisplayOptions &options = display_options()) const;

    /// The graph drawn in the terminal: a node per line, a composite's paths side by side into its
    /// merge; one line naming the Mermaid and DOT forms (print) if wider than options.width or not
    /// a chain of paths.
    std::string graph(const DisplayOptions &options = display_options()) const;

    /// The network as data: the input, the layers as given (number, class, name, shapes, place in
    /// a composite), the output, the parameters and the edges, for display, graph, JSON and print.
    Record record() const;

    /// The network with every weight in the dtype, on the device (empty: where it is), its layers
    /// as given. The copy of a network is the copy constructor.
    NeuralNetwork to(DType dtype, const std::string &device = "") const;


    // Evaluation ----------------------------------------------------------------------------------

    /// The outputs at the points, the rows of x (N, in): (N, out).
    Tensor evaluate(const Tensor &x) const;

    /// The Jacobian (out, in) of the network at the point x (in), by the chain rule; the mean of
    /// its absolute values over the outputs is the sensitivity of each input.
    Tensor sensitivity(const Tensor &x) const;


    // Enclosure -----------------------------------------------------------------------------------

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

    /// A batch of zonotopes through the network, an activation by its line: the sets (B, n) and (B,
    /// q, n), a graph or a chain, any layer.
    ZonotopeBatch evaluate_zonotope_batch(const Tensor &c, const Tensor &G,
                                          const ZonotopeBatchOptions &options = {}) const;

    /// A constrained zonotope that contains the outputs of every point of X: a chain of identity
    /// and ReLU layers, an unstable ReLU a new factor.
    sets::ConZonotope evaluate_con_zonotope(const sets::ConZonotope &X,
                                            const NnOptions &options = {}) const;

    /// The interval [yl, yu] (B, out) of the outputs over the interval [l, u] (B, in) by interval
    /// arithmetic (Gowal et al. 2019): a layer's midpoint through W, its radius through |W|.
    /// Differentiable on the torch backend, in the weights too.
    std::pair<Tensor, Tensor> evaluate_interval_batch(const Tensor &l, const Tensor &u) const;

    /// The outputs on Taylor models, one per input: per neuron the
    /// polynomial of poly_method and orders over its bounds, the error as the remainder. A chain.
    std::vector<sets::Taylm> evaluate_taylm(const std::vector<sets::Taylm> &x,
                                            const NnOptions &options = {}) const;

    /// The propagation of bounds as a function: the bounds (one per pair; those of a pair without
    /// an activation are never read) after the bounds of pair i's activation input went through
    /// the pairs up to the next activation, whose bounds are set or intersected.
    std::vector<NnBounds> propagate_bounds(std::vector<NnBounds> bounds, int64_t i) const;

    /// The generator reduction of a batch: of the batch's generators keep the max_gens - n first of
    /// the ascending lengths, the others become the box
    /// diag(sum |g|); (B, max_gens, n). A batch with at most max_gens - n generators is kept.
    static ZonotopeBatch reduce_generators(const ZonotopeBatch &Z, int64_t max_gens);

    /// The regions of [-inf, inf] with a polynomial of the order each (the regression fit of the
    /// activation layer, e.g. Sigmoid()) whose error is below tol, from (p_start, d_start) below
    /// l_max to (p_end, d_end) above u_max; public for users, no algorithm here calls it.
    static std::vector<RegionPoly>
    find_region_polys(const AnyLayer &layer, double tol, int order, double l_max, double u_max,
                      const std::vector<double> &p_start, double d_start,
                      const std::vector<double> &p_end, double d_end);


    // Training ------------------------------------------------------------------------------------

    /// The gradient of the loss at the input (B, in) for the loss's gradient grad_out (B, out) at
    /// the output of the network at the points x (B, in); the weights are not
    /// updated. A chain of any layers but a product.
    Tensor backprop(const Tensor &x, const Tensor &grad_out) const;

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

    /// The network with the weights of the dense pairs `which` (empty: all) drawn again, and
    /// their biases 0: "glorot" uniform in +-1 / sqrt(inputs), "shi" normal with the standard
    /// deviation sqrt(2 pi) / inputs. Other pairs keep their weights.
    NeuralNetwork init_weights(const std::string &method = "glorot", uint64_t seed = 1,
                               const std::vector<int64_t> &which = {}) const;


    // Refinement ----------------------------------------------------------------------------------

    /// The approximation errors of the activations when X goes through the network: per pair,
    /// the radius of each neuron (empty for a pair that is not refinable).
    std::vector<std::vector<double>> approx_errors(const sets::PolyZonotope &X,
                                                   const NnOptions &options = {}) const;

    /// The orders of the refinable pairs' neurons; orders are indexed by
    /// pair as NnOptions::orders, and without them every order is 1 (resetApproxOrder).
    std::vector<std::vector<int>>
    order_pattern(const std::vector<std::vector<int>> &orders = {}) const;

    /// The pairs that refine can raise: those with an activation other than the identity, as
    /// indices into pairs().
    std::vector<int64_t> refinable_layers() const;

    /// The orders after one step of refine: orders as NnOptions::orders, heuristic the values per
    /// pair and neuron (approx_errors); the result has one entry per neuron of every pair.
    std::vector<std::vector<int>> refine(const std::vector<std::vector<int>> &orders,
                                         const std::vector<std::vector<double>> &heuristic,
                                         const RefineOptions &options = {}) const;


    // Reduction and explanation -------------------------------------------------------------------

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


    // Verification --------------------------------------------------------------------------------

    /// Verifies a VNN-COMP property within timeout seconds: "sat" with a counterexample that
    /// confirm accepts (unset: a point of [lo, hi] by its float64 output), "unsat" or "unknown"
    /// (verify.h).
    NnVerifyResult verify(const NnProperty &property, double timeout,
                          const NnVerifyOptions &options = {}, const ConfirmFn &confirm = {}) const;
};

/// Prints the block of the network (display), plain off a terminal.
std::ostream &operator<<(std::ostream &out, const NeuralNetwork &nn);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
