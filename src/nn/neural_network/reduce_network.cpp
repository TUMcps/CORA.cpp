// reduce_network - the reduced network: merge the neurons whose outputs settle
//
// The network in normal form is a chain of layers (W, b, activation). Going through the activations
// in order, the output range of every neuron (interval arithmetic from the set's interval) is
// compared with the buckets of the activation (its limits at -inf and inf for the static type, the
// neurons' centers for the dynamic one): the neurons whose range lies within the tolerance of the
// first bucket that holds it, in a bucket with at least two of them, are merged away. Their rows
// leave this layer, their columns the next, and their output ranges, mapped by the next matrix, are
// added to that layer as an interval d (the layer's approximation error). The set goes through the
// reduced layer with its error interval, so the output contains the outputs of the original
// network. With a target rate per layer the tolerance is searched by bisection; with input
// compression a ReLU of the identity reduces the (positive) input first. Raises
// Error::dimension_mismatch unless the set is a single zonotope of the input dimension,
// Error::not_supported for an activation other than ReLU, sigmoid, tanh, exp or softplus.
//
// Syntax:
//           reduce_network() - the reduction, e.g.
//           R = nn.compute_reduced_network(X);
//           R = nn.compute_reduced_network(X, options);
//
// Inputs:
//           nn - the network, in normal form: a chain of ReLU, sigmoid or tanh layers
//           X - the input set, a single zonotope of the network's input dimension
//           options - ReduceOptions: bucket type, tolerance, rate, compression, searches, seed
//
// Outputs:
//           R - the reduced network, the centers and radii of the error intervals of its layers,
//             the neurons merged per layer, the rates of the neurons that stay, and the output set
//
// See also: cora/nn/neural_network/neural_network.h, network_forms.cpp, region_polys.cpp
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/computeReducedNetwork.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/nn/neural_network/options/reduce_options.h"
#include "cora/nn/neural_network/reduced_network.h"
#include "cora/sets/zonotope/zonotope.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_merge_buckets.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kMaxSearches = 2000;
/// The default bucket width, and where the bisection of the tolerance ends (within_tol).
constexpr double kBucketWidth = 1e-2, kBisectionEnd = 1.0 / 1e10;


// The chain ---------------------------------------------------------------------------------------

/// The layers of the normal form with their error intervals (center, radius; undefined: none).
struct Chain {
    std::vector<Tensor> W, b, dc, dr, merged;
    std::vector<Activation> act;
    std::size_t size() const { return W.size(); }
};

/// An interval (lo, hi) of rows (n).
using Box = std::pair<Tensor, Tensor>;

Tensor aux_times(const Tensor &W, const Tensor &x) {
    return W.matmul(x.expand_dims(-1)).squeeze(-1);
}

/// The interval enclosure of a zonotope: c -+ sum |g|.
Box aux_box(const Zonotope &Z) {
    const Tensor reach = Z.generators().abs().sum(-2);
    return {Z.center() - reach, Z.center() + reach};
}

/// Interval arithmetic through layer j (IBP: the midpoint by W, the radius by |W|), plus d.
Box aux_affine_box(const Chain &c, std::size_t j, const Box &x) {
    const Tensor mid = (x.second + x.first) * 0.5, rad = (x.second - x.first) * 0.5;
    const Tensor mu = aux_times(c.W[j], mid) + c.b[j], r = aux_times(c.W[j].abs(), rad);
    Box out{mu - r, mu + r};
    if (c.dc[j].defined()) {
        out = {out.first + (c.dc[j] - c.dr[j]), out.second + (c.dc[j] + c.dr[j])};
    }
    return out;
}

/// The image of an interval under a rising activation.
Box aux_act_box(Activation a, const Box &x) {
    if (a == Activation::identity) {
        return x;
    }
    return {priv_apply(a, x.first), priv_apply(a, x.second)};
}

/// The zonotope after layer j's affine map and its error interval (a box generator per neuron).
Zonotope aux_affine_set(const Chain &c, std::size_t j, const Zonotope &Z) {
    Tensor center = aux_times(c.W[j], Z.center()) + c.b[j];
    Tensor G = Z.generators().matmul(c.W[j].matrix_transpose());
    if (c.dc[j].defined()) {
        center = center + c.dc[j];
        G = Tensor::concat({G, c.dr[j].expand_dims(-1).diag()}, -2);
    }
    return Zonotope(center, G);
}

/// The zonotope after an activation, by the regression lines (the line of the network class).
Zonotope aux_act_set(Activation a, const Zonotope &Z) {
    if (a == Activation::identity) {
        return Z;
    }
    NnOptions options;
    options.poly_method = PolyMethod::regression;
    const int64_t n = Z.dim();
    const NeuralNetwork act(detail::Pairs{},
                            {Layer{Z.center().eye_like(n), Z.center().zeros_like({n})}}, {a});
    return act.evaluate(Z, options);
}

/// Whether a and b are within tol: absolute or relative distance at most tol.
bool aux_within(double a, double b, double tol) {
    const double d = std::abs(a - b);
    return d <= tol || d / std::min(std::abs(a), std::abs(b)) <= tol ||
           (std::isinf(a) && std::isinf(b) && std::signbit(a) == std::signbit(b));
}


// The merging -------------------------------------------------------------------------------------

/// The neurons to merge at the tolerance: in the first bucket that holds a neuron's range, if
/// that bucket holds two neurons or more. Also the number of such buckets.
std::pair<std::vector<bool>, int64_t> aux_merge(const std::vector<double> &lo,
                                                const std::vector<double> &hi,
                                                const std::vector<double> &buckets, double tol) {
    const std::size_t n = lo.size(), nb = buckets.size();
    // the first bucket of each neuron, and the neurons in each bucket
    std::vector<int64_t> first(n, -1), count(nb, 0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t b = 0; b < nb && first[i] < 0; ++b) {
            if (buckets[b] - tol <= lo[i] && hi[i] <= buckets[b] + tol) {
                first[i] = int64_t(b);
            }
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (first[i] >= 0) {
            ++count[std::size_t(first[i])];
        }
    }
    std::vector<bool> merged(n, false);
    for (std::size_t i = 0; i < n; ++i) {
        merged[i] = first[i] >= 0 && count[std::size_t(first[i])] > 1;
    }
    int64_t buckets_used = 0;
    for (const int64_t k : count) {
        buckets_used += k > 1 ? 1 : 0;
    }
    return {merged, buckets_used};
}

/// The rate of neurons that stay.
double aux_rate(const std::vector<bool> &merged) {
    return double(std::count(merged.begin(), merged.end(), false)) / double(merged.size());
}

/// The buckets of layer j: the activation's limits, or the neurons' centers in a shuffled order,
/// the first 100.
std::vector<double> aux_buckets(Activation a, bool dynamic, const std::vector<double> &lo,
                                const std::vector<double> &hi, uint64_t seed) {
    std::vector<double> buckets;
    if (!dynamic) {
        buckets = priv_merge_buckets(a);
    } else {
        // Fisher-Yates with the engine's own words (std::shuffle differs between libraries)
        for (std::size_t i = 0; i < lo.size(); ++i) {
            buckets.push_back((lo[i] + hi[i]) * 0.5);
        }
        std::mt19937_64 engine(seed);
        for (std::size_t i = buckets.size(); i > 1; --i) {
            std::swap(buckets[i - 1], buckets[std::size_t(engine() % i)]);
        }
    }
    buckets.resize(std::min<std::size_t>(100, buckets.size()));
    return buckets;
}

/// The values per layer: one value for all, or one per layer (checked by the caller).
std::vector<double> aux_per_layer(const std::vector<double> &values, std::size_t layers) {
    return values.size() == 1 ? std::vector<double>(layers, values[0]) : values;
}


// The reduction -----------------------------------------------------------------------------------

/// The reduction of the chain in place, the set S through it: the merging of every activation
/// that a layer follows, then the rest of the layers.
Zonotope aux_reduce(Chain &c, Zonotope S, const ReduceOptions &options, std::vector<double> tol,
                    const std::vector<double> &rate) {
    const std::size_t m = c.size();
    Box bounds = aux_box(S);
    c.merged.assign(m, Tensor());
    for (std::size_t j = 0; j + 1 < m; ++j) {
        // the output range of the layer's neurons at the interval that enters it
        const Box pre = aux_act_box(c.act[j], aux_affine_box(c, j, bounds));
        const std::vector<double> lo = pre.first.data(), hi = pre.second.data();
        const std::vector<double> buckets =
            aux_buckets(c.act[j], options.dynamic_buckets, lo, hi, options.seed);
        // the tolerance, searched by bisection if a rate is asked for
        double tol_j = tol[j], tol_min = 0.0;
        double tol_max =
            *std::max_element(hi.begin(), hi.end()) - *std::min_element(lo.begin(), lo.end());
        // the neurons merged at the tolerance, found again for each tolerance of the search
        std::vector<bool> merged;
        int64_t used = 0;
        int searches = options.min_searches;
        // bisect the tolerance until the rate is met (or once, without a rate)
        for (int round = 0;; ++round) {
            if (round >= kMaxSearches) {
                CORA_FAIL(Error::not_converged,
                          "the rate of layer " + std::to_string(j) + " was not reached");
            }
            --searches;
            std::tie(merged, used) = aux_merge(lo, hi, buckets, tol_j);
            if (rate.empty()) {
                break;
            }
            const double want = rate[j], got = aux_rate(merged);
            if (want == got || (searches <= 0 && got <= want)) {
                break;
            }
            if (got < want) {
                tol_max = tol_j;
                tol_j = (tol_min + tol_j) / 2;
            } else {
                tol_min = tol_j;
                tol_j = std::isinf(tol_max) ? 10 * tol_j : (tol_j + tol_max) / 2;
            }
            if (aux_within(tol_min, tol_max, kBisectionEnd)) {
                tol_j = tol_max;
            }
        }
        tol[j] = tol_j;
        // the neurons that stay, as indices and as the mask of the merged ones
        std::vector<int64_t> keep;
        std::vector<double> mask;
        for (std::size_t i = 0; i < merged.size(); ++i) {
            if (!merged[i]) {
                keep.push_back(int64_t(i));
            }
            mask.push_back(merged[i] ? 1.0 : 0.0);
        }
        const Tensor merged_mask = Tensor::like(pre.first, mask, {int64_t(mask.size())});
        c.merged[j] = merged_mask;
        // the next layer reads the neurons that stay; the ones merged go in as an interval
        const Tensor W2 = c.W[j + 1];
        if (used > 0) {
            const Tensor mid = ((pre.first + pre.second) * 0.5).multiply(merged_mask);
            const Tensor rad = ((pre.second - pre.first) * 0.5).multiply(merged_mask);
            Tensor dc = aux_times(W2, mid), dr = aux_times(W2.abs(), rad);
            if (c.dc[j + 1].defined()) {
                dc = dc + c.dc[j + 1];
                dr = dr + c.dr[j + 1];
            }
            c.dc[j + 1] = dc;
            c.dr[j + 1] = dr;
        }
        c.W[j + 1] = W2.take(keep, 1);
        // this layer keeps its rows (and the rows of its own error interval)
        c.W[j] = c.W[j].take(keep, 0);
        c.b[j] = c.b[j].take(keep, 0);
        if (c.dc[j].defined()) {
            c.dc[j] = c.dc[j].take(keep, 0);
            c.dr[j] = c.dr[j].take(keep, 0);
        }
        // the set through the reduced layer, and its interval enclosure for the next one
        S = aux_act_set(c.act[j], aux_affine_set(c, j, S));
        bounds = aux_box(S);
    }
    // the layers after the last merged activation
    S = aux_affine_set(c, m - 1, S);
    return aux_act_set(c.act[m - 1], S);
}


// The sets ----------------------------------------------------------------------------------------

/// The set through all layers of the chain, with their error intervals.
Zonotope aux_forward(const Chain &c, Zonotope S) {
    for (std::size_t j = 0; j < c.size(); ++j) {
        S = aux_act_set(c.act[j], aux_affine_set(c, j, S));
    }
    return S;
}

/// The neurons at the input and after each layer of the chain.
std::vector<int64_t> aux_counts(const Chain &c) {
    std::vector<int64_t> counts{c.W[0].shape()[1]};
    for (const Tensor &W : c.W) {
        counts.push_back(W.shape()[0]);
    }
    return counts;
}

/// The identity chain of the input compression: identity, ReLU, identity on n values.
Chain aux_compression_chain(const Tensor &like, int64_t n) {
    Chain c;
    const Tensor I = like.eye_like(n), zero = like.zeros_like({n});
    c.W = {I, I};
    c.b = {zero, zero};
    c.act = {Activation::relu, Activation::identity};
    c.dc.assign(2, Tensor());
    c.dr.assign(2, Tensor());
    return c;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the set is no single zonotope of the network's input dimension, or min_searches is
/// negative.
void aux_check_inputs(const Zonotope &X, int64_t input_dim, int64_t min_searches) {
    if (!(X.dim() == input_dim && X.center().ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch, "the set must be a single zonotope of dimension " +
                                                 std::to_string(input_dim) + ", got dimension " +
                                                 std::to_string(X.dim()));
    }
    if (!(min_searches >= 0)) {
        CORA_FAIL(Error::wrong_value, std::string("min_searches >= 0"));
    }
}

/// Raises if an activation is none of ReLU, sigmoid, tanh, exp and softplus (the last may be none).
void aux_check_activations(const std::vector<Activation> &activations) {
    for (std::size_t k = 0; k < activations.size(); ++k) {
        const Activation a = activations[k];
        if (!(a == Activation::relu || a == Activation::sigmoid || a == Activation::tanh ||
              a == Activation::exp || a == Activation::softplus ||
              (a == Activation::identity && k + 1 == activations.size()))) {
            CORA_FAIL(Error::not_supported,
                      std::string("the activations must be ReLU, "
                                  "sigmoid, tanh, exp or softplus (the last may be none)"));
        }
    }
}

/// Raises if the tolerance or the rate takes neither one value nor one per layer.
void aux_check_rates(const std::vector<double> &bucket_tol, const std::vector<double> &rate,
                     std::size_t layers) {
    for (const std::vector<double> *values : {&bucket_tol, &rate}) {
        if (!(values->size() <= 1 || values->size() == layers)) {
            CORA_FAIL(Error::wrong_value, "BucketTol and ReductionRate take one value or one "
                                          "per layer (" +
                                              std::to_string(layers) + "), got " +
                                              std::to_string(values->size()));
        }
    }
}

/// Raises if the input interval has a negative entry (input compression needs a positive input).
void aux_check_positive(const Box &box) {
    if (!(!box.first.less(box.first.zeros_like()).any(0).item())) {
        CORA_FAIL(Error::special_error, std::string("the input has to be "
                                                    "positive for input compression."));
    }
}

/// Raises if the input compression is on (and the rates reduce) and the input is not positive.
void aux_check_compression(const Zonotope &X, const ReduceOptions &options,
                           const std::vector<double> &rate) {
    if (!options.input_compression) {
        return;
    }
    if (!rate.empty() && *std::min_element(rate.begin(), rate.end()) == 1.0) {
        return;
    }
    aux_check_positive(aux_box(X));
}


// The steps ---------------------------------------------------------------------------------------

/// The chain of dense layers of a network in normal form.
Chain aux_chain(const NeuralNetwork &normal) {
    Chain c;
    for (std::size_t k = 0; k < normal.pairs().layers.size(); ++k) {
        const Layer &L = normal.pairs().layers[k];
        c.W.push_back(L.plan ? L.dense() : L.W);
        c.b.push_back(L.b);
        c.act.push_back(normal.pairs().activations[k]);
    }
    c.dc.assign(c.size(), Tensor());
    c.dr.assign(c.size(), Tensor());
    c.merged.assign(c.size(), Tensor());
    return c;
}

/// The set after the input compression, which is a layer of the chain: the identity reduced by a
/// ReLU's buckets, then its map back (and a ReLU); the tolerance and the rate get its entry.
Zonotope aux_compress_input(Chain &c, const Zonotope &S0, const ReduceOptions &plain,
                            std::vector<double> &tol, std::vector<double> &rate) {
    Zonotope S = S0;
    Chain comp = aux_compression_chain(S.center(), S.dim());
    aux_reduce(comp, S, plain, {tol[0], tol[0]},
               rate.empty() ? std::vector<double>() : std::vector<double>{rate[0], rate[0]});
    // the set at the kept coordinates, and the layer that maps them back (then a ReLU)
    S = aux_affine_set(comp, 0, S);
    c.W.insert(c.W.begin(), comp.W[1]);
    c.b.insert(c.b.begin(), comp.b[1]);
    c.dc.insert(c.dc.begin(), comp.dc[1]);
    c.dr.insert(c.dr.begin(), comp.dr[1]);
    c.act.insert(c.act.begin(), Activation::relu);
    c.merged.insert(c.merged.begin(), Tensor());
    tol.insert(tol.begin(), tol[0]);
    if (!rate.empty()) {
        rate.insert(rate.begin(), rate[0]);
    }
    return S;
}

/// The normal form of the network as a chain of dense layers; raises if its activations cannot be
/// reduced.
Chain aux_normal_chain(const NeuralNetwork &net) {
    const NeuralNetwork normal = net.normal_form();
    aux_check_activations(normal.pairs().activations);
    return aux_chain(normal);
}

/// The tolerance and the rate per layer (one value for all layers or one per layer); no rate given
/// is none. Raises if the counts do not fit the layers.
std::pair<std::vector<double>, std::vector<double>> aux_layer_rates(const ReduceOptions &options,
                                                                    std::size_t layers) {
    aux_check_rates(options.bucket_tol, options.reduction_rate, layers);
    std::vector<double> tol = aux_per_layer(
        options.bucket_tol.empty() ? std::vector<double>{kBucketWidth} : options.bucket_tol,
        layers);
    std::vector<double> rate = aux_per_layer(options.reduction_rate, layers);
    if (options.reduction_rate.empty()) {
        rate.clear();
    }
    return {tol, rate};
}

/// The output set of the reduced chain and the neurons per layer before the reduction (including
/// the input compression); a rate of 1 asks for no reduction: the set goes through the chain as it
/// is.
std::pair<Zonotope, std::vector<int64_t>> aux_reduce_chain(Chain &c, const Zonotope &X,
                                                           const ReduceOptions &options,
                                                           std::vector<double> &tol,
                                                           std::vector<double> &rate) {
    // a reduction of the chain (a rate of 1: none) needs a positive compressed input
    aux_check_compression(X, options, rate);
    ReduceOptions plain = options;
    plain.input_compression = false;
    std::vector<int64_t> before = aux_counts(c);
    if (!rate.empty() && *std::min_element(rate.begin(), rate.end()) == 1.0) {
        return {aux_forward(c, X), before};
    }
    Zonotope S = X;
    if (options.input_compression) {
        S = aux_compress_input(c, S, plain, tol, rate);
        before = aux_counts(c);
    }
    return {aux_reduce(c, S, plain, tol, rate), before};
}

/// The network of the reduced layers, with the rate of neurons that stay: the target, or the ratio
/// of the counts.
ReducedNetwork aux_reduced_network(const Chain &c, const std::vector<double> &rate,
                                   const std::vector<int64_t> &before, const Zonotope &S) {
    std::vector<Layer> layers;
    layers.reserve(c.size());
    for (std::size_t k = 0; k < c.size(); ++k) {
        layers.push_back(Layer{c.W[k], c.b[k]});
    }
    ReducedNetwork out{NeuralNetwork(detail::Pairs{}, layers, c.act), c.dc, c.dr, c.merged, {}, S};
    if (!rate.empty()) {
        out.reduction_rate = rate;
        return out;
    }
    const std::vector<int64_t> after = aux_counts(c);
    for (std::size_t i = 0; i < after.size(); ++i) {
        out.reduction_rate.push_back(double(after[i]) / double(before[i]));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReducedNetwork NeuralNetwork::compute_reduced_network(const Zonotope &X,
                                                      const ReduceOptions &options) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(X, input_dim(), options.min_searches);
    }

    // 1. the normal form as a chain of dense layers
    Chain c = aux_normal_chain(*this);
    // 2. the tolerance and the rate per layer
    auto [tol, rate] = aux_layer_rates(options, c.size());
    // 3. the reduction of the chain (a rate of 1: none)
    const auto [S, before] = aux_reduce_chain(c, X, options, tol, rate);
    // 4. the network of the reduced layers
    return aux_reduced_network(c, rate, before, S);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
