// priv_zono_batch - batched zonotopes through a dense network: slots, interval center, factors
//
// See priv_zono_batch.h. The order of the operations of a layer is that of the proved
// Layer.activation (as in evaluate.cpp): the bounds as the interval of a zonotope, the line, the
// slope map with + 0.0 (a zero slope makes -0 +0), and the interval enclosure of the offset and
// the error.
// Without a record the error rows v_i e_j of a layer wait for the next linear map, which makes
// them v_i times the row j of W: no (B, dn, n) block and no product with it.
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Set-based training for neural network verification",
//        Transactions on Machine Learning Research, 2025.
//    [2] G. Singh, T. Gehr, M. Mirman, M. Puschel, M. Vechev. "Fast and effective robustness
//        certification", NeurIPS 2018.
//    [3] N. Kochdumper, C. Schilling, M. Althoff, S. Bak. "Open- and closed-loop neural network
//        verification using polynomial zonotopes", NFM 2023 (arXiv:2207.02715).

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller, Tobias Ladner
// CORA: nn/@neuralNetwork/evaluateZonotopeBatch_.m
// CORA: nn/@neuralNetwork/prepareForZonoBatchEval.m
// CORA: nn/layers/nonlinear/@nnActivationLayer/evaluateZonotopeBatch.m
// CORA: nn/layers/nonlinear/@nnActivationLayer/computeApproxPoly.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/neural_network/private/priv_zono_batch.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_outward.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Slots and indices -------------------------------------------------------------------------------

/// The slots of a count option (inf is every one).
int64_t aux_count(double option, int64_t n) {
    return std::isinf(option) ? n : std::min<int64_t>(n, int64_t(option));
}

/// G (B, q, n) with zero rows up to `rows` (a graph's earlier source has fewer factors).
Tensor aux_rows_to(const Tensor &G, int64_t rows) {
    const std::vector<int64_t> s = G.shape();
    if (s[1] >= rows) {
        return G;
    }
    return Tensor::concat({G, G.zeros_like({s[0], rows - s[1], s[2]})}, 1);
}

/// G plus the rows R (B, r, n), r <= q: R's factors are G's first r.
Tensor aux_add_rows(const Tensor &G, const Tensor &R) {
    const int64_t q = G.shape()[1], r = R.shape()[1];
    if (r == q) {
        return G + R;
    }
    return Tensor::concat({G.slice(1, 0, r) + R, G.slice(1, r, q)}, 1);
}


// The activations ---------------------------------------------------------------------------------

/// The activation at the points (evaluate.cpp's).
Tensor aux_apply(Activation activation, const Tensor &x) { return priv_apply(activation, x); }


// The intervals of the sources --------------------------------------------------------------------

/// Whether layer k's bounds take the interval enclosure of the layer it reads alone: a reciprocal
/// (a softmax's sums of exps), 1 / x (sums of cubes) or x^3 (of ReLUs).
bool aux_reads_range(const ZonoNet &net, std::size_t k) {
    const Activation a = net.activations[k];
    if (a != Activation::reciprocal && a != Activation::inverse && a != Activation::cube) {
        return false;
    }
    const int64_t j = net.sources[k];
    if (j < 0 || !net.residuals[k].empty()) {
        return false;
    }
    const Activation s = net.activations[std::size_t(j)];
    return s == Activation::exp || s == Activation::cube || s == Activation::relu;
}

/// The output interval of a rising activation layer (exp, x^3, ReLU) at its clamped bounds [lc,
/// uc].
std::pair<Tensor, Tensor> aux_range(Activation a, const Tensor &lc, const Tensor &uc) {
    if (a == Activation::exp) {
        return {lc.exp(), uc.exp()};
    }
    if (a == Activation::cube) {
        return {lc.square().multiply(lc), uc.square().multiply(uc)};
    }
    return {lc.maximum(0.0), uc.maximum(0.0)};
}

/// The interval [lo, hi] (B, n_in) through layer k's map: its center's image +- |W| times its
/// radius, widened by the rounding (n_in + 4 ulps of the largest term).
std::pair<Tensor, Tensor> aux_box_image(const ZonoNet &net, std::size_t k, const Tensor &lo,
                                        const Tensor &hi) {
    const Tensor mid = (lo + hi) * 0.5, rad = (hi - lo) * 0.5;
    const Tensor c = net.map(k, mid) + net.b[k], r = net.map_abs(k, rad);
    const double ulps = double(net.maps[k].inputs() + 4) * machine_eps(lo.dtype());
    const Tensor w = r + (net.map_abs(k, mid.abs()) + net.b[k].abs() + r) * ulps;
    return {c - w, c + w};
}


} // namespace


// ===========================================  MAIN  =========================================== //

// The lines and intervals of a layer --------------------------------------------------------------

Tensor priv_rows_times(const Tensor &G, const Tensor &M) {
    // 1. the batch's rows as one matrix, then one product
    const int64_t B = G.shape()[0], q = G.shape()[1];
    return G.reshape({B * q, G.shape()[2]}).matmul(M).reshape({B, q, M.shape()[1]});
}

Tensor priv_onehot(const Tensor &idx, int64_t n) {
    // 1. the indices equal to each column index
    return idx.expand_dims(-1).equal(idx.arange_like(n).reshape({1, 1, n}));
}

PrivLine priv_layer_line(const ZonoNet &net, std::size_t k, const Tensor &c, const Tensor &G,
                         const Tensor &dr, const Tensor &lc, const Tensor &uc) {
    // 1. a product's line from the set itself
    if (net.activations[k] == Activation::product) {
        return priv_product_line(c, G, dr, net.outward);
    }

    // 2. refused with outward rounding: a line whose rounding has no formula
    if (net.outward && net.activations[k] != Activation::relu) {
        CORA_FAIL(Error::not_supported, "outward rounding has no formula for the activation");
    }

    // 3. the others' from the bounds
    return priv_verify_line(net.activations[k], lc, uc, net.poly_method);
}

Tensor priv_abs_slope(const Tensor &m) {
    // 1. the sign of a negative slope does not flip a radius
    return m.abs();
}

Tensor priv_crossing(const Tensor &l, const Tensor &u) {
    // 1. below zero at the lower bound, above it at the upper one
    const Tensor zero = l.zeros_like();
    return u.greater(zero).multiply(l.less(zero));
}

Tensor priv_relu_chord_offset(const Tensor &l, const Tensor &u, const Tensor &chord) {
    // 1. -chord l alone can fall below relu(u) = u once the slope is rounded: the larger of the two
    return chord.multiply(l).negative().maximum(u - chord.multiply(u));
}

std::pair<Tensor, Tensor> priv_box_image(const ZonoNet &net, std::size_t k, const Tensor &lo,
                                         const Tensor &hi) {
    // 1. the image of the boxes under the layer
    return aux_box_image(net, k, lo, hi);
}

PrivLine priv_verify_line(Activation activation, const Tensor &l, const Tensor &u,
                          const std::string &poly_method) {
    // 1. a ReLU, and Singh's line of the sigmoid and tanh
    if (activation == Activation::relu ||
        ((activation == Activation::sigmoid || activation == Activation::tanh) &&
         poly_method == "singh")) {
        return priv_line(activation, l, u, NnOptions{});
    }

    // 2. the lines of the others
    return priv_other_line(activation, l, u, poly_method);
}


// The network -------------------------------------------------------------------------------------

// NOLINT(length): one statement per member, and the loops over the layers
ZonoNet::ZonoNet(const NeuralNetwork &net, double num_init_gens, double num_approx_err,
                 std::string poly_method_, std::string approx_error_order_)
    : activations(net.pairs().activations), poly_method(std::move(poly_method_)),
      approx_error_order(std::move(approx_error_order_)) {
    // 1. the dimensions, and the loop's counters: the next neuron id, the widest layer
    n0 = net.input_dim();
    num_outputs = net.output_dim();
    int64_t id = 1, widest = 0;

    // 2. each layer: its map, its place in the graph and its slots
    for (std::size_t k = 0; k < net.pairs().layers.size(); ++k) {
        const Layer &layer = net.pairs().layers[k];
        // the transposed weights for the rows; a convolution or a gather keeps its plan
        maps.push_back(layer);
        const bool dense = !layer.plan;
        W.push_back(dense ? layer.W.matrix_transpose() : Tensor());
        abs_w.push_back(dense ? W.back().abs() : Tensor());
        WT.push_back(dense ? layer.W : Tensor());
        abs_wT.push_back(dense ? layer.W.abs() : Tensor());
        b.push_back(layer.b);
        // its place in the graph
        sources.push_back(net.source(k));
        residuals.push_back(layer.residuals);
        // a slot count and the first global id per activation layer
        const int64_t n = layer.outputs();
        widths.push_back(n);
        const bool active = activations[k] != Activation::identity;
        slots.push_back(active ? aux_count(num_approx_err, n) : 0);
        first_ids.push_back(id);
        if (active) {
            id += n;
            widest = std::max(widest, n);
        }
    }

    // 3. a chain reads each output once; kept: outputs another layer reads; no softmax yet
    chain = net.is_chain();
    kept.assign(sources.size() + 1, false);
    softmax.assign(sources.size(), false);

    // 4. mark the outputs that a layer other than the next reads, as a source or a residual
    for (std::size_t k = 0; k < sources.size(); ++k) {
        if (sources[k] != int64_t(k) - 1) {
            kept[std::size_t(sources[k] + 1)] = true;
        }
        for (const Residual &r : residuals[k]) {
            kept[std::size_t(r.source + 1)] = true;
        }
    }

    // 5. a softmax: a reciprocal of nonnegative sums of the exps of the layer before alone
    for (std::size_t k = 1; k < sources.size(); ++k) {
        softmax[k] = activations[k] == Activation::reciprocal &&
                     activations[k - 1] == Activation::exp && sources[k] == int64_t(k) - 1 &&
                     residuals[k].empty() && !kept[k] && maps[k].nonnegative() &&
                     (b[k].numel() == 0 || b[k].reshape({b[k].numel()}).min(0).item() >= 0);
    }

    // 6. the input generators, the number of neurons, and the factors that start with them
    q0 = aux_count(num_init_gens, n0);
    num_neurons = id - 1;
    q = q0;

    // 7. plus the slots of the layers
    for (const int64_t s : slots) {
        q += s;
    }

    // 8. an error without a slot goes into the interval center
    interval_center = q0 < n0 || aux_count(num_approx_err, widest) < widest;
}


// The linear maps ---------------------------------------------------------------------------------

Tensor ZonoNet::map(std::size_t k, const Tensor &x) const {
    // 1. a convolution or a gather applies its plan
    if (!W[k].defined()) {
        return maps[k].rows(x);
    }

    // 2. a matrix: one product of the batch's rows
    return x.shape().size() == 3 ? priv_rows_times(x, W[k]) : x.matmul(W[k]);
}

Tensor ZonoNet::map_abs(std::size_t k, const Tensor &x) const {
    // 1. a convolution or a gather by its plan
    if (!W[k].defined()) {
        return maps[k].abs_rows(x);
    }

    // 2. a matrix: one product of the batch's rows
    return x.shape().size() == 3 ? priv_rows_times(x, abs_w[k]) : x.matmul(abs_w[k]);
}


// The graph ---------------------------------------------------------------------------------------

Tensor ZonoNet::residual(std::size_t k, std::size_t i, const Tensor &x, bool absolute,
                         bool transposed) const {
    // 1. no map: the identity
    if (!residuals[k][i].map) {
        return x;
    }

    // 2. the map's transpose
    if (transposed) {
        return absolute ? residuals[k][i].map->abs_rows_t(x) : residuals[k][i].map->rows_t(x);
    }

    // 3. the map
    return absolute ? residuals[k][i].map->abs_rows(x) : residuals[k][i].map->rows(x);
}

Tensor ZonoNet::linear(std::size_t k, const std::vector<Tensor> &outs, bool absolute) const {
    // 1. the source's map of its output, plus the bias (before the residuals, as CORALean)
    const Tensor &x = outs[std::size_t(sources[k] + 1)];
    Tensor z = absolute ? map_abs(k, x) : map(k, x) + b[k];

    // 2. plus each residual's map of its source
    for (std::size_t i = 0; i < residuals[k].size(); ++i) {
        z = z + residual(k, i, outs[std::size_t(residuals[k][i].source + 1)], absolute, false);
    }

    // 3. the layer's linear output
    return z;
}

Tensor ZonoNet::evaluate(const Tensor &x) const {
    // 1. the outputs so far, from the input x; those a later layer reads are kept
    std::vector<Tensor> outs{x};

    // 2. each layer: its linear part, the bias and the activation
    for (std::size_t k = 0; k < W.size(); ++k) {
        check_deadline(deadline);
        // the layer's linear part and activation; an output no later layer reads is dropped
        outs.push_back(aux_apply(activations[k], linear(k, outs)));
        if (!kept[k]) {
            outs[k] = Tensor();
        }
    }

    // 3. the last layer's output
    return outs.back();
}


// Sets --------------------------------------------------------------------------------------------

// NOLINT(length): one statement per member of the zonotope
ZonoInput ZonoNet::input_zonotope(const Tensor &x, const Tensor &r, const Tensor &dims_) const {
    // 1. the generators' dimensions (the first q0, or given), their values and one-hot rows
    const Tensor dims =
        dims_.defined()
            ? dims_
            : r.arange_like(n0).slice(0, 0, q0).reshape({1, q0}).broadcast_to({x.shape()[0], q0});
    const Tensor values = r.take_along_axis(dims, 1);
    const Tensor hot = priv_onehot(dims, n0);

    // 2. the zonotope: the center x and a generator per dimension
    ZonoInput in;
    in.c = x;
    in.G = hot.multiply(values.expand_dims(-1));

    // 3. the dimensions and the values of the generators
    in.dims = dims;
    in.values = values;

    // 4. a radius without a generator goes into the interval center
    if (interval_center) {
        in.dr = r.multiply(1.0 - hot.max(1));
    }

    // 5. the zonotope
    return in;
}


// The propagation ---------------------------------------------------------------------------------

/// The generators that an unrecorded pass with dynamic slots maps at once.
constexpr int64_t kLeanRows = 16;

// NOLINT(length): the layers' propagation, which holds the set and the record across layers
ZonoPropagation ZonoNet::forward(const Tensor &c_, const Tensor &dr_, const Tensor &G_,
                                 const Tensor &splits, const std::vector<Tensor> *layer_sens,
                                 bool record, const std::vector<Tensor> *alpha,
                                 const ZonoBounds *bounds) const {
    // 1. the propagated set (center, radius, generators) and its record
    Tensor c = c_, dr = dr_, G = G_;
    ZonoPropagation out;

    // 2. the inputs of the layers are recorded if asked for
    if (record_inputs) {
        out.in_c = out.in_dr = out.in_G = std::vector<Tensor>(W.size());
    }

    // 3. so are the bounds of the activations' inputs
    if (record_bounds) {
        out.bounds.l = out.bounds.u = std::vector<Tensor>(W.size());
    }

    // 4. whether there are splits; pending errors (no record: diagonal until the next linear map)
    const bool split = splits.defined() && splits.shape()[1] > 0;
    Tensor pending_values, pending_neurons, pending_radius;
    bool pending_all = false;

    // 5. the pending errors as rows of the next layer's map
    const auto take_pending = [&](std::size_t k) {
        const int64_t B = pending_values.shape()[0], dn = pending_values.shape()[1];
        // a convolution or a gather maps the error block (B, dn, n) itself
        if (!W[k].defined()) {
            const int64_t n = maps[k].inputs();
            return map(k,
                       priv_onehot(pending_neurons, n).multiply(pending_values.expand_dims(-1))) +
                   0.0;
        }
        const Tensor &M = W[k];
        const Tensor rows =
            pending_all
                ? M.expand_dims(0)
                : M.take(pending_neurons.reshape({B * dn}), 0).reshape({B, dn, M.shape()[1]});
        // + 0.0: the product's zero is +0, as the sum of the block's row with zeros is
        return pending_values.expand_dims(-1).multiply(rows) + 0.0;
    };

    // 6. a graph's outputs that more than the next layer read (states[j + 1]; 0: the input)
    struct State {
        Tensor c, dr, G;
    };
    std::vector<State> states(chain ? 0 : W.size() + 1);

    // 7. the graph's states start with the input
    if (!chain) {
        states[0] = {c, dr, G};
    }

    // 8. a layer's output interval at its clamped bounds, for a sole reader (aux_reads_range)
    std::vector<std::pair<Tensor, Tensor>> ranges(W.size());
    std::vector<bool> range_read(W.size(), false);

    // 9. the layers whose output interval a later layer reads
    for (std::size_t k = 0; k < W.size(); ++k) {
        if (aux_reads_range(*this, k)) {
            range_read[std::size_t(sources[k])] = true;
        }
    }

    // 10. the layers in turn: the linear layer, the activation's lines and the new error generators
    for (std::size_t k = 0; k < W.size(); ++k) {
        check_deadline(deadline);
        // the linear layer, exactly; an earlier source's rows are the first factors of all so far
        const int64_t rows = G.shape()[1];
        if (sources[k] != int64_t(k) - 1) {
            const State &from = states[std::size_t(sources[k] + 1)];
            c = from.c;
            dr = from.dr;
            G = from.G;
        }
        if (record_inputs) {
            out.in_c[k] = c;
            out.in_dr[k] = dr;
            out.in_G[k] = G;
        }
        // with outward rounding: the sizes of the values in the sets that the layer reads
        std::vector<Tensor> sizes;
        if (outward) {
            sizes.push_back(priv_set_size(c, G, dr, pending_radius));
            pending_radius = Tensor();
        }
        c = map(k, c) + b[k];
        if (const int64_t own = G.shape()[1];
            dynamic_slot_bytes > 0 && !record && own > kLeanRows) {
            // few generators at once through a plan: its workspace stays small
            std::vector<Tensor> parts;
            for (int64_t at = 0; at < own; at += kLeanRows) {
                parts.push_back(map(k, G.slice(1, at, std::min(own, at + kLeanRows))));
            }
            G = aux_rows_to(Tensor::concat(parts, 1), rows);
        } else {
            G = aux_rows_to(map(k, G), rows);
        }
        if (pending_values.defined()) {
            G = Tensor::concat({G, take_pending(k)}, 1);
            pending_values = Tensor();
        }
        if (dr.defined()) {
            dr = map_abs(k, dr);
        }
        // the residuals: their generators add to the first rows, their radii to dr
        for (std::size_t i = 0; i < residuals[k].size(); ++i) {
            const State &from = states[std::size_t(residuals[k][i].source + 1)];
            c = c + residual(k, i, from.c, false, false);
            G = aux_add_rows(G, residual(k, i, from.G, false, false));
            if (from.dr.defined()) {
                const Tensor r = residual(k, i, from.dr, true, false);
                dr = dr.defined() ? dr + r : r;
            }
            if (outward) {
                sizes.push_back(priv_set_size(from.c, from.G, from.dr));
            }
        }
        if (outward) {
            const Tensor e = priv_linear_rounding(*this, k, sizes, G.shape()[1]);
            dr = dr.defined() ? dr + e : e;
        }
        if (activations[k] == Activation::identity) {
            if (!chain && kept[k + 1]) {
                states[k + 1] = {c, dr, G};
            }
            continue;
        }
        // the bounds of every neuron (CORALean's interval of a zonotope), then the split clamps
        const Tensor r = G.abs().sum(1);
        const Tensor mid = c + 0.0;
        Tensor l = (mid - 0.0) - r, u = (mid + 0.0) + r;
        if (dr.defined()) {
            l = l - dr;
            u = u + dr;
        }
        if (outward) {
            const Tensor e = priv_interval_rounding(c, G, dr);
            l = l - e;
            u = u + e;
        }
        // no bound beyond the float range: a NaN is on no side of 0 and would pass as stable
        l = priv_sure_lower(l);
        u = priv_sure_lower(u.negative()).negative();
        if (aux_reads_range(*this, k)) {
            // also in the image of the source's interval (sums of exps >= 1, cubes of ReLUs >= 0)
            const auto &range = ranges[std::size_t(sources[k])];
            const auto [lo, hi] = aux_box_image(*this, k, range.first, range.second);
            l = l.maximum(lo);
            u = u.minimum(hi).maximum(l);
        }
        // given sound bounds: the intersection (where it is not empty after the rounding)
        Tensor held_l, held_u;
        if (bounds && k < bounds->l.size() && bounds->l[k].defined()) {
            const Tensor &gl = bounds->l[k], &gu = bounds->u[k];
            const Tensor ok = l.maximum(gl).less_equal(u.minimum(gu));
            held_l = ok.multiply(gl.greater(l));
            held_u = ok.multiply(gu.less(u));
            l = Tensor::where(held_l, gl, l);
            u = Tensor::where(held_u, gu, u);
        }
        if (record_bounds) {
            out.bounds.l[k] = l;
            out.bounds.u[k] = u;
        }
        const auto [lc, uc] = split ? clamp(first_ids[k], l, u, splits) : std::pair{l, u};
        if (range_read[k]) {
            ranges[k] = aux_range(activations[k], lc, uc);
        }
        // held lines: constants for autograd (CORA's exact_backprop false), the same values
        const auto held = [&](const Tensor &t) {
            return hold_lines && t.defined() ? t.detach() : t;
        };
        PrivLine line = priv_layer_line(*this, k, held(c), held(G), held(dr), held(lc), held(uc));
        if (const Tensor *a = priv_alpha_of(*this, alpha, k)) {
            line = priv_alpha_line(line, lc, uc, *a);
        }
        if (outward && activations[k] == Activation::relu) {
            line = priv_rounded_relu_line(line, lc, uc);
        }
        line = {held(line.slope), held(line.offset), held(line.radius)};
        // CORALean's Layer.activation: the slope map, the interval of the offset and the error
        const Tensor lo = line.offset - line.radius, hi = line.offset + line.radius;
        const Tensor middle = (lo + hi) * 0.5, reach = (hi - middle).maximum(middle - lo);
        ZonoLayerRecord rec;
        if (record) {
            rec.index = int64_t(k);
            rec.first_id = first_ids[k];
            rec.c_in = c;
            rec.dr_in = dr;
            rec.G_in = G;
            rec.l = l;
            rec.u = u;
            rec.er = reach;
            rec.held_l = held_l;
            rec.held_u = held_u;
        }
        const Activation act = activations[k];
        const Tensor turned = outward ? priv_activation_rounding(act, line, c, G, dr) : Tensor();
        c = priv_slope_times(act, line.slope, c) + 0.0 + middle;
        G = priv_slope_times(act, line.slope.expand_dims(1), G) + 0.0;
        if (dr.defined()) {
            dr = priv_slope_times(act, priv_abs_slope(line.slope), dr);
        }
        // the errors: a generator per slot neuron, the rest into the interval center
        const int64_t B = reach.shape()[0], n = reach.shape()[1];
        int64_t dn = slots[k];
        bool every = false; // the slots hold every error of the one set
        if (dynamic_slot_bytes > 0 && !record && dn > 0) {
            // the neurons with an error, as many as the bytes of the generators allow
            const auto with = int64_t(reach.greater(reach.zeros_like()).sum(1).max().item());
            const int64_t room = dynamic_slot_bytes / (8 * B * n) - G.shape()[1];
            dn = std::max<int64_t>(0, std::min({dn, with, room}));
            every = B == 1 && dn == with;
        }
        // no slot: every error into the interval center; else the slots' neurons by the order
        if (dn == 0) {
            dr = dr.defined() ? dr + reach : reach;
        } else {
            Tensor neurons;
            if (dn == n || approx_error_order == "sequential") {
                neurons =
                    reach.arange_like(n).slice(0, 0, dn).reshape({1, dn}).broadcast_to({B, dn});
            } else if (every) {
                // the neurons with an error in their order: the sums are those of all slots
                const std::vector<int64_t> with =
                    reach.squeeze(0).greater(reach.zeros_like({1})).nonzero();
                std::vector<double> index(with.size());
                std::transform(with.begin(), with.end(), index.begin(),
                               [](int64_t i) { return double(i); });
                neurons = Tensor::like(reach, index, {1, dn});
            } else if (approx_error_order == "length" ||
                       approx_error_order == "sensitivity*length") {
                const bool sens = approx_error_order == "sensitivity*length" && layer_sens &&
                                  (*layer_sens)[k].defined();
                Tensor score = sens ? reach.multiply((*layer_sens)[k]) : reach;
                if (split) { // a neuron held at least 0 has no error: behind all others
                    const Tensor on = priv_held_positive(first_ids[k], l, splits);
                    score = Tensor::where(on, score.full_like({1}, -1.0), score);
                }
                neurons = score.detach().argsort(1, true).slice(1, 0, dn);
            } else {
                CORA_FAIL(Error::wrong_field_value,
                          "the approx_error_order '" + approx_error_order +
                              "' is unknown; use 'length', 'sensitivity*length' or 'sequential'");
            }
            // the generators of the slot neurons, the rest of the errors in dr
            const Tensor values = dn == n ? reach : reach.take_along_axis(neurons, 1);
            const bool defer =
                !record && k + 1 < W.size() && sources[k + 1] == int64_t(k) && !kept[k + 1];
            const Tensor hot = defer && dn == n ? Tensor() : priv_onehot(neurons, n);
            if (defer) {
                pending_values = values;
                pending_neurons = neurons;
                pending_all = dn == n;
                pending_radius = reach;
            } else {
                G = Tensor::concat({G, hot.multiply(values.expand_dims(-1))}, 1);
            }
            if (dn < n) {
                const Tensor rest = reach.multiply(1.0 - hot.max(1));
                dr = dr.defined() ? dr + rest : rest;
            }
            rec.slot_neurons = neurons;
            rec.slot_values = values;
        }
        // the sum of the radii is at most the sizes behind `turned`: it is added last
        if (outward) {
            dr = dr.defined() ? dr + turned : turned;
        }
        if (record) {
            // the layer's output set, for the ReLU rows
            rec.c_out = c;
            rec.dr_out = dr;
            rec.G_out = G;
            out.layers.push_back(rec);
        }
        if (!chain && kept[k + 1]) {
            states[k + 1] = {c, dr, G};
        }
    }

    // 11. the output's center, radius and generators
    out.c = c;
    out.dr = dr;
    out.G = G;

    // 12. the propagation
    return out;
}


// The net of a batch ------------------------------------------------------------------------------

// NOLINT(length): one statement per member of the net
ZonoNet priv_batch_net(const NeuralNetwork &nn, int64_t q, const ZonotopeBatchOptions &options) {
    // 1. every input generator is a factor of the batch (the net would clamp q to the inputs)
    ZonoNet zono(nn, double(q), options.num_approx_err, options.poly_method,
                 options.approx_error_order);
    zono.q0 = zono.q = q;

    // 2. the factors with the slots of every layer
    for (const int64_t slots : zono.slots) {
        zono.q += slots;
    }

    // 3. the options' held lines
    zono.hold_lines = options.hold_lines;

    // 4. the net
    return zono;
}


} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
