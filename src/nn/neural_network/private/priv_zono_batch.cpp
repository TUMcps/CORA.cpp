// priv_zono_batch - batched zonotopes through a dense network: slots, interval
// center, factors
//
// See priv_zono_batch.h. The order of the operations of a layer is that of the
// proved Layer.activation (as in evaluate.cpp): the bounds as the interval of a
// zonotope, the line, the slope map with + 0.0 (a zero slope makes -0 +0), and
// the interval enclosure of the offset and the error. Without a record the
// error rows v_i e_j of a layer wait for the next linear map, which makes them
// v_i times the row j of W: no (B, dn, n) block and no product with it.
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Set-based training for neural
//    network verification",
//        Transactions on Machine Learning Research, 2025.
//    [2] G. Singh, T. Gehr, M. Mirman, M. Puschel, M. Vechev. "Fast and
//    effective robustness
//        certification", NeurIPS 2018.
//    [3] N. Kochdumper, C. Schilling, M. Althoff, S. Bak. "Open- and
//    closed-loop neural network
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

// ----------------------------------------  BEGIN CODE
// ---------------------------------------- //

#include "nn/neural_network/private/priv_zono_batch.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_layers.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY
// ----------------------------------------- //

namespace {
// Slots and indices
// -------------------------------------------------------------------------------

/// The slots of a count option (inf is every one).
int64_t aux_count(double option, int64_t n) {
    return std::isinf(option) ? n : std::min<int64_t>(n, int64_t(option));
}

/// G (B, q, n) with zero rows up to `rows` (a graph's earlier source has fewer
/// factors).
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

// The activations
// ---------------------------------------------------------------------------------

/// The activation at the points (evaluate.cpp's).
Tensor aux_apply(Activation activation, const Tensor &x) { return priv_apply(activation, x); }

// The intervals of the sources
// --------------------------------------------------------------------

/// Whether layer k's bounds take the interval enclosure of the layer it reads
/// alone: a reciprocal (a softmax's sums of exps), 1 / x (sums of cubes) or x^3
/// (of ReLUs).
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

/// The output interval of a rising activation layer (exp, x^3, ReLU) at its
/// clamped bounds [lc, uc].
std::pair<Tensor, Tensor> aux_range(Activation a, const Tensor &lc, const Tensor &uc) {
    if (a == Activation::exp) {
        return {lc.exp(), uc.exp()};
    }
    if (a == Activation::cube) {
        return {lc.square().multiply(lc), uc.square().multiply(uc)};
    }
    return {lc.maximum(0.0), uc.maximum(0.0)};
}

/// The interval [lo, hi] (B, n_in) through layer k's map: its center's image +-
/// |W| times its radius, widened by the rounding (n_in + 4 ulps of the largest
/// term).
std::pair<Tensor, Tensor> aux_box_image(const ZonoNet &net, std::size_t k, const Tensor &lo,
                                        const Tensor &hi) {
    const Tensor mid = (lo + hi) * 0.5, rad = (hi - lo) * 0.5;
    const Tensor c = net.map(k, mid) + net.b[k], r = net.map_abs(k, rad);
    const double ulps = double(net.maps[k].inputs() + 4) * machine_eps(lo.dtype());
    const Tensor w = r + (net.map_abs(k, mid.abs()) + net.b[k].abs() + r) * ulps;
    return {c - w, c + w};
}

// The reverse pass
// --------------------------------------------------------------------------------

/// The derivative of the activation at the points as a slope (priv_derivative).
Tensor aux_derivative(Activation activation, const Tensor &x) {
    return priv_derivative(activation, x);
}

/// A ReLU's line: m = u / w, offset and radius -u l / (2 w), w = u - l;
/// derivatives in p = u / w, n = -l / w (dm/dl = p / w, do/dl = -p^2 / 2, ...)
/// avoid w^2, which underflows in float32; w is floored at the dtype's least
/// normal so that 1 / w stays finite.
LineJacobian aux_relu_jacobian(const Tensor &l, const Tensor &u) {
    const Tensor zero = l.zeros_like();
    const Tensor cross = u.greater(zero).multiply(l.less(zero));
    const Tensor w = Tensor::where(cross, u - l, l.ones_like()).maximum(least_normal(l.dtype()));
    const Tensor p = u.divide(w), n = l.negative().divide(w);
    const Tensor m_l = Tensor::where(cross, p.divide(w), zero);
    const Tensor m_u = Tensor::where(cross, n.divide(w), zero);
    const Tensor o_l = Tensor::where(cross, p.square() * -0.5, zero);
    const Tensor o_u = Tensor::where(cross, n.square() * 0.5, zero);
    return {m_l, m_u, o_l, o_u, o_l, o_u};
}

/// The partial derivatives of priv_verify_line in l and u.
LineJacobian aux_line_jacobian(Activation activation, const Tensor &l, const Tensor &u,
                               const std::string &poly_method) {
    if (activation == Activation::relu) {
        return aux_relu_jacobian(l, u);
    }
    return priv_other_jacobian(activation, l, u, poly_method);
}

/// Where -a l is the larger end of relu(x) - a x over [l, u].
Tensor aux_alpha_left(const Tensor &l, const Tensor &u, const Tensor &a) {
    return a.multiply(l).negative().greater_equal(u - a.multiply(u));
}

/// The partial derivatives of priv_alpha_line in l and u: the slope is held, h
/// / 2 moves with the larger end.
LineJacobian aux_alpha_jacobian(const LineJacobian &base, const Tensor &l, const Tensor &u,
                                const Tensor &a) {
    const Tensor cross = priv_crossing(l, u), left = aux_alpha_left(l, u, a);
    const Tensor zero = l.zeros_like();
    const Tensor h_l = Tensor::where(left, a.negative(), zero) * 0.5;
    const Tensor h_u = Tensor::where(left, zero, 1.0 - a) * 0.5;
    return {Tensor::where(cross, zero, base.m_l), Tensor::where(cross, zero, base.m_u),
            Tensor::where(cross, h_l, base.o_l),  Tensor::where(cross, h_u, base.o_u),
            Tensor::where(cross, h_l, base.r_l),  Tensor::where(cross, h_u, base.r_u)};
}

/// The gradients with the slopes held: the F-radius is linear in each
/// generator's value.
Tensor aux_held_gradients(ZonoPropagation &out, const ZonoInput &in) {
    // the squared length of every generator row and the F-radius of the output
    const Tensor rows = out.G.square().sum(-1);
    const Tensor frad = (rows.sum(-1, true) + numerics::kFradSmoothing).sqrt();
    const auto gradient = [&](int64_t start, const Tensor &values) {
        const int64_t count = values.shape()[1];
        const Tensor part = rows.slice(1, start, start + count);
        const Tensor zero = values.zeros_like();
        return Tensor::where(values.equal(zero), zero, part.divide(values.multiply(frad)));
    };
    const int64_t q0 = in.values.shape()[1];
    int64_t start = q0;
    for (ZonoLayerRecord &rec : out.layers) {
        const int64_t n = rec.l.shape()[1];
        if (!rec.slot_values.defined()) {
            rec.grad = rec.l.zeros_like();
            continue;
        }
        // the gradient of each slot, scattered to its neuron
        const Tensor g = gradient(start, rec.slot_values);
        rec.grad = priv_onehot(rec.slot_neurons, n).multiply(g.expand_dims(-1)).sum(1);
        start += rec.slot_values.shape()[1];
    }
    return gradient(0, in.values);
}

/// The reverse pass from the output's derivatives (g_c, g_gen, g_dr) to the
/// input's generator rows (B, q0, n0), c_in its center, each record's
/// slot_grads, g_alpha where alpha holds the slopes; held: the lines are fixed.
Tensor aux_reverse(const ZonoPropagation &out, const ZonoNet &net, const Tensor &splits, Tensor g_c,
                   Tensor g_gen, Tensor g_dr, const std::vector<Tensor> *alpha,
                   std::vector<Tensor> *g_alpha, std::vector<Tensor> *slot_grads, bool need_input,
                   bool held = false, Tensor *c_in = nullptr, WeightGradients *weights = nullptr) {
    // the factor rows of each output (rows[j + 1]; 0: the input), from the
    // output's back
    const std::size_t L = net.W.size();
    if (weights) {
        weights->W.assign(L, Tensor());
        weights->b.assign(L, Tensor());
    }
    std::vector<int64_t> rows(L + 1);
    rows[L] = g_gen.shape()[1];
    for (std::size_t k = L, i = out.layers.size(); k-- > 0;) {
        // the slots that layer k added
        int64_t added = 0;
        if (net.activations[k] != Activation::identity) {
            const ZonoLayerRecord &rec = out.layers[--i];
            if (rec.slot_values.defined()) {
                added = rec.slot_values.shape()[1];
            }
        }
        rows[k] = rows[k + 1] - added;
    }
    // each output's gradients, summed over the layers that read it
    struct Grad {
        Tensor c, gen, dr;
    };
    std::vector<Grad> acc(L + 1);
    acc[L] = {std::move(g_c), std::move(g_gen), std::move(g_dr)};
    const auto add = [&](int64_t j, const Tensor &c, const Tensor &gen, const Tensor &dr) {
        Grad &a = acc[std::size_t(j + 1)];
        const auto sum = [](Tensor &t, const Tensor &v) {
            if (v.defined()) {
                t = t.defined() ? t + v : v;
            }
        };
        sum(a.c, c);
        sum(a.gen, gen);
        sum(a.dr, dr);
    };
    // from the last layer back: the activation, then the linear maps
    std::size_t next = out.layers.size();
    for (std::size_t k = L; k-- > 0;) {
        check_deadline(net.deadline);
        g_c = std::move(acc[k + 1].c);
        g_gen = std::move(acc[k + 1].gen);
        g_dr = std::move(acc[k + 1].dr);
        if (net.activations[k] != Activation::identity) {
            const ZonoLayerRecord &rec = out.layers[--next];
            const Tensor &c1 = rec.c_in, &G1 = rec.G_in, &dr1 = rec.dr_in;
            const int64_t n = rec.l.shape()[1], qk = G1.shape()[1];
            // the errors: the slot generators' values and the rest in dr are the
            // reach
            Tensor g_reach;
            if (rec.slot_values.defined()) {
                const Tensor &neurons = rec.slot_neurons;
                const int64_t dn = neurons.shape()[1];
                const Tensor hot = priv_onehot(neurons, n);
                const Tensor gv = g_gen.slice(1, qk, qk + dn)
                                      .take_along_axis(neurons.expand_dims(-1), 2)
                                      .squeeze(-1);
                g_reach = hot.multiply(gv.expand_dims(-1)).sum(1);
                if (slot_grads) {
                    (*slot_grads)[next] = g_reach;
                }
                if (dn < n && g_dr.defined()) {
                    g_reach = g_reach + g_dr.multiply(1.0 - hot.max(1));
                }
                g_gen = g_gen.slice(1, 0, qk);
            } else {
                if (slot_grads) {
                    (*slot_grads)[next] = rec.l.zeros_like();
                }
                g_reach = g_dr.defined() ? g_dr : rec.l.zeros_like();
            }
            // the line at the clamped bounds; c2 = m c1 + o, G2 = m G1, dr2 = |m| dr1
            // + reach
            const ClampJacobian cl = priv_clamp_jacobian(rec.first_id, rec.l, rec.u, splits);
            const Activation act = net.activations[k];
            PrivLine line = priv_layer_line(net, k, c1, G1, dr1, cl.lc, cl.uc);
            LineJacobian J = aux_line_jacobian(net.activations[k], cl.lc, cl.uc, net.poly_method);
            const Tensor *a = priv_alpha_of(net, alpha, k);
            if (a) {
                line = priv_alpha_line(line, cl.lc, cl.uc, *a);
                J = aux_alpha_jacobian(J, cl.lc, cl.uc, *a);
            }
            const Tensor &m = line.slope;
            if (act == Activation::product || held) {
                // held slopes ([c_b; c_a] of a product): c2, G2, dr2 (by |m|) linear in
                // c1, G1, dr1
                g_c = priv_slope_times_t(act, m, g_c);
                g_gen = priv_slope_times_t(act, m.expand_dims(1), g_gen);
                g_dr = dr1.defined() ? priv_slope_times_t(act, priv_abs_slope(m), g_dr) : Tensor();
            } else {
                // dr2 = |m| dr1: its gradient in m has the sign of m (+ at 0, as for a
                // ReLU)
                const Tensor sign_m =
                    Tensor::where(m.less(m.zeros_like()), -m.ones_like(), m.ones_like());
                Tensor g_m = g_c.multiply(c1) + g_gen.multiply(G1).sum(1);
                if (dr1.defined()) {
                    g_m = g_m + g_dr.multiply(dr1).multiply(sign_m);
                }
                if (a) {
                    // the slope's own gradient: c2, G2, dr2 through m, offset and reach
                    // through h
                    const Tensor zero = rec.l.zeros_like();
                    const Tensor left = aux_alpha_left(cl.lc, cl.uc, *a);
                    const Tensor h_a = Tensor::where(left, cl.lc.negative(), cl.uc.negative());
                    (*g_alpha)[k] = Tensor::where(priv_crossing(cl.lc, cl.uc),
                                                  g_m + (g_c + g_reach).multiply(h_a) * 0.5, zero);
                }
                const Tensor g_lc =
                    g_m.multiply(J.m_l) + g_c.multiply(J.o_l) + g_reach.multiply(J.r_l);
                const Tensor g_uc =
                    g_m.multiply(J.m_u) + g_c.multiply(J.o_u) + g_reach.multiply(J.r_u);
                Tensor g_l = g_lc.multiply(cl.lc_l) + g_uc.multiply(cl.uc_l);
                Tensor g_u = g_lc.multiply(cl.lc_u) + g_uc.multiply(cl.uc_u);
                // a given bound that replaced the zonotope's does not move with the set
                if (rec.held_l.defined()) {
                    g_l = g_l.multiply(1.0 - rec.held_l);
                    g_u = g_u.multiply(1.0 - rec.held_u);
                }
                // l = c1 - sum |G1| - dr1, u = c1 + sum |G1| + dr1
                const Tensor g_rad = g_u - g_l;
                // the center, the generators and the radius of the input of the line
                g_c = g_c.multiply(m) + g_l + g_u;
                g_gen = m.expand_dims(1).multiply(g_gen) + G1.sign().multiply(g_rad.expand_dims(1));
                g_dr = dr1.defined() ? g_dr.multiply(priv_abs_slope(m)) + g_rad : Tensor();
            }
        }
        // the weights' gradients: the layer output's gradients times the set that
        // entered it
        if (weights) {
            const std::size_t i = k;
            Tensor d_w = g_c.matrix_transpose().matmul(out.in_c[i]);
            d_w = d_w + g_gen.matrix_transpose().matmul(out.in_G[i]).sum(0);
            if (out.in_dr[i].defined() && g_dr.defined()) {
                d_w = d_w + g_dr.matrix_transpose().matmul(out.in_dr[i]).multiply(net.WT[k].sign());
            }
            weights->W[i] = d_w;
            weights->b[i] = g_c.sum(0);
        }
        // back to the inputs: a source's own factor rows (the input's center and
        // radii unused)
        const auto back = [&](int64_t j, const auto &map, const auto &map_abs) {
            // the factor rows of the source, and the gradients through its map
            const int64_t r = rows[std::size_t(j + 1)];
            const Tensor gen = r < g_gen.shape()[1] ? g_gen.slice(1, 0, r) : g_gen;
            if (j < 0) {
                if (need_input) {
                    add(j, c_in ? map(g_c) : Tensor(), map(gen), Tensor());
                }
                return;
            }
            add(j, map(g_c), map(gen), g_dr.defined() ? map_abs(g_dr) : Tensor());
        };
        for (std::size_t i = 0; i < net.residuals[k].size(); ++i) {
            back(
                net.residuals[k][i].source,
                [&](const Tensor &x) { return net.residual(k, i, x, false, true); },
                [&](const Tensor &x) { return net.residual(k, i, x, true, true); });
        }
        back(
            net.sources[k], [&](const Tensor &x) { return net.map_t(k, x); },
            [&](const Tensor &x) { return net.map_abs_t(k, x); });
    }
    if (c_in) {
        *c_in = acc[0].c;
    }
    return acc[0].gen;
}

} // namespace

// ===========================================  MAIN
// =========================================== //

// The lines and intervals of a layer
// --------------------------------------------------------------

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
    // 1. a product's line from the set itself, the others' from the bounds
    if (net.activations[k] == Activation::product) {
        return priv_product_line(c, G, dr);
    }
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
    // 1. -chord l alone can fall below relu(u) = u once the slope is rounded: the
    // larger of the two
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

// The network
// -------------------------------------------------------------------------------------

// NOLINT(length): one statement per member, and the loops over the layers
ZonoNet::ZonoNet(const NeuralNetwork &net, double num_init_gens, double num_approx_err,
                 std::string poly_method_, std::string approx_error_order_)
    : activations(net.pairs().activations), poly_method(std::move(poly_method_)),
      approx_error_order(std::move(approx_error_order_)) {
    // 1. the dimensions, and the loop's counters: the next neuron id, the widest
    // layer
    n0 = net.input_dim();
    num_outputs = net.output_dim();
    int64_t id = 1, widest = 0;

    // 2. each layer: its map, its place in the graph and its slots
    for (std::size_t k = 0; k < net.pairs().layers.size(); ++k) {
        const Layer &layer = net.pairs().layers[k];
        // the transposed weights for the rows; a convolution or a gather keeps its
        // plan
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

    // 3. a chain reads each output once; kept: outputs another layer reads; no
    // softmax yet
    chain = net.is_chain();
    kept.assign(sources.size() + 1, false);
    softmax.assign(sources.size(), false);

    // 4. mark the outputs that a layer other than the next reads, as a source or
    // a residual
    for (std::size_t k = 0; k < sources.size(); ++k) {
        if (sources[k] != int64_t(k) - 1) {
            kept[std::size_t(sources[k] + 1)] = true;
        }
        for (const Residual &r : residuals[k]) {
            kept[std::size_t(r.source + 1)] = true;
        }
    }

    // 5. a softmax: a reciprocal of nonnegative sums of the exps of the layer
    // before alone
    for (std::size_t k = 1; k < sources.size(); ++k) {
        softmax[k] = activations[k] == Activation::reciprocal &&
                     activations[k - 1] == Activation::exp && sources[k] == int64_t(k) - 1 &&
                     residuals[k].empty() && !kept[k] && maps[k].nonnegative() &&
                     (b[k].numel() == 0 || b[k].reshape({b[k].numel()}).min(0).item() >= 0);
    }

    // 6. the input generators, the number of neurons, and the factors that start
    // with them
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

// The linear maps
// ---------------------------------------------------------------------------------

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

// The graph
// ---------------------------------------------------------------------------------------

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
    // 1. the source's map of its output, plus the bias (before the residuals, as
    // CORALean)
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
        // the layer's linear part and activation; an output no later layer reads is
        // dropped
        outs.push_back(aux_apply(activations[k], linear(k, outs)));
        if (!kept[k]) {
            outs[k] = Tensor();
        }
    }

    // 3. the last layer's output
    return outs.back();
}

// Sets
// --------------------------------------------------------------------------------------------

// NOLINT(length): one statement per member of the zonotope
ZonoInput ZonoNet::input_zonotope(const Tensor &x, const Tensor &r, const Tensor &dims_) const {
    // 1. the generators' dimensions (the first q0, or given), their values and
    // one-hot rows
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

// The propagation
// ---------------------------------------------------------------------------------

/// The generators that an unrecorded pass with dynamic slots maps at once.
constexpr int64_t kLeanRows = 16;

// NOLINT(length): the layers' propagation, which holds the set and the record
// across layers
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

    // 3. whether there are splits; pending errors (no record: diagonal until the
    // next linear map)
    const bool split = splits.defined() && splits.shape()[1] > 0;
    Tensor pending_values, pending_neurons;
    bool pending_all = false;

    // 4. the pending errors as rows of the next layer's map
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
        // + 0.0: the product's zero is +0, as the sum of the block's row with zeros
        // is
        return pending_values.expand_dims(-1).multiply(rows) + 0.0;
    };

    // 5. a graph's outputs that more than the next layer read (states[j + 1]; 0:
    // the input)
    struct State {
        Tensor c, dr, G;
    };
    std::vector<State> states(chain ? 0 : W.size() + 1);

    // 6. the graph's states start with the input
    if (!chain) {
        states[0] = {c, dr, G};
    }

    // 7. a layer's output interval at its clamped bounds, for a sole reader
    // (aux_reads_range)
    std::vector<std::pair<Tensor, Tensor>> ranges(W.size());
    std::vector<bool> range_read(W.size(), false);

    // 8. the layers whose output interval a later layer reads
    for (std::size_t k = 0; k < W.size(); ++k) {
        if (aux_reads_range(*this, k)) {
            range_read[std::size_t(sources[k])] = true;
        }
    }

    // 9. the layers in turn: the linear layer, the activation's lines and the new
    // error generators
    for (std::size_t k = 0; k < W.size(); ++k) {
        check_deadline(deadline);
        // the linear layer, exactly; an earlier source's rows are the first factors
        // of all so far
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
        }
        if (activations[k] == Activation::identity) {
            if (!chain && kept[k + 1]) {
                states[k + 1] = {c, dr, G};
            }
            continue;
        }
        // the bounds of every neuron (CORALean's interval of a zonotope), then the
        // split clamps
        const Tensor r = G.abs().sum(1);
        const Tensor mid = c + 0.0;
        Tensor l = (mid - 0.0) - r, u = (mid + 0.0) + r;
        if (dr.defined()) {
            l = l - dr;
            u = u + dr;
        }
        // no bound beyond the float range: a NaN is on no side of 0 and would pass
        // as stable
        l = priv_sure_lower(l);
        u = priv_sure_lower(u.negative()).negative();
        if (aux_reads_range(*this, k)) {
            // also in the image of the source's interval (sums of exps >= 1, cubes of
            // ReLUs >= 0)
            const auto &range = ranges[std::size_t(sources[k])];
            const auto [lo, hi] = aux_box_image(*this, k, range.first, range.second);
            l = l.maximum(lo);
            u = u.minimum(hi).maximum(l);
        }
        // given sound bounds: the intersection (where it is not empty after the
        // rounding)
        Tensor held_l, held_u;
        if (bounds && k < bounds->l.size() && bounds->l[k].defined()) {
            const Tensor &gl = bounds->l[k], &gu = bounds->u[k];
            const Tensor ok = l.maximum(gl).less_equal(u.minimum(gu));
            held_l = ok.multiply(gl.greater(l));
            held_u = ok.multiply(gu.less(u));
            l = Tensor::where(held_l, gl, l);
            u = Tensor::where(held_u, gu, u);
        }
        const auto [lc, uc] = split ? clamp(first_ids[k], l, u, splits) : std::pair{l, u};
        if (range_read[k]) {
            ranges[k] = aux_range(activations[k], lc, uc);
        }
        // held lines: constants for autograd (CORA's exact_backprop false), the
        // same values
        const auto held = [&](const Tensor &t) {
            return hold_lines && t.defined() ? t.detach() : t;
        };
        PrivLine line = priv_layer_line(*this, k, held(c), held(G), held(dr), held(lc), held(uc));
        if (const Tensor *a = priv_alpha_of(*this, alpha, k)) {
            line = priv_alpha_line(line, lc, uc, *a);
        }
        line = {held(line.slope), held(line.offset), held(line.radius)};
        // CORALean's Layer.activation: the slope map, the interval of the offset
        // and the error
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
        c = priv_slope_times(act, line.slope, c) + 0.0 + middle;
        G = priv_slope_times(act, line.slope.expand_dims(1), G) + 0.0;
        if (dr.defined()) {
            dr = priv_slope_times(act, priv_abs_slope(line.slope), dr);
        }
        // the errors: a generator per slot neuron, the rest into the interval
        // center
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
        // no slot: every error into the interval center; else the slots' neurons by
        // the order
        if (dn == 0) {
            dr = dr.defined() ? dr + reach : reach;
        } else {
            Tensor neurons;
            if (dn == n || approx_error_order == "sequential") {
                neurons =
                    reach.arange_like(n).slice(0, 0, dn).reshape({1, dn}).broadcast_to({B, dn});
            } else if (every) {
                // the neurons with an error in their order: the sums are those of all
                // slots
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
                              "' is unknown; use 'length', 'sensitivity*length' or "
                              "'sequential'");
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

    // 10. the output's center, radius and generators
    out.c = c;
    out.dr = dr;
    out.G = G;

    // 11. the propagation
    return out;
}

// The net of a batch
// ------------------------------------------------------------------------------

// NOLINT(length): one statement per member of the net
ZonoNet priv_batch_net(const NeuralNetwork &nn, int64_t q, const ZonotopeBatchOptions &options) {
    // 1. every input generator is a factor of the batch (the net would clamp q to
    // the inputs)
    ZonoNet zono(nn, double(q), options.num_approx_err, options.poly_method,
                 options.approx_error_order);
    zono.q0 = zono.q = q;
    int64_t widest = 0;

    // 2. the factors with the slots of every layer, and the widest activation
    // layer
    for (std::size_t k = 0; k < nn.pairs().layers.size(); ++k) {
        zono.q += zono.slots[k];
        if (nn.pairs().activations[k] != Activation::identity) {
            widest = std::max(widest, zono.widths[k]);
        }
    }

    // 3. an error without a generator goes to the interval center; the options'
    // held lines
    zono.interval_center =
        std::isfinite(options.num_approx_err) && int64_t(options.num_approx_err) < widest;
    zono.hold_lines = options.hold_lines;

    // 4. the net
    return zono;
}

// The line at a slope
// -----------------------------------------------------------------------------

const Tensor *priv_alpha_of(const ZonoNet &net, const std::vector<Tensor> *alpha, std::size_t k) {
    // 1. no slopes of the layer
    if (!alpha || k >= alpha->size() || !(*alpha)[k].defined()) {
        return nullptr;
    }

    // 2. a ReLU's slopes alone
    return net.activations[k] == Activation::relu ? &(*alpha)[k] : nullptr;
}

PrivLine priv_alpha_line(const PrivLine &base, const Tensor &l, const Tensor &u, const Tensor &a) {
    // 1. where the neuron crosses zero, and half the height of the strip
    const Tensor cross = priv_crossing(l, u);
    const Tensor half = a.multiply(l).negative().maximum(u - a.multiply(u)) * 0.5;

    // 2. the line at the slope a there, the given one elsewhere
    return {Tensor::where(cross, a, base.slope), Tensor::where(cross, half, base.offset),
            Tensor::where(cross, half, base.radius)};
}

std::vector<Tensor> priv_alpha_start(const ZonoPropagation &out, const ZonoNet &net,
                                     const Tensor &splits) {
    // 1. the slopes per layer
    std::vector<Tensor> alpha(net.W.size());

    // 2. each ReLU layer's start: the chord's slope u / (u - l) where the neuron
    // crosses zero
    for (const ZonoLayerRecord &rec : out.layers) {
        const auto k = std::size_t(rec.index);
        if (net.activations[k] != Activation::relu) {
            continue;
        }
        const bool split = splits.defined() && splits.shape()[1] > 0;
        const auto [lc, uc] =
            split ? net.clamp(rec.first_id, rec.l, rec.u, splits) : std::pair{rec.l, rec.u};
        // the chord's slope if crossing, else 0 or 1, where a later step may make
        // the neuron cross
        const Tensor cross = priv_crossing(lc, uc);
        const Tensor fixed = uc.greater(uc.zeros_like()).multiply(1.0 - cross);
        alpha[k] = Tensor::where(cross, uc.divide((uc - lc).maximum(numerics::kTiny)), fixed);
    }

    // 3. the slopes
    return alpha;
}

// The steps
// ---------------------------------------------------------------------------------------

// NOLINT(length): the ascent of the slopes, which holds the lines across steps
Tensor priv_backward_alpha(const ZonoPropagation &out, const ZonoNet &net, const Tensor &splits,
                           const Tensor &x, const Tensor &rad, const Tensor &rows,
                           int64_t iterations, double step, double deadline) {
    // 1. the numbers of sets and rows, whether there are splits, and Adam's
    // constants
    const int64_t B = x.shape()[0], R = rows.shape()[0];
    const bool split = splits.defined() && splits.shape()[1] > 0;
    constexpr double kB1 = 0.9, kB2 = 0.999;

    // 2. per activation layer the lines at the clamped bounds, a ReLU's lower
    // slope free
    struct Lines {
        Tensor sl, su, bl, bu, cross;
    };
    std::vector<Lines> lines(net.W.size());
    std::vector<Tensor> alpha(net.W.size()), m1(net.W.size()), m2(net.W.size());

    // 3. the next record, counted from the last
    std::size_t next = out.layers.size();

    // 4. the lines of each activation layer, from the last
    for (std::size_t k = net.W.size(); k-- > 0;) {
        if (net.activations[k] == Activation::identity) {
            continue;
        }
        const ZonoLayerRecord &rec = out.layers[--next];
        const auto [lc, uc] =
            split ? net.clamp(rec.first_id, rec.l, rec.u, splits) : std::pair{rec.l, rec.u};
        Lines &L = lines[k];
        if (net.activations[k] == Activation::relu) {
            // the chord above where the neuron crosses zero, the identity or zero
            // elsewhere
            const Tensor zero = lc.zeros_like(), on = lc.greater_equal(zero);
            L.cross = priv_crossing(lc, uc);
            const Tensor chord = uc.divide((uc - lc).maximum(numerics::kTiny));
            L.su = Tensor::where(L.cross, chord, on).expand_dims(1);
            L.bu =
                Tensor::where(L.cross, priv_relu_chord_offset(lc, uc, chord), zero).expand_dims(1);
            L.sl = Tensor::where(L.cross, zero, on).expand_dims(1);
            L.bl = zero.expand_dims(1);
            // CROWN's start: 1 where u > -l, per row
            alpha[k] =
                uc.greater(lc.negative()).expand_dims(1).broadcast_to({B, R, lc.shape()[1]}) + 0.0;
            L.cross = L.cross.expand_dims(1);
        } else {
            const PrivLine line = priv_layer_line(net, k, rec.c_in, rec.G_in, rec.dr_in, lc, uc);
            L.sl = L.su = line.slope.expand_dims(1);
            L.bl = (line.offset - line.radius).expand_dims(1);
            L.bu = (line.offset + line.radius).expand_dims(1);
        }
    }

    // 5. the rows at the output, the input interval, the best bound so far, and
    // Adam's constants
    const Tensor lam0 = rows.expand_dims(0).broadcast_to({B, R, rows.shape()[1]});
    const Tensor xe = x.expand_dims(-1), re = rad.expand_dims(-1);
    Tensor best;

    // 6. the steps of the ascent: the backward pass, then the slopes' gradient by
    // the reverse
    for (int64_t t = 0; t <= iterations; ++t) {
        // the backward pass, keeping each layer's Lambda for the reverse (acc: each
        // output's)
        std::vector<Tensor> lams(net.W.size()), acc(net.W.size() + 1);
        acc.back() = lam0;
        Tensor constant = x.zeros_like({B, R});
        for (std::size_t k = net.W.size(); k-- > 0;) {
            // late: the best bound so far, none before the first pass
            if (best.defined() && now_seconds() >= std::min(deadline, net.deadline)) {
                // the best bound
                return best;
            }
            check_deadline(net.deadline);
            Tensor lam = std::move(acc[k + 1]);
            if (net.activations[k] != Activation::identity) {
                const Lines &L = lines[k];
                lams[k] = lam;
                const Tensor sl =
                    alpha[k].defined() ? Tensor::where(L.cross, alpha[k], L.sl) : L.sl;
                const Tensor pos = lam.maximum(0.0), neg = lam.minimum(0.0);
                constant = constant + pos.multiply(L.bl).sum(-1) + neg.multiply(L.bu).sum(-1);
                lam = net.activations[k] != Activation::product
                          ? pos.multiply(sl) + neg.multiply(L.su)
                          : priv_slope_times_t(Activation::product, L.su, lam);
            }
            // the bias, then back to the inputs
            constant = constant + lam.multiply(net.b[k]).sum(-1);
            net.linear_t(k, lam, acc);
        }
        // the bound over the input interval
        const Tensor &lam = acc[0];
        const Tensor value = priv_sure_lower(lam.matmul(xe).squeeze(-1) -
                                             lam.abs().matmul(re).squeeze(-1) + constant);
        best = best.defined() ? best.maximum(value) : value;
        // (every step's bound holds: the best so far at the deadline)
        if (t == iterations || now_seconds() >= std::min(deadline, net.deadline)) {
            break;
        }
        // reverse: d value / d Lambda from the input interval up, the slopes'
        // gradients on the way
        std::vector<Tensor> gs{x.expand_dims(1) - lam.sign().multiply(rad.expand_dims(1))};
        const double c1 = 1.0 - std::pow(kB1, double(t + 1)),
                     c2 = 1.0 - std::pow(kB2, double(t + 1));
        for (std::size_t k = 0; k < net.W.size(); ++k) {
            if (now_seconds() >= std::min(deadline, net.deadline)) {
                return best;
            }
            // through the linear layer: Lambda_k W_k, plus the bias
            Tensor g = net.linear(k, gs);
            if (net.activations[k] == Activation::identity) {
                gs.push_back(g);
                continue;
            }
            const Lines &L = lines[k];
            const Tensor &lk = lams[k];
            const Tensor pos = lk.greater(lk.zeros_like()), neg = lk.less(lk.zeros_like());
            const Tensor sl = alpha[k].defined() ? Tensor::where(L.cross, alpha[k], L.sl) : L.sl;
            if (alpha[k].defined()) {
                // Adam on the slopes in [0, 1]
                const Tensor ga =
                    Tensor::where(L.cross, g.multiply(lk.maximum(0.0)), g.zeros_like());
                m1[k] = m1[k].defined() ? m1[k] * kB1 + ga * (1.0 - kB1) : ga * (1.0 - kB1);
                const Tensor g2 = ga.square() * (1.0 - kB2);
                m2[k] = m2[k].defined() ? m2[k] * kB2 + g2 : g2;
                const Tensor move =
                    (m1[k] / c1).divide((m2[k] / c2).sqrt() + numerics::kAdamEpsilon);
                alpha[k] = (alpha[k] + move * step).maximum(0.0).minimum(1.0);
            }
            if (net.activations[k] != Activation::product) {
                gs.push_back(pos.multiply(g.multiply(sl) + L.bl) +
                             neg.multiply(g.multiply(L.su) + L.bu));
            } else {
                // a product's one slope: the line's map of g, then the offset of the
                // side
                const Tensor gm = priv_slope_times(Activation::product, L.su, g);
                gs.push_back(pos.multiply(gm + L.bl) + neg.multiply(gm + L.bu));
            }
        }
    }

    // 7. the best bound
    return best;
}

// The gradients
// -----------------------------------------------------------------------------------

Tensor priv_frad_gradients(ZonoPropagation &out, const ZonoInput &in, const ZonoNet &net,
                           const Tensor &splits, bool exact) {
    // 1. without exact the held gradients
    if (!exact) {
        return aux_held_gradients(out, in);
    }

    // 2. the norm of the output's generators, smoothed (dF / dG at the output)
    const Tensor frad = (out.G.square().sum(-1).sum(-1, true) + numerics::kFradSmoothing).sqrt();

    // 3. the reverse pass from the output, which sets each record's slot gradient
    std::vector<Tensor> slot_grads(out.layers.size());
    const Tensor g_gen = aux_reverse(
        out, net, splits, out.c.zeros_like(), out.G.divide(frad.expand_dims(-1)),
        out.dr.defined() ? out.dr.zeros_like() : Tensor(), nullptr, nullptr, &slot_grads, true);

    // 4. the slot gradients into the records
    for (std::size_t i = 0; i < out.layers.size(); ++i) {
        out.layers[i].grad = slot_grads[i];
    }

    // 5. the input's gradient at its generator dimensions
    return g_gen.take_along_axis(in.dims.expand_dims(-1), 2).squeeze(-1);
}

ZonotopeBatch priv_backprop_set(const ZonoPropagation &out, const ZonoNet &net, const Tensor &g_c,
                                const Tensor &g_gen, const Tensor &g_dr, bool exact,
                                WeightGradients *weights) {
    // 1. the reverse pass to the input's center and generators, the slopes held
    // or exact
    Tensor c_in;
    const Tensor G_in = aux_reverse(out, net, Tensor(), g_c, g_gen, g_dr, nullptr, nullptr, nullptr,
                                    true, !exact, &c_in, weights);
    return {c_in, G_in, Tensor()};
}

std::vector<Tensor> priv_alpha_gradients(const ZonoPropagation &out, const ZonoNet &net,
                                         const Tensor &splits, const std::vector<Tensor> &alpha,
                                         const Tensor &g_c, const Tensor &g_gen,
                                         const Tensor &g_dr) {
    // 1. the reverse pass without the input's gradient, which fills the slopes'
    // gradients
    std::vector<Tensor> g_alpha(net.W.size());
    aux_reverse(out, net, splits, g_c, g_gen, g_dr, &alpha, &g_alpha, nullptr, false);
    return g_alpha;
}

// The sensitivity
// ---------------------------------------------------------------------------------

// NOLINT(length): the forward and the backward pass over the layers
ZonoSensitivity ZonoNet::sensitivity(const Tensor &x) const {
    // 1. the inputs of the activations and the outputs of the layers, forward
    // from x
    std::vector<Tensor> pre, outs{x};

    // 2. each layer's input to its activation, and its output
    for (std::size_t k = 0; k < W.size(); ++k) {
        check_deadline(deadline);
        pre.push_back(linear(k, outs));
        outs.push_back(aux_apply(activations[k], pre.back()));
    }

    // 3. the number of rows, and the outputs' Jacobian back from the last layer
    // (summed)
    const int64_t B = x.shape()[0];
    std::vector<Tensor> acc(W.size() + 1);
    acc.back() = x.eye_like(num_outputs).broadcast_to({B, num_outputs, num_outputs});

    // 4. the sums and the maxima of |S| per layer
    ZonoSensitivity out;
    out.layer_sum.resize(W.size());
    out.layer_max.resize(W.size());

    // 5. back through the layers: the chain rule, each activation layer's sums
    // and maxima of |S|
    for (std::size_t k = W.size(); k-- > 0;) {
        check_deadline(deadline);
        Tensor S = std::move(acc[k + 1]);
        if (activations[k] != Activation::identity) {
            // through the activation's derivative, and the layer's sums and maxima of
            // |S|
            S = priv_slope_times_t(activations[k],
                                   aux_derivative(activations[k], pre[k]).expand_dims(1), S);
            const Tensor a = S.abs();
            out.layer_sum[k] = a.sum(1);
            out.layer_max[k] = a.maximum(numerics::kSensitivityFloor).max(1);
        }
        linear_t(k, S, acc);
    }

    // 6. the input's sensitivity: the largest |S| per input
    out.input = acc[0].abs().maximum(numerics::kSensitivityFloor).max(1);

    // 7. the Jacobian of the outputs in the input
    out.jacobian = acc[0];

    // 8. the sensitivities
    return out;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE
// ---------------------------------------- //
