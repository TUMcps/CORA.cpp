// priv_zono_gradients - the gradients of a recorded propagation of zonotopes, and the sensitivity
//
// The reverse pass of the propagation: of the F-radius for the heuristics of the splits, of a
// margin in the slopes of the lines, and of a loss in the input set for the training.
//
// See also: priv_zono_batch.h, priv_zono_batch.cpp

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/backpropZonotopeBatch.m
// CORA.cpp: coracpp/neuralNetwork/zonotope_gradients

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The derivatives of the lines --------------------------------------------------------------------

/// The derivative of the activation at the points as a slope (priv_derivative).
Tensor aux_derivative(Activation activation, const Tensor &x) {
    return priv_derivative(activation, x);
}

/// A ReLU's line: m = u / w, offset and radius -u l / (2 w), w = u - l; derivatives in p = u / w,
/// n = -l / w (dm/dl = p / w, do/dl = -p^2 / 2, ...) avoid w^2, which underflows in float32;
/// w is floored at the dtype's least normal so that 1 / w stays finite.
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

/// The partial derivatives of priv_alpha_line in l and u: the slope is held, h / 2 moves with the
/// larger end.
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


// The reverse passes ------------------------------------------------------------------------------

/// The gradients with the slopes held: the F-radius is linear in each generator's value.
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

/// The reverse pass from the output's derivatives (g_c, g_gen, g_dr) to the input's generator rows
/// (B, q0, n0), c_in its center, each record's slot_grads, g_alpha where alpha holds the slopes;
/// held: the lines are fixed.
Tensor aux_reverse(const ZonoPropagation &out, const ZonoNet &net, const Tensor &splits, Tensor g_c,
                   Tensor g_gen, Tensor g_dr, const std::vector<Tensor> *alpha,
                   std::vector<Tensor> *g_alpha, std::vector<Tensor> *slot_grads, bool need_input,
                   bool held = false, Tensor *c_in = nullptr, WeightGradients *weights = nullptr) {
    // the factor rows of each output (rows[j + 1]; 0: the input), from the output's back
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
            // the errors: the slot generators' values and the rest in dr are the reach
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
            // the line at the clamped bounds; c2 = m c1 + o, G2 = m G1, dr2 = |m| dr1 + reach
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
                // held slopes ([c_b; c_a] of a product): c2, G2, dr2 (by |m|) linear in c1, G1, dr1
                g_c = priv_slope_times_t(act, m, g_c);
                g_gen = priv_slope_times_t(act, m.expand_dims(1), g_gen);
                g_dr = dr1.defined() ? priv_slope_times_t(act, priv_abs_slope(m), g_dr) : Tensor();
            } else {
                // dr2 = |m| dr1: its gradient in m has the sign of m (+ at 0, as for a ReLU)
                const Tensor sign_m =
                    Tensor::where(m.less(m.zeros_like()), -m.ones_like(), m.ones_like());
                Tensor g_m = g_c.multiply(c1) + g_gen.multiply(G1).sum(1);
                if (dr1.defined()) {
                    g_m = g_m + g_dr.multiply(dr1).multiply(sign_m);
                }
                if (a) {
                    // the slope's own gradient: c2, G2, dr2 through m, offset and reach through h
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
        // the weights' gradients: the layer output's gradients times the set that entered it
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
        // back to the inputs: a source's own factor rows (the input's center and radii unused)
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


// ===========================================  MAIN  =========================================== //

// The gradients -----------------------------------------------------------------------------------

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
    // 1. the reverse pass to the input's center and generators, the slopes held or exact
    Tensor c_in;
    const Tensor G_in = aux_reverse(out, net, Tensor(), g_c, g_gen, g_dr, nullptr, nullptr, nullptr,
                                    true, !exact, &c_in, weights);
    return {c_in, G_in, Tensor()};
}

std::vector<Tensor> priv_alpha_gradients(const ZonoPropagation &out, const ZonoNet &net,
                                         const Tensor &splits, const std::vector<Tensor> &alpha,
                                         const Tensor &g_c, const Tensor &g_gen,
                                         const Tensor &g_dr) {
    // 1. the reverse pass without the input's gradient, which fills the slopes' gradients
    std::vector<Tensor> g_alpha(net.W.size());
    aux_reverse(out, net, splits, g_c, g_gen, g_dr, &alpha, &g_alpha, nullptr, false);
    return g_alpha;
}


// The sensitivity ---------------------------------------------------------------------------------

// NOLINT(length): the forward and the backward pass over the layers
ZonoSensitivity ZonoNet::sensitivity(const Tensor &x) const {
    // 1. the inputs of the activations and the outputs of the layers, forward from x
    std::vector<Tensor> pre, outs{x};

    // 2. each layer's input to its activation, and its output
    for (std::size_t k = 0; k < W.size(); ++k) {
        check_deadline(deadline);
        pre.push_back(linear(k, outs));
        outs.push_back(priv_apply(activations[k], pre.back()));
    }

    // 3. the number of rows, and the outputs' Jacobian back from the last layer (summed)
    const int64_t B = x.shape()[0];
    std::vector<Tensor> acc(W.size() + 1);
    acc.back() = x.eye_like(num_outputs).broadcast_to({B, num_outputs, num_outputs});

    // 4. the sums and the maxima of |S| per layer
    ZonoSensitivity out;
    out.layer_sum.resize(W.size());
    out.layer_max.resize(W.size());

    // 5. back through the layers: the chain rule, each activation layer's sums and maxima of |S|
    for (std::size_t k = W.size(); k-- > 0;) {
        check_deadline(deadline);
        Tensor S = std::move(acc[k + 1]);
        if (activations[k] != Activation::identity) {
            // through the activation's derivative, and the layer's sums and maxima of |S|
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

// ---------------------------------------  END OF CODE  ---------------------------------------- //
