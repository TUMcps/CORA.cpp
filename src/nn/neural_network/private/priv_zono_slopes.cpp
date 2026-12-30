// priv_zono_slopes - the lower slopes of the ReLUs' lines: their start, their line and their steps
//
// A ReLU that crosses zero has a line below for every slope in [0, 1]. The bound holds at each of
// them; the steps look for a better one and keep every row's best bound.
//
// See also: priv_zono_batch.h, priv_zono_batch.cpp

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's lines have fixed slopes
// CORA.cpp: coracpp/neuralNetwork/slope_steps

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_outward.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

// The line at a slope -----------------------------------------------------------------------------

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

    // 2. each ReLU layer's start: the chord's slope u / (u - l) where the neuron crosses zero
    for (const ZonoLayerRecord &rec : out.layers) {
        const auto k = std::size_t(rec.index);
        if (net.activations[k] != Activation::relu) {
            continue;
        }
        const auto [lc, uc] = net.clamp(rec.first_id, rec.l, rec.u, splits);
        // the chord's slope if crossing, else 0 or 1, where a later step may make the neuron cross
        const Tensor cross = priv_crossing(lc, uc);
        const Tensor fixed = uc.greater(uc.zeros_like()).multiply(1.0 - cross);
        alpha[k] = Tensor::where(cross, uc.divide((uc - lc).maximum(numerics::kTiny)), fixed);
    }

    // 3. the slopes
    return alpha;
}


// The steps ---------------------------------------------------------------------------------------

// NOLINT(length): the ascent of the slopes, which holds the lines across steps
Tensor priv_backward_alpha(const ZonoPropagation &out, const ZonoNet &net, const Tensor &splits,
                           const Tensor &x, const Tensor &rad, const Tensor &rows,
                           int64_t iterations, double step, double deadline) {
    // 1. the numbers of sets and rows, and Adam's constants
    const int64_t B = x.shape()[0], R = rows.shape()[0];
    constexpr double kB1 = 0.9, kB2 = 0.999;

    // 2. per activation layer the lines at the clamped bounds, a ReLU's lower slope free
    struct Lines {
        Tensor sl, su, bl, bu, cross;
    };
    std::vector<Lines> lines(net.W.size());
    std::vector<Tensor> alpha(net.W.size()), m1(net.W.size()), m2(net.W.size());

    // 3. the clamped bounds, and the next record, counted from the last
    std::vector<std::pair<Tensor, Tensor>> bounds(net.W.size());
    std::size_t next = out.layers.size();

    // 4. the lines of each activation layer, from the last
    for (std::size_t k = net.W.size(); k-- > 0;) {
        if (net.activations[k] == Activation::identity) {
            continue;
        }
        const ZonoLayerRecord &rec = out.layers[--next];
        const auto [lc, uc] = net.clamp(rec.first_id, rec.l, rec.u, splits);
        bounds[k] = {lc, uc};
        Lines &L = lines[k];
        if (net.activations[k] == Activation::relu) {
            // the chord above where the neuron crosses zero, the identity or zero elsewhere
            const Tensor zero = lc.zeros_like(), on = lc.greater_equal(zero);
            L.cross = priv_crossing(lc, uc);
            const Tensor chord = uc.divide((uc - lc).maximum(numerics::kTiny));
            L.su = Tensor::where(L.cross, chord, on).expand_dims(1);
            L.bu =
                Tensor::where(L.cross, priv_relu_chord_offset(lc, uc, chord), zero).expand_dims(1);
            if (net.outward) {
                L.bu = L.bu + priv_relu_ends_rounding(L.su.squeeze(1), lc, uc).expand_dims(1);
            }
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

    // 5. the rows at the output, the input interval, the best bound so far, and Adam's constants
    const Tensor lam0 = rows.expand_dims(0).broadcast_to({B, R, rows.shape()[1]});
    const Tensor xe = x.expand_dims(-1), re = rad.expand_dims(-1);
    Tensor best;

    // 6. the steps of the ascent: the backward pass, then the slopes' gradient by the reverse
    for (int64_t t = 0; t <= iterations; ++t) {
        // the backward pass, keeping each layer's Lambda for the reverse (acc: each output's)
        std::vector<Tensor> lams(net.W.size()), acc(net.W.size() + 1);
        acc.back() = lam0;
        Tensor constant = x.zeros_like({B, R});
        std::optional<PrivBackwardRounding> rounding;
        if (net.outward) {
            rounding.emplace(net, net.W.size(), x, rad, bounds);
        }
        for (std::size_t k = net.W.size(); k-- > 0;) {
            // late: the best bound so far, none before the end of the first pass
            if (!best.defined()) {
                check_deadline(net.deadline);
            } else if (now_seconds() >= std::min(deadline, net.deadline)) {
                return best;
            }
            Tensor lam = std::move(acc[k + 1]);
            if (net.activations[k] != Activation::identity) {
                const Lines &L = lines[k];
                lams[k] = lam;
                const Tensor sl =
                    alpha[k].defined() ? Tensor::where(L.cross, alpha[k], L.sl) : L.sl;
                const Tensor pos = lam.maximum(0.0), neg = lam.minimum(0.0);
                const Tensor below = pos.multiply(L.bl).sum(-1), above = neg.multiply(L.bu).sum(-1);
                constant = constant + below + above;
                if (rounding) {
                    // (every slope of a ReLU is in [0, 1])
                    const Tensor su = L.su.squeeze(1).abs();
                    rounding->activation(k, lam, su.maximum(L.cross.defined() ? 1.0 : 0.0),
                                         L.bl.abs().maximum(L.bu.abs()).squeeze(1), Tensor());
                    rounding->constant(below);
                    rounding->constant(above);
                }
                lam = net.activations[k] != Activation::product
                          ? pos.multiply(sl) + neg.multiply(L.su)
                          : priv_slope_times_t(Activation::product, L.su, lam);
            }
            // the bias, then back to the inputs
            const Tensor offset = lam.multiply(net.b[k]).sum(-1);
            constant = constant + offset;
            if (rounding) {
                rounding->linear(k, lam);
                rounding->constant(offset);
            }
            net.linear_t(k, lam, acc);
        }
        // the bound over the input interval
        const Tensor &lam = acc[0];
        Tensor value = lam.matmul(xe).squeeze(-1) - lam.abs().matmul(re).squeeze(-1) + constant;
        value = priv_sure_lower(rounding ? value - rounding->lost(lam) : value);
        best = best.defined() ? best.maximum(value) : value;
        // (every step's bound holds: the best so far at the deadline)
        if (t == iterations || now_seconds() >= std::min(deadline, net.deadline)) {
            break;
        }
        // reverse: d value / d Lambda from the input interval up, the slopes' gradients on the way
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
                // a product's one slope: the line's map of g, then the offset of the side
                const Tensor gm = priv_slope_times(Activation::product, L.su, g);
                gs.push_back(pos.multiply(gm + L.bl) + neg.multiply(gm + L.bu));
            }
        }
    }

    // 7. the best bound
    return best;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
