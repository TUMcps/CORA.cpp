// priv_zono_backward - CROWN's backward pass over a recorded propagation of zonotopes
//
// The rows' coefficients go from the output, or from a layer's input, back to the input interval:
// each activation by its line below or above, by the sign of the coefficient. A bound that left the
// float range is none (priv_sure_lower).
//
// See also: priv_zono_batch.h, priv_zono_batch.cpp

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's verify has no backward pass
// CORA.cpp: coracpp/neuralNetwork/backward_bounds

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_outward.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

// The transposed maps -----------------------------------------------------------------------------

Tensor ZonoNet::map_t(std::size_t k, const Tensor &y) const {
    // 1. a convolution or a gather by its plan
    if (!W[k].defined()) {
        return maps[k].rows_t(y);
    }

    // 2. a matrix: one product of the batch's rows
    return y.shape().size() == 3 ? priv_rows_times(y, WT[k]) : y.matmul(WT[k]);
}

Tensor ZonoNet::map_abs_t(std::size_t k, const Tensor &y) const {
    // 1. a convolution or a gather by its plan
    if (!W[k].defined()) {
        return maps[k].abs_rows_t(y);
    }

    // 2. a matrix: one product of the batch's rows
    return y.shape().size() == 3 ? priv_rows_times(y, abs_wT[k]) : y.matmul(abs_wT[k]);
}


// The shares of the inputs ------------------------------------------------------------------------

void ZonoNet::linear_t(std::size_t k, const Tensor &g, std::vector<Tensor> &acc,
                       bool absolute) const {
    // 1. each input's share added to what other layers gave it
    const auto add = [&](int64_t j, Tensor v) {
        Tensor &t = acc[std::size_t(j + 1)];
        t = t.defined() ? t + v : std::move(v);
    };

    // 2. each residual's share
    for (std::size_t i = 0; i < residuals[k].size(); ++i) {
        add(residuals[k][i].source, residual(k, i, g, absolute, true));
    }

    // 3. the source's share
    add(sources[k], absolute ? map_abs_t(k, g) : map_t(k, g));
}


// The bounds beyond the float range ---------------------------------------------------------------

Tensor priv_sure_lower(const Tensor &lower) {
    // 1. below +inf (not a number: neither) it is a bound
    const double inf = std::numeric_limits<double>::infinity();
    return Tensor::where(lower.less(lower.full_like({1}, inf)), lower, lower.full_like({1}, -inf));
}


// The backward pass -------------------------------------------------------------------------------

// NOLINT(length): the backward pass and its reverse, which hold the coefficients across layers
Tensor priv_backward_lower(const ZonoPropagation &out, const ZonoNet &net, const Tensor &splits,
                           const Tensor &x, const Tensor &rad, const Tensor &rows,
                           const std::vector<Tensor> *alpha, const ZonoBackward *opt) {
    // 1. the numbers of sets and rows; the pass starts at the output, or at layer opt->top's input
    const int64_t B = x.shape()[0], R = rows.shape()[0];
    const bool inner = opt && opt->top >= 0;
    const std::size_t top = inner ? std::size_t(opt->top) : net.W.size();

    // 2. the options' slopes per row, the gradient in the slopes, and a node's split signs
    const std::vector<Tensor> *row_alpha = opt ? opt->row_alpha : nullptr;
    std::vector<Tensor> *g_alpha = opt ? opt->g_alpha : nullptr;
    const std::vector<Tensor> *signs = opt ? opt->split_sign : nullptr;

    // 3. a node's multipliers (beta-CROWN), the gradient in them, and in the products' mix
    const std::vector<Tensor> *beta = opt ? opt->beta : nullptr;
    std::vector<Tensor> *g_beta = opt && signs && beta ? opt->g_beta : nullptr;
    std::vector<Tensor> *g_mix = opt ? opt->g_product_mix : nullptr;

    // 4. the gradient in the products' side, whether a reverse follows, a layer's split sign
    std::vector<Tensor> *g_side = opt ? opt->g_product_side : nullptr;
    const bool reverse = g_alpha || g_beta || g_mix || g_side;
    const auto sign_of = [&](std::size_t k) -> const Tensor * {
        if (!signs || k >= signs->size() || !(*signs)[k].defined()) {
            return nullptr;
        }
        return net.activations[k] == Activation::relu ? &(*signs)[k] : nullptr;
    };

    // 5. the intercepts of each layer, if asked for
    if (opt && opt->intercepts) {
        opt->intercepts->assign(top, Tensor());
    }

    // 6. the affine rows of each layer, if asked for
    if (opt && opt->affine) {
        opt->affine->lambda.assign(top, Tensor());
        opt->affine->slope.assign(top, Tensor());
        opt->affine->offset.assign(top, Tensor());
    }

    // 7. Lambda (B, R, n): each output's coefficients of the rows, the constant, the lines' count
    std::vector<Tensor> lams(top + 1);
    Tensor constant = x.zeros_like({B, R});
    std::size_t next = out.layers.size();

    // 8. an inner pass starts at the input of layer top
    if (inner) {
        const Tensor lam = rows.expand_dims(0).broadcast_to({B, R, rows.shape()[1]});
        constant = constant + lam.multiply(net.b[top]).sum(-1);
        net.linear_t(top, lam, lams);
        next = 0;
        for (std::size_t k = 0; k < top; ++k) {
            next += net.activations[k] != Activation::identity;
        }
    } else {
        lams.back() = rows.expand_dims(0).broadcast_to({B, R, rows.shape()[1]});
    }

    // 9. with g_alpha or g_beta, each activation layer's lines and Lambda are kept
    struct Lines {
        Tensor sl, su, bl, bu, cross, lam;
        SoftmaxLine soft;     // a softmax's upper line (opt->softmax_lse)
        Tensor sign;          // a node's split signs (opt->split_sign)
        ProductPlanes planes; // a product's planes per row (opt->product_mix)
    };
    std::vector<Lines> kept(reverse ? top : 0);

    // 10. the bounds of a layer's lines: given (opt->bounds), else the record's; a softmax's Lambda
    const auto bounds_of = [&](std::size_t k, const ZonoLayerRecord &rec) {
        const bool given =
            opt && opt->bounds && k < opt->bounds->l.size() && opt->bounds->l[k].defined();
        return given ? std::pair{opt->bounds->l[k], opt->bounds->u[k]}
                     : net.clamp(rec.first_id, rec.l, rec.u, splits);
    };
    std::vector<Tensor> soft_lam(top);
    const auto split_bounds = [&](std::size_t k, const ZonoLayerRecord &rec) {
        // a split neuron's bounds on its side: [max(l, 0), u] or [l, min(u, 0)] (clamp)
        auto [lc, uc] = bounds_of(k, rec);
        if (const Tensor *sign = sign_of(k)) {
            const Tensor zero = lc.zeros_like();
            lc = Tensor::where(sign->less(zero), lc.maximum(uc.minimum(zero)), lc);
            uc = Tensor::where(sign->greater(zero), uc.minimum(lc.maximum(zero)), uc);
        }
        return std::pair{lc, uc};
    };

    // 11. what the pass rounds, by the sizes of the layers' values
    std::optional<PrivBackwardRounding> rounding;

    // 12. with outward rounding alone
    if (net.outward) {
        std::vector<std::pair<Tensor, Tensor>> bounds(top);
        for (std::size_t k = 0, at = 0; k < top; ++k) {
            if (net.activations[k] != Activation::identity) {
                bounds[k] = split_bounds(k, out.layers[at++]);
            }
        }
        rounding.emplace(net, top, x, rad, bounds);
        if (inner) {
            const Tensor lam = rows.expand_dims(0).broadcast_to({B, R, rows.shape()[1]});
            rounding->linear(top, lam);
            rounding->constant(constant);
        }
    }

    // 13. back through the layers: the lines' coefficients
    for (std::size_t k = top; k-- > 0;) {
        check_deadline(net.deadline);
        const bool active = net.activations[k] != Activation::identity;
        const ZonoLayerRecord *rec = active ? &out.layers[--next] : nullptr;
        Tensor lam = std::move(lams[k + 1]);
        if (!lam.defined()) {
            continue; // an output that no layer of the pass reads
        }
        if (active) {
            const auto [lc, uc] = split_bounds(k, *rec);
            const Tensor *sign = sign_of(k);
            Tensor sl, su, bl, bu, cross;
            if (net.activations[k] == Activation::relu) {
                // the chord above, a slope in [0, 1] below (alpha, else CROWN's 0 or 1)
                const Tensor zero = lc.zeros_like(), one = lc.ones_like();
                cross = priv_crossing(lc, uc);
                const Tensor on = lc.greater_equal(zero);
                const Tensor chord = uc.divide((uc - lc).maximum(numerics::kTiny));
                su = Tensor::where(cross, chord, on);
                bu = Tensor::where(cross, priv_relu_chord_offset(lc, uc, chord), zero);
                const Tensor *a = priv_alpha_of(net, alpha, k);
                const Tensor below = a ? *a : uc.greater(lc.negative());
                sl = Tensor::where(cross, below, on);
                bl = zero;
                if (opt && opt->one_slope) {
                    // one slope in [0, 1] below and above, the offset at the larger end
                    const std::vector<Tensor> &given = *opt->one_slope;
                    Tensor slope = chord;
                    if (k < given.size() && given[k].defined()) {
                        slope = Tensor::where(given[k].less(zero), chord,
                                              given[k].maximum(0.0).minimum(1.0));
                    }
                    sl = su = Tensor::where(cross, slope, on);
                    bu = Tensor::where(cross, priv_relu_chord_offset(lc, uc, slope), zero);
                }
                if (rounding) {
                    bu = bu + priv_relu_ends_rounding(su, lc, uc);
                }
                // the rows' Lambda, the chord's slope and offset at the asked neurons
                if (opt && opt->affine && opt->affine_at && k < opt->affine_at->size() &&
                    !(*opt->affine_at)[k].empty()) {
                    const std::vector<int64_t> &at = (*opt->affine_at)[k];
                    opt->affine->lambda[k] = lam.take(at, -1);
                    opt->affine->slope[k] = su.take(at, -1);
                    opt->affine->offset[k] = bu.take(at, -1);
                }
            } else {
                // the parallel lines of the zonotope's line (an earlier pass's, if kept)
                ZonoLineCache *kept_lines = opt ? opt->lines : nullptr;
                if (kept_lines) {
                    kept_lines->line.resize(net.W.size());
                }
                const bool known = kept_lines && kept_lines->line[k].slope.defined();
                const PrivLine line =
                    known ? kept_lines->line[k]
                          : priv_layer_line(net, k, rec->c_in, rec->G_in, rec->dr_in, lc, uc);
                if (kept_lines && !known) {
                    kept_lines->line[k] = line;
                }
                sl = su = line.slope;
                bl = line.offset - line.radius;
                bu = line.offset + line.radius;
            }
            const Tensor pos = lam.maximum(0.0);
            Tensor neg = lam.minimum(0.0);
            SoftmaxLine soft;
            if (opt && opt->softmax_lse && net.softmax[k]) {
                // a softmax's rows below 0 by its upper line on the exps' inputs, where it holds
                const auto [ld, ud] = bounds_of(k - 1, out.layers[next - 1]);
                ZonoLineCache *kept_lines = opt->lines;
                if (kept_lines) {
                    kept_lines->soft.resize(net.W.size());
                }
                if (kept_lines && !kept_lines->soft[k].empty()) {
                    const std::vector<Tensor> &v = kept_lines->soft[k];
                    soft = {v[0], v[1], v[2], v[3]};
                } else {
                    soft = priv_softmax_line(net, k, lc, uc, ld, ud);
                    if (kept_lines) {
                        kept_lines->soft[k] = {soft.ok, soft.a, soft.g, soft.e0};
                    }
                }
                const Tensor taken = neg.multiply(soft.ok.expand_dims(1));
                neg = neg - taken;
                constant = constant + taken.matmul(soft.a.expand_dims(-1)).squeeze(-1);
                soft_lam[k - 1] = net.map_t(k, taken.negative().multiply(soft.g.expand_dims(1)))
                                      .multiply(soft.e0.expand_dims(1));
            }
            // a product's planes per row (opt->product_mix), else the line's two offsets
            ProductPlanes planes;
            const std::vector<Tensor> *mix = opt ? opt->product_mix : nullptr;
            if (mix && opt->product_side && net.activations[k] == Activation::product &&
                k < mix->size() && (*mix)[k].defined()) {
                planes = priv_product_planes(lc, uc, sl, bl, bu, lam, (*mix)[k],
                                             (*opt->product_side)[k]);
            }
            constant = planes.ly.defined() ? constant + planes.ly.multiply(planes.off).sum(-1)
                                           : constant + pos.matmul(bl.expand_dims(-1)).squeeze(-1) +
                                                 neg.matmul(bu.expand_dims(-1)).squeeze(-1);
            // a ReLU's lower slopes per row (opt->row_alpha) where it crosses
            const Tensor *ra = row_alpha && k < row_alpha->size() && (*row_alpha)[k].defined() &&
                                       net.activations[k] == Activation::relu
                                   ? &(*row_alpha)[k]
                                   : nullptr;
            const Tensor slr = ra ? Tensor::where(cross.expand_dims(1), *ra, sl.expand_dims(1))
                                  : sl.expand_dims(1);
            if (opt && opt->intercepts && net.activations[k] == Activation::relu) {
                (*opt->intercepts)[k] = neg.negative().multiply(bu.expand_dims(1));
            }
            if (reverse) {
                kept[k] = {slr,
                           su.expand_dims(1),
                           bl.expand_dims(1),
                           bu.expand_dims(1),
                           ra ? cross.expand_dims(1) : Tensor(),
                           lam,
                           soft,
                           sign && beta ? *sign : Tensor(),
                           planes};
            }
            // what the lines and the split's multipliers round
            const bool held = sign && beta && k < beta->size() && (*beta)[k].defined();
            if (rounding) {
                if (planes.ly.defined() || soft.ok.defined()) {
                    CORA_FAIL(Error::not_supported,
                              "outward rounding has no formula for a product's planes and a "
                              "softmax's line");
                }
                rounding->activation(k, lam, su.abs().maximum(slr.abs().max(1)),
                                     bl.abs().maximum(bu.abs()),
                                     held ? (*beta)[k].maximum(0.0) : Tensor());
                rounding->constant(pos.matmul(bl.abs().expand_dims(-1)).squeeze(-1));
                rounding->constant(neg.matmul(bu.abs().expand_dims(-1)).squeeze(-1));
            }
            // a product's one slope: Lambda through the line's transpose (or its planes')
            if (planes.ly.defined()) {
                lam = Tensor::concat({planes.ly.multiply(planes.sa), planes.ly.multiply(planes.sb)},
                                     -1);
            } else {
                lam = net.activations[k] != Activation::product
                          ? pos.multiply(slr) + neg.multiply(su.expand_dims(1))
                          : priv_slope_times_t(Activation::product, sl.expand_dims(1), lam);
            }
            if (soft_lam[k].defined()) {
                lam = lam + soft_lam[k];
            }
            // a split's Lagrangian term max(beta, 0) sigma z: sigma z <= 0 on the node's inputs
            if (held) {
                lam = lam + (*beta)[k].maximum(0.0).multiply(sign->expand_dims(1));
            }
        }
        // the linear layer
        const Tensor offset = lam.multiply(net.b[k]).sum(-1);
        constant = constant + offset;
        if (rounding) {
            rounding->linear(k, lam);
            rounding->constant(offset);
        }
        net.linear_t(k, lam, lams);
    }

    // 14. the bound over the input interval
    const Tensor &lam = lams[0];
    Tensor value = lam.matmul(x.expand_dims(-1)).squeeze(-1) -
                   lam.abs().matmul(rad.expand_dims(-1)).squeeze(-1) + constant;

    // 15. less what the pass rounds
    if (rounding) {
        const Tensor lost = rounding->lost(lam);
        value = value - lost;
        if (opt && opt->affine) {
            opt->affine->lost = lost;
        }
    }

    // 16. the corner of the minimum, if asked for
    if (opt && opt->corner) {
        *opt->corner = x.expand_dims(1) - lam.sign().multiply(rad.expand_dims(1));
    }

    // 17. the input's coefficients, if asked for
    if (opt && opt->affine) {
        opt->affine->input = lam;
    }

    // 18. the bound itself, if no gradient follows
    if (!reverse) {
        return priv_sure_lower(value);
    }

    // 19. storage for the gradient in the slopes: one entry per layer
    if (g_alpha) {
        g_alpha->assign(top, Tensor());
    }

    // 20. storage for the gradient in a node's multipliers
    if (g_beta) {
        g_beta->assign(top, Tensor());
    }

    // 21. storage for the gradient in the products' mix
    if (g_mix) {
        g_mix->assign(top, Tensor());
    }

    // 22. storage for the gradient in the products' side
    if (g_side) {
        g_side->assign(top, Tensor());
    }

    // 23. the corner of the minimum, and the input of an exp layer that a softmax's line reads
    std::vector<Tensor> gs{x.expand_dims(1) - lam.sign().multiply(rad.expand_dims(1))};
    Tensor d_in; // the input of an exp layer that a softmax's upper line reads

    // 24. the reverse through the layers: each layer's input at the corner, and the gradients
    for (std::size_t k = 0; k < top; ++k) {
        check_deadline(net.deadline);
        // layer k's input at the corner, through its linear part
        const Tensor g = net.linear(k, gs);
        const Lines &L = kept[k];
        if (k + 1 < top && kept[k + 1].soft.ok.defined()) {
            d_in = g;
        }
        if (!L.lam.defined()) {
            gs.push_back(g); // no activation, or an output off the pass (never read on it)
            continue;
        }
        const Tensor pos = L.lam.greater(L.lam.zeros_like()), neg = L.lam.less(L.lam.zeros_like());
        // a split's multipliers' gradient: sigma times the row's input
        if (g_beta && L.sign.defined()) {
            (*g_beta)[k] = g.multiply(L.sign.expand_dims(1));
        }
        // the slopes' gradient: the row's input times its positive Lambda where they are free
        if (g_alpha && L.cross.defined()) {
            (*g_alpha)[k] = Tensor::where(L.cross, g.multiply(L.lam.maximum(0.0)), g.zeros_like());
        }
        // the next layer's input at the corner: a softmax's, a product's or the lines'
        if (L.soft.ok.defined()) {
            // a softmax's rows below 0 on its upper line of the exps' inputs where it holds
            const Tensor up =
                L.soft.a.expand_dims(1) - net.map(k, d_in.multiply(L.soft.e0.expand_dims(1)))
                                              .multiply(L.soft.g.expand_dims(1));
            const Tensor lines = g.multiply(L.su) + L.bu;
            gs.push_back(pos.multiply(g.multiply(L.sl) + L.bl) +
                         neg.multiply(Tensor::where(L.soft.ok.expand_dims(1), up, lines)));
        } else if (net.activations[k] != Activation::product) {
            gs.push_back(pos.multiply(g.multiply(L.sl) + L.bl) +
                         neg.multiply(g.multiply(L.su) + L.bu));
        } else if (L.planes.ly.defined()) {
            // a product's planes at the corner: the gradients in mix and side, then the output
            const ProductPlanes &P = L.planes;
            const auto [a, b] = priv_halves(g);
            const Tensor z = P.za.multiply(a) + P.zb.multiply(b) + P.zo;
            const Tensor p1 = P.p1a.multiply(a) + P.p1b.multiply(b) + P.o1;
            const Tensor p2 = P.p2a.multiply(a) + P.p2b.multiply(b) + P.o2;
            if (g_side) {
                (*g_side)[k] = P.ly.multiply(P.mix).multiply(p1 - p2);
            }
            if (g_mix && opt->product_side) {
                (*g_mix)[k] = P.ly.multiply(
                    p2 + (*opt->product_side)[k].maximum(0.0).minimum(1.0).multiply(p1 - p2) - z);
            }
            const Tensor y = P.sa.multiply(a) + P.sb.multiply(b) + P.off;
            const Tensor read = P.ly.not_equal(P.ly.zeros_like()) + 0.0;
            gs.push_back(Tensor::concat({read.multiply(y), y.zeros_like()}, -1));
        } else {
            // a product's one slope, then the offset of the side
            const Tensor gm = priv_slope_times(Activation::product, L.su, g);
            gs.push_back(pos.multiply(gm + L.bl) + neg.multiply(gm + L.bu));
        }
    }

    // 25. the bound
    return priv_sure_lower(value);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
