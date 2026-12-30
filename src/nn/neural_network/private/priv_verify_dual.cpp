// priv_verify_dual - the dual certificate of verify's check: a Lagrangian bound under factor rows
//
// The output of a recorded propagation is y = c + G^T beta + delta, beta in [-1, 1]^q and
// |delta| <= dr. A split of a neuron and the faces of a crossing ReLU are rows C beta <= d on the
// same factors (delta taken at its worst), so the margin a^T y of a row is bounded on the part of
// the box that satisfies them. For every lambda >= 0, weak duality gives
//     min { w^T beta : beta in [-1, 1]^q, C beta <= d } >= -|w + C^T lambda|_1 - lambda^T d,
// w = G a; lambda = 0 is the zonotope's bound. lambda follows projected Adam steps on that
// concave function in the search dtype (beta-CROWN's split multipliers, applied to the factors of
// the latent space); the bound of the best lambda is evaluated again in the rows' dtype (float64),
// so it holds for any lambda the steps found.
// On a frozen zonotope the nodes of one depth share their split rows (priv_dual_lower_signs).
//
// Syntax:
//           auto [C, d] = priv_dual_rows(out, net, splits, 32);
//           Tensor low = priv_dual_lower(w, C, d, 20, 0.1, DType::float32);
//
// See also: priv_zono_batch.h, priv_verify_zonotack.cpp
//
// References:
//    [1] S. Wang, H. Zhang, K. Xu, X. Lin, S. Jana, C.-J. Hsieh, J. Z. Kolter. "Beta-CROWN:
//        efficient bound propagation with per-neuron split constraints for neural network
//        robustness verification", NeurIPS 2021.
//    [2] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5
// Written:       22-November-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: the dual bound of the check (CORA bounds the factors' box by dual-iter only)
// CORA.cpp: coracpp/neuralNetwork/verify_dual_bound

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_outward_rows.h"
#include "nn/neural_network/private/priv_verify_zonotack.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The rows (B, k, q) of the columns j (B, k) of the generator rows G (B, qi, n), zero-padded.
Tensor aux_columns(const Tensor &G, const Tensor &j, int64_t q) {
    const Tensor R = G.take_along_axis(j.expand_dims(1), 2).permute_dims({0, 2, 1});
    const int64_t extra = q - R.shape()[2];
    if (extra == 0) {
        return R;
    }
    return Tensor::concat({R, R.zeros_like({R.shape()[0], R.shape()[1], extra})}, 2);
}

/// The entries (B, k) of x (B, n) at j (B, k), plus those of dr (if defined) times `sign`.
Tensor aux_at(const Tensor &x, const Tensor &dr, const Tensor &j, double sign) {
    const Tensor v = x.take_along_axis(j, 1);
    return dr.defined() ? v + dr.take_along_axis(j, 1) * sign : v;
}

/// aux_ascent_joint of a separate value and supergradient grad.
Tensor aux_ascent(const Tensor &lambda, const Tensor &lr, int64_t iterations,
                  const std::function<Tensor(const Tensor &)> &value,
                  const std::function<Tensor(const Tensor &)> &grad) {
    return priv_ascent_joint(lambda, lr, iterations, [&](const Tensor &l, bool with_grad) {
        return std::pair{value(l), with_grad ? grad(l) : Tensor()};
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The rows ----------------------------------------------------------------------------------------

// NOLINT(length): the rows of the splits, then the faces of the crossing neurons, layer by layer
std::pair<Tensor, Tensor> priv_dual_rows(const ZonoPropagation &out, const ZonoNet &net,
                                         const Tensor &splits, int64_t num_relu) {
    // 1. the splits as rows: -id holds the neuron's input at least 0, +id at most 0 (docs)
    std::vector<Tensor> Cs, ds;
    std::vector<const ZonoLayerRecord *> recs;
    const bool split = splits.defined() && splits.shape()[1] > 0;

    // 2. each layer's split rows, zero for the other layers' splits
    for (const ZonoLayerRecord &rec : out.layers) {
        if (!split) {
            break;
        }
        const int64_t n = rec.l.shape()[1];
        const Tensor id = splits.abs() - double(rec.first_id);
        const Tensor inside =
            id.greater_equal(id.zeros_like()).multiply(id.less(id.full_like({1}, double(n))));
        const Tensor j = id.clip(0.0, double(n - 1));
        const Tensor sign = Tensor::where(splits.less(splits.zeros_like()),
                                          splits.full_like({1}, -1.0), splits.ones_like());
        // the row of each split of this layer, zero for the others
        const Tensor hit = inside.expand_dims(-1);
        const Tensor rows = aux_columns(rec.G_in, j, net.q).multiply(sign.expand_dims(-1));
        const Tensor off = aux_at(rec.c_in, Tensor(), j, 1.0).multiply(sign.negative()) +
                           (rec.dr_in.defined() ? rec.dr_in.take_along_axis(j, 1) : j.zeros_like());
        Cs.push_back(Tensor::where(hit, rows, rows.zeros_like()));
        ds.push_back(Tensor::where(inside, off, off.zeros_like()));
    }

    // 3. collect the ReLU layers' records
    for (const ZonoLayerRecord &rec : out.layers) {
        if (net.activations[std::size_t(rec.index)] == Activation::relu) {
            recs.push_back(&rec);
        }
    }

    // 4. the three chord faces of the num_relu crossing neurons of largest error
    if (num_relu > 0 && !recs.empty()) {
        std::vector<Tensor> scores;
        std::vector<std::pair<Tensor, Tensor>> bounds;
        for (const ZonoLayerRecord *rec : recs) {
            const auto [lc, uc] = split ? net.clamp(rec->first_id, rec->l, rec->u, splits)
                                        : std::pair{rec->l, rec->u};
            const Tensor cross = uc.greater(uc.zeros_like()).multiply(lc.less(lc.zeros_like()));
            scores.push_back(Tensor::where(cross, rec->er, rec->er.full_like({1}, -kInf)));
            bounds.emplace_back(lc, uc);
        }
        // the top neurons over all layers, then each layer's share of them
        const Tensor score = Tensor::concat(scores, 1);
        const int64_t k = std::min(num_relu, score.shape()[1]);
        const auto [best, top] = score.topk(k, 1);
        const Tensor live = best.isfinite();
        int64_t start = 0;
        for (std::size_t i = 0; i < recs.size(); ++i) {
            const ZonoLayerRecord &rec = *recs[i];
            const int64_t n = rec.l.shape()[1];
            const Tensor inside =
                live.multiply(top.greater_equal(top.full_like({1}, double(start))))
                    .multiply(top.less(top.full_like({1}, double(start + n))));
            const Tensor j = (top - double(start)).clip(0.0, double(n - 1));
            const Tensor go = aux_columns(rec.G_out, j, net.q),
                         gi = aux_columns(rec.G_in, j, net.q);
            const Tensor l = bounds[i].first.take_along_axis(j, 1);
            const Tensor u = bounds[i].second.take_along_axis(j, 1);
            const Tensor s = u.divide((u - l).maximum(numerics::kTiny));
            // y >= 0, y >= x, y <= s x + o (o: priv_relu_chord_offset), delta at its worst
            const Tensor o = priv_relu_chord_offset(l, u, s);
            const Tensor co = rec.c_out.take_along_axis(j, 1), ci = rec.c_in.take_along_axis(j, 1);
            const Tensor ro =
                rec.dr_out.defined() ? rec.dr_out.take_along_axis(j, 1) : j.zeros_like();
            const Tensor ri =
                rec.dr_in.defined() ? rec.dr_in.take_along_axis(j, 1) : j.zeros_like();
            const Tensor face_rows[] = {go.negative(), gi - go,
                                        go - gi.multiply(s.expand_dims(-1))};
            const Tensor face_offs[] = {co + ro, co - ci + ro + ri,
                                        s.multiply(ci) + o - co + ro + s.multiply(ri)};
            // each face a row of the neurons of this layer, zero for the others
            for (int f = 0; f < 3; ++f) {
                Cs.push_back(
                    Tensor::where(inside.expand_dims(-1), face_rows[f], face_rows[f].zeros_like()));
                ds.push_back(Tensor::where(inside, face_offs[f], face_offs[f].zeros_like()));
            }
            start += n;
        }
    }

    // 5. no row at all
    if (Cs.empty()) {
        return {};
    }

    // 6. the rows and their offsets
    return {Tensor::concat(Cs, 1), Tensor::concat(ds, 1)};
}


// The dual certificate of the check ---------------------------------------------------------------

Tensor ConZonotopeBounding::aux_dual_margins(const ZonoPropagation &out, const Tensor &si) const {
    // 1. the number of sets, and the dual rows of the splits and the ReLU faces
    const int64_t B = out.c.shape()[0];
    const auto [C, d] = priv_dual_rows(out, *net_, si, o_.dual_relu_rows);

    // 2. without dual rows the margins are the zonotope's
    if (!C.defined()) {
        return aux_margins(out);
    }

    // 3. the polytopes' rows a_k y - b_k at the zonotope's center
    Tensor base = out.c.matmul(AT_) - b_.reshape({P_ * K_});

    // 4. less the interval center's radius at its worst, |a_k| dr
    if (out.dr.defined()) {
        base = base - out.dr.matmul(abs_at_);
    }

    // 5. the rows' coefficients w on the generators, and their dual lower bound (priv_dual_lower)
    const Tensor w = out.G.matmul(AT_).permute_dims({0, 2, 1});
    const Tensor dual =
        priv_dual_lower(w, C, d, o_.dual_iterations, o_.dual_step_size, problem_->search_dtype());
    return priv_sure_lower(base + dual).reshape({B, P_, K_});
}


// The bound of the nodes of one depth -------------------------------------------------------------

// node n: s_j G_j beta <= -s_j c_j + dr_j, so lambda C is (lambda * s) R (nn_verification.md)

// NOLINT(length): the dual ascent of the signs and its certificate, one statement per tensor
Tensor priv_dual_lower_signs(const Tensor &w, const Tensor &R_, const Tensor &c_, const Tensor &dr_,
                             const Tensor &s, int64_t iterations, double step, DType dtype,
                             const Tensor &start, Tensor *best_out) {
    // 1. the sizes: nodes, rows, constraints, and the rows' 1-norms
    const int64_t N = s.shape()[0], K = w.shape()[0], d = R_.shape()[0];
    // the rows at unit 1-norm (the signs keep it), then node n's offsets -s c + dr
    const Tensor norm = R_.abs().sum(-1);

    // 2. the unit scale of each row (a zero row keeps 1)
    const Tensor scale = Tensor::where(norm.greater(norm.zeros_like()), norm, norm.ones_like());

    // 3. the rows at unit 1-norm, and node n's offsets -s c + dr
    const Tensor R = R_.divide(scale.expand_dims(-1));
    const Tensor off = (s.multiply(c_.negative()) + dr_).divide(scale); // (N, d)

    // 4. L(lambda) = -|w + (lambda s) R|_1 - sum lambda off, per node and row
    const auto dual = [&](const Tensor &ww, const Tensor &RR, const Tensor &oo, const Tensor &ss,
                          const Tensor &lambda, Tensor *sum) {
        const Tensor ls = lambda.multiply(ss.expand_dims(1)); // (N, K, d)
        const Tensor t = ww.expand_dims(0) + ls.matmul(RR);   // (N, K, q)
        if (sum) {
            *sum = t;
        }
        return t.abs().sum(-1).negative() - lambda.multiply(oo.expand_dims(1)).sum(-1);
    };

    // 5. the data in the search dtype
    const Tensor w32 = w.to(dtype), R32 = R.to(dtype), off32 = off.to(dtype), s32 = s.to(dtype);
    const Tensor RT32 = R32.matrix_transpose();

    // 6. the start of the ascent (zero or the given one), and the step per row
    const Tensor zero = w32.zeros_like({N, K, d});
    const Tensor lambda = start.defined() ? start.to(dtype).maximum(0.0) : zero;
    const Tensor lr = w32.abs().max(-1, true).expand_dims(0) * step; // (1, K, 1)

    // 7. the ascent of L by its supergradient -(sign(w + lambda C) R^T) s - off
    const Tensor best = aux_ascent(
        lambda, lr, iterations,
        [&](const Tensor &l) { return dual(w32, R32, off32, s32, l, nullptr); },
        [&](const Tensor &l) {
            Tensor sum;
            dual(w32, R32, off32, s32, l, &sum);
            return sum.sign().matmul(RT32).multiply(s32.expand_dims(1)).negative() -
                   off32.expand_dims(1);
        });

    // 8. the multipliers, if asked for
    if (best_out) {
        *best_out = best;
    }

    // 9. the certificate: lambda / scale on the unscaled rows R and -R (s = 0: none)
    const Tensor sw = s.to(w.dtype()), lam = best.to(w.dtype()).maximum(0.0).divide(scale);
    const Tensor pos = sw.greater(sw.zeros_like()), neg = sw.less(sw.zeros_like());

    // 10. the certificate's rows R and -R, and the offsets of the signs
    const Tensor C = Tensor::concat({R_, R_.negative()}, 0);
    const Tensor d_ = Tensor::concat({pos.multiply(dr_ - c_), neg.multiply(dr_ + c_)}, 1);

    // 11. the multipliers of the rows R and -R
    const Tensor l =
        Tensor::concat({lam.multiply(pos.expand_dims(1)), lam.multiply(neg.expand_dims(1))}, 2);

    // 12. the certified bound
    return priv_dual_certificate(w, C, d_, l);
}


// The bound ---------------------------------------------------------------------------------------

// NOLINT(length): the dual ascent and its certificate, one statement per tensor
Tensor priv_dual_lower(const Tensor &w, const Tensor &C_, const Tensor &d_, int64_t iterations,
                       double step, DType dtype) {
    // 1. the rows scaled to unit 1-norm (a zero row stays zero), which the ascent runs on
    const Tensor norm = C_.abs().sum(-1);
    const Tensor scale = Tensor::where(norm.greater(norm.zeros_like()), norm, norm.ones_like());
    const Tensor C = C_.divide(scale.expand_dims(-1)), d = d_.divide(scale);

    // 2. the data in the search dtype, and the sizes: batch, rows, constraints
    const Tensor w32 = w.to(dtype), C32 = C.to(dtype), d32 = d.to(dtype);
    const Tensor CT32 = C32.matrix_transpose();
    const int64_t B = w.shape()[0], R = w.shape()[1], p = C.shape()[1];

    // 3. the step per row, in units of its own coefficients
    const Tensor lr = w32.abs().max(-1, true) * step;

    // 4. the ascent of the dual by its supergradient -sign(w + lambda C) C^T - d
    const Tensor best = aux_ascent(
        w32.zeros_like({B, R, p}), lr, iterations,
        [&](const Tensor &l) { return priv_dual_value(w32, C32, d32, l, nullptr); },
        [&](const Tensor &l) {
            Tensor s;
            priv_dual_value(w32, C32, d32, l, &s);
            return s.sign().matmul(CT32).negative() - d32.expand_dims(1);
        });

    // 5. the certificate on the unscaled rows (the scaled ones are rounded): lambda / scale
    return priv_dual_certificate(w, C_, d_, best.to(w.dtype()).divide(scale.expand_dims(1)));
}


// The unproven options of relu-bab ----------------------------------------------------------------

std::vector<int64_t> priv_farkas_open(const Tensor &zero_w, const PrivSplitTable &t,
                                      const Tensor &s, const std::vector<int64_t> &nodes,
                                      int64_t steps, double step, double margin, DType dtype) {
    // 1. min_beta mu^T (C beta - d) over the box, the bound of the zero row
    Tensor mu;
    const Tensor low =
        priv_dual_lower_phases(zero_w, t, s, steps, step, dtype, {}, nullptr, nullptr, &mu);

    // 2. less the rounding of the rows, where it is known
    Tensor lost = t.rounding.defined() ? priv_rows_rounding(t, mu) : low.zeros_like();
    lost = t.size.defined() ? priv_dual_rounding(zero_w, Tensor(), t.size, mu) : lost;
    const Tensor farkas = (low - lost).squeeze(1);

    // 3. a node whose bound is above the margin has no feasible factor
    const Tensor empty = farkas.greater(farkas.full_like({1}, margin));
    std::vector<int64_t> open = priv_where(1.0 - empty);

    // 4. their ids among all nodes
    for (int64_t &v : open) {
        v = nodes[std::size_t(v)];
    }

    // 5. the nodes that stay
    return open;
}

void ConZonotopeBounding::aux_relu_bab_alpha(const Tensor &xi, const Tensor &ri, const Tensor &ci,
                                             const Tensor &si, const ZonoInput &in,
                                             const ZonoBounds *given, Tensor &excluded,
                                             ZonoPropagation &out) {
    // 1. only where asked, with slopes to optimize, and a polytope open
    if (!alpha_ || o_.relu_bab_alpha_iterations <= 0 || excluded.min().item() != 0) {
        return;
    }

    // 2. the slopes' steps
    std::vector<Tensor> alpha;
    excluded =
        aux_alpha_excluded(xi, ri, ci, si, excluded, &alpha, o_.relu_bab_alpha_iterations, given);

    // 3. the zonotope at the slopes
    out = net_->forward(in.c, in.dr, in.G, si, nullptr, true, &alpha, given);
    excluded = excluded.maximum(aux_excluded(out, ci));
}


} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
