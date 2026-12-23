// priv_verify_dual_phases - relu-bab's bound: the dual certificate of the nodes' phases
//
// The output of a recorded propagation is y = c + G^T beta + delta, beta in [-1, 1]^q and
// |delta| <= dr. The split of a ReLU neuron is a halfspace of the factors with its phase (y = 0 or
// y = z), the faces of an unsplit one are rows too, all C beta <= d with delta at its worst. For
// every lambda >= 0, weak duality gives
//     min { w^T beta : beta in [-1, 1]^q, C beta <= d } >= -|w + C^T lambda|_1 - lambda^T d.
// lambda follows projected Adam steps in the search dtype; the bound of the best lambda is
// evaluated again in the rows' dtype (float64), so it holds for any lambda the steps found.
//
// Syntax:
//           const PrivSplitTable t = priv_split_table(out, net);
//           Tensor low = priv_dual_lower_phases(w, t, signs, 20, 0.1, DType::float64);
//
// See also: priv_verify_relu_bab.cpp, priv_verify_dual.cpp
//
// References:
//    [1] S. Wang, H. Zhang, K. Xu, X. Lin, S. Jana, C.-J. Hsieh, J. Z. Kolter. "Beta-CROWN:
//        efficient bound propagation with per-neuron split constraints for neural network
//        robustness verification", NeurIPS 2021.
//    [2] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: relu-bab (CORA has none)
// CORA.cpp: coracpp/neuralNetwork/verify_relu_bab

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::nn {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// priv_ascent_joint.
Tensor aux_ascent_joint(Tensor lambda, const Tensor &lr, int64_t iterations,
                        const PrivDualAscent &both) {
    // the moments, the best lambda, and the value and supergradient at the start
    Tensor m1 = lambda.zeros_like(), m2 = m1, best = lambda;
    auto [best_value, g] = both(lambda, iterations > 0);
    constexpr double kB1 = 0.9, kB2 = 0.999;

    // projected Adam steps of lr per row from lambda
    for (int64_t t = 1; t <= iterations; ++t) {
        m1 = m1 * kB1 + g * (1.0 - kB1);
        m2 = m2 * kB2 + g.square() * (1.0 - kB2);
        const double c1 = 1.0 - std::pow(kB1, double(t)), c2 = 1.0 - std::pow(kB2, double(t));
        const Tensor move = (m1 / c1).divide((m2 / c2).sqrt() + numerics::kAdamEpsilon);
        lambda = (lambda + move.multiply(lr)).maximum(0.0);
        // the best lambda of each row so far, and the next step's supergradient
        const auto [v, next] = both(lambda, t < iterations);
        const Tensor better = v.greater(best_value);
        best_value = Tensor::where(better, v, best_value);
        best = Tensor::where(better.expand_dims(-1), lambda, best);
        g = next;
    }

    // the best lambda of each row
    return best;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The dual function -------------------------------------------------------------------------------

Tensor priv_dual_value(const Tensor &w, const Tensor &C, const Tensor &d, const Tensor &lambda,
                       Tensor *sum) {
    // 1. w + lambda C
    const Tensor s = w + lambda.matmul(C);

    // 2. the sum, if asked for
    if (sum) {
        *sum = s;
    }

    // 3. -|w + lambda C|_1 - lambda d
    return s.abs().sum(-1).negative() - lambda.multiply(d.expand_dims(1)).sum(-1);
}


// The ascent --------------------------------------------------------------------------------------

Tensor priv_ascent_joint(Tensor lambda, const Tensor &lr, int64_t iterations,
                         const PrivDualAscent &both) {
    // 1. the best lambda of each row by projected Adam
    return aux_ascent_joint(std::move(lambda), lr, iterations, both);
}


// The table of the splits -------------------------------------------------------------------------

// NOLINT(length): one pass over the ReLU layers, which appends to ten lists at once
PrivSplitTable priv_split_table(const ZonoPropagation &out, const ZonoNet &net) {
    // 1. the crossing neurons' rows, centers, radii, errors, bounds and ids of every ReLU layer
    PrivSplitTable t;
    std::vector<Tensor> rows, cs, drs, ers, outs, couts, drouts, ls, us;
    std::vector<double> ids, cols;

    // 2. each ReLU layer's crossing neurons (those whose input crosses 0), appended to the lists
    for (const ZonoLayerRecord &rec : out.layers) {
        if (net.activations[std::size_t(rec.index)] != Activation::relu) {
            continue;
        }
        // the neurons whose input crosses 0, on the host: the table is made once
        const int64_t n = rec.l.shape()[1];
        const std::vector<double> l = rec.l.data(), u = rec.u.data();
        std::vector<int64_t> j;
        for (int64_t k = 0; k < n; ++k) {
            if (l[std::size_t(k)] < 0 && u[std::size_t(k)] > 0) {
                j.push_back(k);
            }
        }
        if (j.empty()) {
            continue;
        }
        const Tensor G = rec.G_in.take(j, 2).squeeze(0).matrix_transpose(); // (|j|, qi)
        const int64_t extra = net.q - G.shape()[1];
        rows.push_back(extra == 0 ? G
                                  : Tensor::concat({G, G.zeros_like({G.shape()[0], extra})}, 1));
        cs.push_back(rec.c_in.take(j, 1).squeeze(0));
        drs.push_back(rec.dr_in.defined() ? rec.dr_in.take(j, 1).squeeze(0)
                                          : cs.back().zeros_like());
        ers.push_back(rec.er.take(j, 1).squeeze(0));
        ls.push_back(rec.l.take(j, 1).squeeze(0));
        us.push_back(rec.u.take(j, 1).squeeze(0));
        // its output's rows, padded as its input's: one beta for both
        const Tensor Go = rec.G_out.take(j, 2).squeeze(0).matrix_transpose();
        const int64_t extra_out = net.q - Go.shape()[1];
        outs.push_back(extra_out == 0
                           ? Go
                           : Tensor::concat({Go, Go.zeros_like({Go.shape()[0], extra_out})}, 1));
        couts.push_back(rec.c_out.take(j, 1).squeeze(0));
        drouts.push_back(rec.dr_out.defined() ? rec.dr_out.take(j, 1).squeeze(0)
                                              : couts.back().zeros_like());
        for (const int64_t k : j) {
            ids.push_back(double(rec.first_id + k));
        }
        // the slots' factors follow the layer's input's (the crossing without one: dr only)
        std::vector<int64_t> slot(std::size_t(n), -1);
        if (rec.slot_neurons.defined()) {
            const std::vector<double> sn = rec.slot_neurons.data();
            for (std::size_t i = 0; i < sn.size(); ++i) {
                slot[std::size_t(sn[i])] = rec.G_in.shape()[1] + int64_t(i);
            }
        }
        for (const int64_t k : j) {
            t.slotless += slot[std::size_t(k)] < 0 ? 1 : 0;
            cols.push_back(double(slot[std::size_t(k)]));
        }
    }

    // 3. the ids of the crossing neurons
    t.ids = Tensor::like(out.c, ids, {int64_t(ids.size())});

    // 4. the table is empty if no neuron crosses
    if (ids.empty()) {
        t.rows = out.c.zeros_like({0, net.q});
        t.c = t.dr = t.er = t.c_out = t.dr_out = t.col = t.l = t.u = out.c.zeros_like({0});
        t.rows_out = t.rows;
        return t;
    }

    // 5. the neurons' input rows, centers and radii of all layers
    t.rows = Tensor::concat(rows, 0);
    t.c = Tensor::concat(cs, 0);
    t.dr = Tensor::concat(drs, 0);

    // 6. their errors, and their output rows and centers
    t.er = Tensor::concat(ers, 0);
    t.rows_out = Tensor::concat(outs, 0);
    t.c_out = Tensor::concat(couts, 0);

    // 7. their output radii, and the columns of their slots
    t.dr_out = Tensor::concat(drouts, 0);
    t.col = Tensor::like(out.c, cols, {int64_t(cols.size())});

    // 8. their input bounds
    t.l = Tensor::concat(ls, 0);
    t.u = Tensor::concat(us, 0);

    // 9. the table
    return t;
}


// The chord's slope -------------------------------------------------------------------------------

Tensor priv_chord_slopes(const Tensor &l, const Tensor &u) {
    // 1. u / (u - l) at least 0, rounded up
    const Tensor width = (u - l).maximum(numerics::kTiny);
    return u.maximum(0.0).divide(width) * (1.0 + 4 * machine_eps());
}


// The bound of the nodes with the phases of their splits ------------------------------------------

// a split's halfspace and phase (y = 0 or y = z), an unsplit one's faces (nn_verification.md)

// NOLINT(length): the dual ascent of the phases and its certificate, one statement per tensor
Tensor priv_dual_lower_phases(const Tensor &w, const PrivSplitTable &t, const Tensor &s,
                              int64_t iterations, double step, DType dtype, const Tensor &start,
                              Tensor *best_out, Tensor *minimizer, Tensor *multipliers) {
    // 1. the sizes, and the states (N, d): active (s = -1), inactive (+1), unsplit (0: faces)
    const int64_t N = s.shape()[0], K = w.shape()[0], d = t.rows.shape()[0];
    const Tensor a = s.less(s.zeros_like()), f = s.equal(s.zeros_like()), split = 1.0 - f;

    // 2. a vector broadcast to the nodes, and the chord's slope u / (u - l)
    const auto row = [&](const Tensor &v) { return v.expand_dims(0).broadcast_to({N, d}); };
    Tensor sigma = t.c.zeros_like();

    // 3. the slope rounded up where the bounds are known (any larger slope is a true face too)
    if (t.l.defined()) {
        sigma = priv_chord_slopes(t.l, t.u);
    }

    // 4. the coefficients of G_in and G_out in block b's row alpha_b G_in + gamma_b G_out
    const Tensor one = f.ones_like(), sg = row(sigma);
    const Tensor al[3] = {s, f - a, a - f.multiply(sg)};
    const Tensor ga[3] = {f.negative(), 1.0 - f * 2.0, f * 2.0 - 1.0};

    // 5. the coefficients of c, dr and c_out in block b's offset
    const Tensor k_c[3] = {split.multiply(s.negative()), a - f, f.multiply(sg) - a};
    const Tensor k_dr[3] = {split, a + f, a + f.multiply(sg)};
    const Tensor k_co[3] = {f, a.negative() + f - (split - a), (split - a) + a - f};

    // 6. the coefficient of dr_out, and the chord's offset max(-sigma l, u - sigma u)
    const Tensor k_dro[3] = {f, one, one};
    const Tensor chord =
        t.l.defined() ? f.multiply(row(priv_relu_chord_offset(t.l, t.u, sigma))) : Tensor();

    // 7. a row's multiplier is scaled by its 1-norm; a zero row keeps 1
    const auto unit = [](const Tensor &n) {
        return Tensor::where(n.greater(n.zeros_like()), n, n.ones_like());
    };

    // 8. the 1-norms of the table's rows and of their combinations
    const Tensor n_in = row(t.rows.abs().sum(-1)), n_out = row(t.rows_out.abs().sum(-1));
    const Tensor n_on = row((t.rows_out - t.rows).abs().sum(-1));
    const Tensor n_chord = row((t.rows_out - t.rows.multiply(sigma.expand_dims(-1))).abs().sum(-1));

    // 9. the norms of the three blocks
    const Tensor norms[3] = {unit(Tensor::where(f, n_out, n_in)),
                             unit(Tensor::where(split - a, n_out, n_on)),
                             unit(Tensor::where(f, n_chord, Tensor::where(a, n_on, n_out)))};

    // 10. the data of one dtype: the steps' (the search dtype) and the certificate's (the table's)
    struct Data {
        Tensor w, Gin, Gout, al[3], ga[3], off[3], n[3];
    };

    // 11. the data converted to a dtype, the offsets of the blocks assembled
    const auto data = [&](DType to) {
        Data x;
        x.w = w.to(to);
        x.Gin = t.rows.to(to);
        x.Gout = t.rows_out.to(to);
        for (int b = 0; b < 3; ++b) {
            x.al[b] = al[b].to(to);
            x.ga[b] = ga[b].to(to);
            x.n[b] = norms[b].to(to);
            Tensor o = k_c[b].multiply(row(t.c)) + k_dr[b].multiply(row(t.dr)) +
                       k_co[b].multiply(row(t.c_out)) + k_dro[b].multiply(row(t.dr_out));
            if (b == 2 && chord.defined()) {
                o = o + chord;
            }
            x.off[b] = o.to(to);
        }
        return x;
    };

    // 12. the multipliers lambda_b = nu_b / norm_b (N, K, d) of nu (N, K, 3 d)
    const auto lambdas = [&](const Data &x, const Tensor &nu) {
        std::array<Tensor, 3> l;
        for (int b = 0; b < 3; ++b) {
            l[std::size_t(b)] = nu.slice(2, b * d, (b + 1) * d).divide(x.n[b].expand_dims(1));
        }
        return l;
    };

    // 13. L(nu) = -|w + P G_in + Q G_out|_1 - sum_b lambda_b off_b
    const auto value = [&](const Data &x, const Tensor &nu, Tensor *sum) {
        const auto l = lambdas(x, nu);
        Tensor P, Q, offs;
        for (int b = 0; b < 3; ++b) {
            const Tensor &lb = l[std::size_t(b)];
            const Tensor p = lb.multiply(x.al[b].expand_dims(1)),
                         qq = lb.multiply(x.ga[b].expand_dims(1));
            const Tensor o = lb.multiply(x.off[b].expand_dims(1));
            P = P.defined() ? P + p : p;
            Q = Q.defined() ? Q + qq : qq;
            offs = offs.defined() ? offs + o : o;
        }
        const Tensor tt = x.w.expand_dims(0) + P.matmul(x.Gin) + Q.matmul(x.Gout);
        if (sum) {
            *sum = tt;
        }
        return tt.abs().sum(-1).negative() - offs.sum(-1);
    };

    // 14. the data in the search dtype, and the transposes of its rows
    const Data d32 = data(dtype);
    const Tensor GinT = d32.Gin.matrix_transpose(), GoutT = d32.Gout.matrix_transpose();

    // 15. the step per row, in units of its largest coefficient (1 for w = 0: Farkas)
    const Tensor wmax = d32.w.abs().max(-1, true);
    const Tensor lr =
        Tensor::where(wmax.greater(wmax.zeros_like()), wmax, wmax.ones_like()).expand_dims(0) *
        step; // (1, K, 1)

    // 16. the start of the ascent: zero or the given one
    const Tensor zero = d32.w.zeros_like({N, K, 3 * d});
    const Tensor nu0 = start.defined() ? start.to(dtype).maximum(0.0) : zero;

    // 17. the ascent of L by its supergradient in nu
    const Tensor best =
        priv_ascent_joint(nu0, lr, iterations, [&](const Tensor &nu, bool with_grad) {
            // the supergradient in nu_b: (-sign(t) times its row minus its offset) over its norm
            Tensor tt;
            const Tensor v = value(d32, nu, &tt);
            if (!with_grad) {
                return std::pair{v, Tensor()};
            }
            const Tensor g = tt.sign().negative();
            const Tensor gi = g.matmul(GinT), go = g.matmul(GoutT); // (N, K, d)
            std::vector<Tensor> parts;
            parts.reserve(3);
            for (int b = 0; b < 3; ++b) {
                parts.push_back((gi.multiply(d32.al[b].expand_dims(1)) +
                                 go.multiply(d32.ga[b].expand_dims(1)) - d32.off[b].expand_dims(1))
                                    .divide(d32.n[b].expand_dims(1)));
            }
            return std::pair{v, Tensor::concat(parts, 2)};
        });

    // 18. the multipliers, if asked for
    if (best_out) {
        *best_out = best;
    }

    // 19. the certificate: nu / norm in the table's dtype on the 7 unscaled rows the nodes share
    const DType dt = t.rows.dtype();
    const Data d64 = data(dt);

    // 20. the 7 unscaled rows, and each block's use of them: inactive, active, unsplit
    const Tensor &Gi = d64.Gin, &Go = d64.Gout;
    const Tensor C = Tensor::concat({Gi, Gi.negative(), Go, Go.negative(), Go - Gi, Gi - Go,
                                     Go - Gi.multiply(sigma.to(dt).expand_dims(-1))},
                                    0);
    const Tensor in = (split - a).to(dt), ac = a.to(dt), un = f.to(dt); // unsplit -G_out, ...

    // 21. the multipliers of the certificate's rows
    const auto l = lambdas(d64, best.to(w.dtype()).maximum(0.0));
    const auto on = [](const Tensor &m, const Tensor &v) { return v.multiply(m.expand_dims(1)); };

    // 22. the multipliers of the blocks, for the tests' record
    if (multipliers) {
        *multipliers = Tensor::concat({l[0], l[1], l[2]}, 2);
    }

    // 23. each of the 7 rows' multipliers
    const Tensor lambda =
        Tensor::concat({on(in, l[0]), on(ac, l[0]), on(in, l[1]), on(in, l[2]) + on(un, l[0]),
                        on(ac, l[1]), on(ac, l[2]) + on(un, l[1]), on(un, l[2])},
                       2);

    // 24. each row's offsets
    const Tensor *o = d64.off;
    const Tensor off = Tensor::concat({in.multiply(o[0]), ac.multiply(o[0]), in.multiply(o[1]),
                                       in.multiply(o[2]) + un.multiply(o[0]), ac.multiply(o[1]),
                                       ac.multiply(o[2]) + un.multiply(o[1]), un.multiply(o[2])},
                                      1);

    // 25. the certificate, and the Lagrangian's minimizer if asked for
    Tensor tt;
    const Tensor at_best = priv_dual_certificate(w, C, off, lambda, minimizer ? &tt : nullptr);

    // 26. the minimizer is the negated sign of the sum
    if (minimizer) {
        *minimizer = tt.sign().negative(); // (N, K, q): the Lagrangian's minimizer
    }

    // 27. the certified bound
    return at_best;
}


// The certificate ---------------------------------------------------------------------------------

Tensor priv_dual_certificate(const Tensor &w, const Tensor &C, const Tensor &d,
                             const Tensor &lambda, Tensor *sum) {
    // 1. weak duality at every lambda >= 0, and at least lambda = 0's bound
    const Tensor at = priv_dual_value(w, C, d, lambda.maximum(0.0), sum);
    const Tensor low = at.maximum(w.abs().sum(-1).negative());

    // 2. an overflowed or NaN value bounds nothing
    return priv_sure_lower(low);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
