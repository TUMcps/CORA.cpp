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
// Last update:   01-December-2026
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
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_layers.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();


// Slots and indices -------------------------------------------------------------------------------

/// The slots of a count option (inf is every one).
int64_t aux_count(double option, int64_t n) {
    return std::isinf(option) ? n : std::min<int64_t>(n, int64_t(option));
}

/// The rows G (B, q, n) times M (n, m) as one product of a (B q, n) matrix, not B of them.
Tensor aux_rows_times(const Tensor &G, const Tensor &M) {
    const int64_t B = G.shape()[0], q = G.shape()[1];
    return G.reshape({B * q, G.shape()[2]}).matmul(M).reshape({B, q, M.shape()[1]});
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

/// The one-hot rows (..., k, n) of the indices idx (..., k).
Tensor aux_onehot(const Tensor &idx, int64_t n) {
    return idx.expand_dims(-1).equal(idx.arange_like(n).reshape({1, 1, n}));
}


// The activations ---------------------------------------------------------------------------------

/// The activation at the points (evaluate.cpp's).
Tensor aux_apply(Activation activation, const Tensor &x) { return priv_apply(activation, x); }

/// The derivative of the activation at the points as a slope (priv_derivative).
Tensor aux_derivative(Activation activation, const Tensor &x) {
    return priv_derivative(activation, x);
}

/// The points where f'(x) = m: +-2 atanh sqrt(1 - 4 m) for the
/// sigmoid, +-atanh sqrt(1 - m) for tanh, the slope clamped into the range of f'.
Tensor aux_extreme_point(Activation activation, const Tensor &m) {
    const double eps = machine_eps(m.dtype());
    if (activation == Activation::sigmoid) {
        return (1.0 - m.minimum(0.25) * 4.0).maximum(0.0).sqrt().atanh() * 2.0;
    }
    return (1.0 - m.maximum(eps).minimum(1.0)).maximum(0.0).sqrt().atanh();
}


// The lines ---------------------------------------------------------------------------------------

/// The poly_method "bounds": the secant slope and the least and largest
/// f(x) - m x over the extreme points inside [l, u] and the ends; that range's middle and radius.
PrivLine aux_bounds_line(Activation activation, const Tensor &l, const Tensor &u) {
    const auto f = [&](const Tensor &x) { return aux_apply(activation, x); };
    const Tensor width = u - l, center = (u + l) * 0.5;
    const double eps = machine_eps(l.dtype());
    const Tensor equal = width.less_equal(center.abs().maximum(1.0) * eps);
    const Tensor one = l.ones_like();
    const Tensor m = Tensor::where(equal, aux_derivative(activation, center),
                                   (f(u) - f(l)).divide(Tensor::where(equal, one, width)));
    // f(x) - m x is stationary in xu: its root stays out of autograd
    const Tensor xu = aux_extreme_point(activation, m).detach();
    // the least and the largest f(x) - m x over the candidates inside [l, u], the four at once
    const Tensor X = Tensor::stack({xu.negative(), xu, l, u}, 0);
    const Tensor D = f(X) - m.multiply(X);
    const Tensor inside = X.greater_equal(l).multiply(X.less_equal(u));
    const Tensor lo = Tensor::where(inside, D, D.full_like(D.shape(), kInf)).min(0);
    const Tensor hi = Tensor::where(inside, D, D.full_like(D.shape(), -kInf)).max(0);
    return {m, (hi + lo) * 0.5, (hi - lo) * 0.5};
}


// The reverse pass --------------------------------------------------------------------------------

/// The neurons (B, n) of the layer from first_id that an earlier split held at least 0 (-id) and
/// at most 0 (+id).
std::pair<Tensor, Tensor> aux_split_masks(int64_t first_id, const Tensor &l, const Tensor &splits) {
    const int64_t n = l.shape()[1];
    const Tensor ids = (l.arange_like(n) + double(first_id)).reshape({1, 1, n});
    const Tensor hit = splits.abs().expand_dims(-1).equal(ids);
    const Tensor lower = hit.multiply(splits.less(splits.zeros_like()).expand_dims(-1)).any(1);
    const Tensor upper = hit.multiply(splits.greater(splits.zeros_like()).expand_dims(-1)).any(1);
    return {lower, upper};
}

/// The clamped bounds and their partial derivatives: lc = lc_l l + lc_u u, uc = uc_l l + uc_u u
/// locally (the branch each min and max takes).
struct ClampJacobian {
    Tensor lc, uc, lc_l, lc_u, uc_l, uc_u;
};

ClampJacobian aux_clamp_jacobian(int64_t first_id, const Tensor &l, const Tensor &u,
                                 const Tensor &splits) {
    const Tensor zero = l.zeros_like(), one = l.ones_like();
    if (!splits.defined() || splits.shape()[1] == 0) {
        return {l, u, one, zero, zero, one};
    }
    const auto [lower, upper] = aux_split_masks(first_id, l, splits);
    // lc = max(l, min(u, 0)) where held at least 0
    const Tensor inner = u.minimum(zero);
    const Tensor take_l = l.greater_equal(inner);
    const Tensor lc = Tensor::where(lower, l.maximum(inner), l);
    const Tensor lc_l = Tensor::where(lower, take_l, one);
    const Tensor lc_u = Tensor::where(lower, (1.0 - take_l).multiply(u.less(zero)), zero);
    // uc = min(u, max(lc, 0)) where held at most 0
    const Tensor inner2 = lc.maximum(zero);
    const Tensor take_u = u.less_equal(inner2);
    const Tensor uc = Tensor::where(upper, u.minimum(inner2), u);
    const Tensor via_lc = Tensor::where(upper, (1.0 - take_u).multiply(lc.greater(zero)), zero);
    return {lc,
            uc,
            lc_l,
            lc_u,
            via_lc.multiply(lc_l),
            Tensor::where(upper, take_u, one) + via_lc.multiply(lc_u)};
}

/// The partial derivatives of a line's slope m, offset o and radius r in l and u.
struct LineJacobian {
    Tensor m_l, m_u, o_l, o_u, r_l, r_u;
};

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

/// The first and second derivative of the sigmoid or tanh.
std::pair<Tensor, Tensor> aux_derivatives(Activation activation, const Tensor &x) {
    if (activation == Activation::sigmoid) {
        const Tensor s = x.sigmoid(), d = s.multiply(1.0 - s);
        return {d, d.multiply(1.0 - s * 2.0)};
    }
    const Tensor t = x.tanh(), d = 1.0 - t.square();
    return {d, d.multiply(t) * -2.0};
}

/// The "bounds" line: m the secant (f'(c) on a point), lo and hi the least and largest f(x) - m
/// x over the candidates; at an extreme point d/dm = -x (f'(x) = m), at an end also f'(x) - m.
LineJacobian aux_bounds_jacobian(Activation activation, const Tensor &l, const Tensor &u) {
    const auto f = [&](const Tensor &x) { return aux_apply(activation, x); };
    const Tensor width = u - l, center = (u + l) * 0.5, zero = l.zeros_like(), one = l.ones_like();
    const double eps = machine_eps(l.dtype());
    const Tensor equal = width.less_equal(center.abs().maximum(1.0) * eps);
    const Tensor w = Tensor::where(equal, one, width);
    // the slope and its derivatives in l and u
    const Tensor dl = aux_derivatives(activation, l).first;
    const Tensor du = aux_derivatives(activation, u).first;
    const Tensor half_dd = aux_derivatives(activation, center).second * 0.5;
    const Tensor m =
        Tensor::where(equal, aux_derivatives(activation, center).first, (f(u) - f(l)).divide(w));
    const Tensor m_l = Tensor::where(equal, half_dd, (m - dl).divide(w));
    const Tensor m_u = Tensor::where(equal, half_dd, (du - m).divide(w));
    const Tensor xu = aux_extreme_point(activation, m);
    // the least and the largest candidate, with its x and its direct derivatives
    Tensor lo = l.full_like(l.shape(), kInf), hi = l.full_like(l.shape(), -kInf);
    Tensor lo_x = zero, hi_x = zero, lo_dl = zero, lo_du = zero, hi_dl = zero, hi_du = zero;
    const Tensor cands[] = {xu.negative(), xu, l, u};
    for (int i = 0; i < 4; ++i) {
        // f(x) - m x at the candidate, kept where it is inside [l, u] and the least or largest
        const Tensor &x = cands[i];
        const Tensor d = f(x) - m.multiply(x);
        const Tensor inside = x.greater_equal(l).multiply(x.less_equal(u));
        const Tensor dir_l = i == 2 ? dl - m : zero, dir_u = i == 3 ? du - m : zero;
        const Tensor below = inside.multiply(d.less(lo)), above = inside.multiply(d.greater(hi));
        lo = Tensor::where(below, d, lo);
        lo_x = Tensor::where(below, x, lo_x);
        lo_dl = Tensor::where(below, dir_l, lo_dl);
        lo_du = Tensor::where(below, dir_u, lo_du);
        hi = Tensor::where(above, d, hi);
        hi_x = Tensor::where(above, x, hi_x);
        hi_dl = Tensor::where(above, dir_l, hi_dl);
        hi_du = Tensor::where(above, dir_u, hi_du);
    }
    // the chain through m, then the offset and radius are the middle and half of [lo, hi]
    const Tensor lo_l = lo_dl - lo_x.multiply(m_l), lo_u = lo_du - lo_x.multiply(m_u);
    const Tensor hi_l = hi_dl - hi_x.multiply(m_l), hi_u = hi_du - hi_x.multiply(m_u);
    return {m_l,
            m_u,
            (hi_l + lo_l) * 0.5,
            (hi_u + lo_u) * 0.5,
            (hi_l - lo_l) * 0.5,
            (hi_u - lo_u) * 0.5};
}

/// The sigmoid's Singh line: m = min(f'(l), f'(u)), lo = f(l) - m l, hi = f(u) - m u.
LineJacobian aux_sigmoid_singh_jacobian(const Tensor &l, const Tensor &u) {
    const Tensor zero = l.zeros_like();
    const auto [dl, ddl] = aux_derivatives(Activation::sigmoid, l);
    const auto [du, ddu] = aux_derivatives(Activation::sigmoid, u);
    const Tensor use_l = dl.less_equal(du);
    const Tensor m = dl.minimum(du);
    const Tensor m_l = Tensor::where(use_l, ddl, zero), m_u = Tensor::where(use_l, zero, ddu);
    const Tensor lo_l = dl - m - l.multiply(m_l), lo_u = l.multiply(m_u).negative();
    const Tensor hi_l = u.multiply(m_l).negative(), hi_u = du - m - u.multiply(m_u);
    const Tensor sign =
        Tensor::where((u.sigmoid() - m.multiply(u)).greater_equal(l.sigmoid() - m.multiply(l)),
                      l.ones_like(), l.full_like(l.shape(), -1.0));
    return {m_l,
            m_u,
            (hi_l + lo_l) * 0.5,
            (hi_u + lo_u) * 0.5,
            sign.multiply(hi_l - lo_l) * 0.5,
            sign.multiply(hi_u - lo_u) * 0.5};
}

/// The line of x^2 (priv_square_line): m = l + u, o = -(l u + m^2 / 4) / 2, r = (u - l)^2 / 8.
LineJacobian aux_square_jacobian(const Tensor &l, const Tensor &u) {
    const Tensor one = l.ones_like(), mid = (l + u) * 0.5, quarter = (u - l) * 0.25;
    return {one, one, (u + mid) * -0.5, (l + mid) * -0.5, quarter.negative(), quarter};
}

/// The partial derivatives of priv_verify_line in l and u.
LineJacobian aux_line_jacobian(Activation activation, const Tensor &l, const Tensor &u,
                               const std::string &poly_method) {
    if (activation == Activation::relu) {
        return aux_relu_jacobian(l, u);
    }
    if (activation == Activation::square) {
        return aux_square_jacobian(l, u);
    }
    if (activation == Activation::sign || activation == Activation::floor ||
        activation == Activation::exp || activation == Activation::reciprocal ||
        activation == Activation::product || activation == Activation::cube ||
        activation == Activation::inverse || activation == Activation::sin ||
        activation == Activation::cos || activation == Activation::softplus ||
        activation == Activation::root || activation == Activation::inv_sqrt_root) {
        // steps' lines (sign, floor) do not move with the bounds; the others' here are held
        const Tensor zero = l.zeros_like();
        return {zero, zero, zero, zero, zero, zero};
    }
    if (poly_method == "bounds") {
        return aux_bounds_jacobian(activation, l, u);
    }
    if (activation == Activation::sigmoid) {
        return aux_sigmoid_singh_jacobian(l, u);
    }
    // tanh: the sigmoid's line at the doubled range, the slope times 4, the rest times 2
    const LineJacobian s = aux_sigmoid_singh_jacobian(l + l, u + u);
    return {s.m_l * 8.0, s.m_u * 8.0, s.o_l * 4.0, s.o_u * 4.0, s.r_l * 4.0, s.r_u * 4.0};
}

/// The line of layer k over its input set (c, G, dr) at the clamped bounds [lc, uc]: a product's
/// from the set itself, the others' from the bounds.
PrivLine aux_layer_line(const ZonoNet &net, std::size_t k, const Tensor &c, const Tensor &G,
                        const Tensor &dr, const Tensor &lc, const Tensor &uc) {
    if (net.activations[k] == Activation::product) {
        return priv_product_line(c, G, dr);
    }
    return priv_verify_line(net.activations[k], lc, uc, net.poly_method);
}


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

/// A softmax's upper line (ZonoNet::softmax layer k, nn_verification.md): p_i <= a_i - g_i
/// sum_t A_it e0_t d_t on the exps' inputs d in [ld, ud], the chord of exp over -log s at the
/// log-sum-exp's tangent at d0 = (ld + ud) / 2, e0 = exp(d0); ok: where it holds.
struct SoftmaxLine {
    Tensor ok, a, g, e0;
};

SoftmaxLine aux_softmax_line(const ZonoNet &net, std::size_t k, const Tensor &lc, const Tensor &uc,
                             const Tensor &ld, const Tensor &ud) {
    const double eps = machine_eps(lc.dtype());
    const Tensor zero = lc.zeros_like(), one = lc.ones_like();
    // the sums' range, y = -log s in [ylo, yhi] (a sum at most 0: none)
    const Tensor pos = lc.greater(zero).multiply(lc.isfinite()).multiply(uc.isfinite());
    const Tensor l = Tensor::where(pos, lc, one), u = Tensor::where(pos, uc.maximum(l), one);
    const Tensor ylo = u.log().negative(), yhi = l.log().negative();
    const Tensor plo = one.divide(u), phi = one.divide(l), width = yhi - ylo;
    // the chord's slope c >= 0 (1 / l on a point; any c >= 0 holds with the offset below)
    const Tensor wide = width.greater(phi.abs().maximum(1.0) * (16.0 * eps));
    const Tensor c =
        Tensor::where(wide, (phi - plo).divide(Tensor::where(wide, width, one)), phi).maximum(zero);
    // the offset at both ends (exp is convex: then above it between them), widened by 16 ulps
    const Tensor a = (plo - c.multiply(ylo)).maximum(phi - c.multiply(yhi)) +
                     (phi + c.multiply(ylo.abs() + yhi.abs())) * (16.0 * eps);
    // the log-sum-exp at d0: log S0, and S0's weighted d0 and half widths (sum_t w_t |d_t - d0_t|)
    const Tensor d0 = (ld + ud) * 0.5, e0 = d0.exp();
    const Tensor S0 = net.map(k, e0) + net.b[k];
    const Tensor good = pos.multiply(S0.greater(zero)).multiply(S0.isfinite());
    const Tensor S = Tensor::where(good, S0, one);
    const Tensor lse = S.log(), wd = net.map(k, e0.multiply(d0)).divide(S),
                 hw = net.map(k, e0.multiply((ud - ld) * 0.5)).divide(S);
    // a_i - c_i (lse - wd), widened by the rounding of the sums, the log and the weights
    const double terms = double(net.maps[k].inputs() + 4) * 4.0 * eps;
    const Tensor off =
        a - c.multiply(lse - wd) + c.multiply(lse.abs() + wd.abs() + hw + 1.0) * terms;
    const Tensor ok = good.multiply(off.isfinite()).multiply(hw.isfinite());
    return {ok, Tensor::where(ok, off, zero), Tensor::where(ok, c.divide(S), zero), e0};
}

/// The slopes' absolute values as a map of radii (the sign of a negative slope does not flip one).
Tensor aux_abs_slope(const Tensor &m) { return m.abs(); }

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
        rec.grad = aux_onehot(rec.slot_neurons, n).multiply(g.expand_dims(-1)).sum(1);
        start += rec.slot_values.shape()[1];
    }
    return gradient(0, in.values);
}


// The optimized slopes ----------------------------------------------------------------------------

/// Where a ReLU crosses zero at the (clamped) bounds.
Tensor aux_crossing(const Tensor &l, const Tensor &u) {
    const Tensor zero = l.zeros_like();
    return u.greater(zero).multiply(l.less(zero));
}

/// Where -a l is the larger end of relu(x) - a x over [l, u].
Tensor aux_alpha_left(const Tensor &l, const Tensor &u, const Tensor &a) {
    return a.multiply(l).negative().greater_equal(u - a.multiply(u));
}

/// The slopes of layer k, if alpha holds them and the layer is a ReLU.
const Tensor *aux_alpha_of(const ZonoNet &net, const std::vector<Tensor> *alpha, std::size_t k) {
    if (!alpha || k >= alpha->size() || !(*alpha)[k].defined()) {
        return nullptr;
    }
    return net.activations[k] == Activation::relu ? &(*alpha)[k] : nullptr;
}

/// A ReLU's line with the slope a in [0, 1] where it crosses zero: relu(x) - a x lies in [0, h]
/// over [l, u] with h = max(-a l, (1 - a) u), so the offset and the radius are h / 2.
PrivLine aux_alpha_line(const PrivLine &base, const Tensor &l, const Tensor &u, const Tensor &a) {
    const Tensor cross = aux_crossing(l, u);
    const Tensor half = a.multiply(l).negative().maximum(u - a.multiply(u)) * 0.5;
    return {Tensor::where(cross, a, base.slope), Tensor::where(cross, half, base.offset),
            Tensor::where(cross, half, base.radius)};
}

/// The partial derivatives of aux_alpha_line in l and u: the slope is held, h / 2 moves with the
/// larger end.
LineJacobian aux_alpha_jacobian(const LineJacobian &base, const Tensor &l, const Tensor &u,
                                const Tensor &a) {
    const Tensor cross = aux_crossing(l, u), left = aux_alpha_left(l, u, a);
    const Tensor zero = l.zeros_like();
    const Tensor h_l = Tensor::where(left, a.negative(), zero) * 0.5;
    const Tensor h_u = Tensor::where(left, zero, 1.0 - a) * 0.5;
    return {Tensor::where(cross, zero, base.m_l), Tensor::where(cross, zero, base.m_u),
            Tensor::where(cross, h_l, base.o_l),  Tensor::where(cross, h_u, base.o_u),
            Tensor::where(cross, h_l, base.r_l),  Tensor::where(cross, h_u, base.r_u)};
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
                const Tensor hot = aux_onehot(neurons, n);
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
            const ClampJacobian cl = aux_clamp_jacobian(rec.first_id, rec.l, rec.u, splits);
            const Activation act = net.activations[k];
            PrivLine line = aux_layer_line(net, k, c1, G1, dr1, cl.lc, cl.uc);
            LineJacobian J = aux_line_jacobian(net.activations[k], cl.lc, cl.uc, net.poly_method);
            const Tensor *a = aux_alpha_of(net, alpha, k);
            if (a) {
                line = aux_alpha_line(line, cl.lc, cl.uc, *a);
                J = aux_alpha_jacobian(J, cl.lc, cl.uc, *a);
            }
            const Tensor &m = line.slope;
            if (act == Activation::product || held) {
                // held slopes ([c_b; c_a] of a product): c2, G2, dr2 (by |m|) linear in c1, G1, dr1
                g_c = priv_slope_times_t(act, m, g_c);
                g_gen = priv_slope_times_t(act, m.expand_dims(1), g_gen);
                g_dr = dr1.defined() ? priv_slope_times_t(act, aux_abs_slope(m), g_dr) : Tensor();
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
                    (*g_alpha)[k] = Tensor::where(aux_crossing(cl.lc, cl.uc),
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
                g_dr = dr1.defined() ? g_dr.multiply(aux_abs_slope(m)) + g_rad : Tensor();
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

// A product's planes ------------------------------------------------------------------------------

/// A product layer's plane per row: y = a b at least (Lambda >= 0) or at most (Lambda < 0)
/// sa a + sb b + off, the set's line mixed with McCormick's planes; p1, p2, z: the planes mixed.
struct ProductPlanes {
    Tensor ly, mix, sa, sb, off; ///< (B, R, m): the outputs' Lambda, the mix, the plane
    Tensor za, zb, zo, p1a, p1b, o1, p2a, p2b, o2;
};

/// The planes of a product layer at its bounds [lc, uc] (B, n), the set's line (slope sl, offsets
/// bl below and bu above, (B, n)) and the rows' Lambda (B, R, n) with their mix and side.
ProductPlanes aux_product_planes(const Tensor &lc, const Tensor &uc, const Tensor &sl,
                                 const Tensor &bl, const Tensor &bu, const Tensor &lam,
                                 const Tensor &mix, const Tensor &side) {
    const auto e = [](const Tensor &t) { return priv_halves(t).first.expand_dims(1); };
    const auto f = [](const Tensor &t) { return priv_halves(t).second.expand_dims(1); };
    // McCormick's planes only where the four bounds are finite
    const Tensor ok = lc.isfinite().multiply(uc.isfinite());
    const Tensor both = e(ok).multiply(f(ok)), zero = lc.zeros_like({1});
    const Tensor la = Tensor::where(both, e(lc), zero), ua = Tensor::where(both, e(uc), zero);
    const Tensor lb = Tensor::where(both, f(lc), zero), ub = Tensor::where(both, f(uc), zero);
    ProductPlanes P;
    P.ly = priv_halves(lam).first;
    const Tensor up = P.ly.less(zero); // the rows that read a plane above
    // McCormick's two planes below (above): docs/nn_verification.md, "A product's planes"
    P.p1a = Tensor::where(up, ub, lb);
    P.p1b = la;
    P.o1 = Tensor::where(up, la.multiply(ub), la.multiply(lb)).negative();
    P.p2a = Tensor::where(up, lb, ub);
    P.p2b = ua;
    P.o2 = Tensor::where(up, ua.multiply(lb), ua.multiply(ub)).negative();
    P.za = e(sl);
    P.zb = f(sl);
    P.zo = Tensor::where(up, e(bu), e(bl));
    P.mix = Tensor::where(both, mix.maximum(0.0).minimum(1.0), zero);
    const Tensor s = side.maximum(0.0).minimum(1.0);
    const auto blend = [&](const Tensor &z, const Tensor &p1, const Tensor &p2) {
        return z + P.mix.multiply(p2 + s.multiply(p1 - p2) - z);
    };
    P.sa = blend(P.za, P.p1a, P.p2a);
    P.sb = blend(P.zb, P.p1b, P.p2b);
    // the rounding of the mixed slopes and offsets: 16 ulps of the planes' sizes, outward
    const Tensor wa = la.abs() + ua.abs(), wb = lb.abs() + ub.abs();
    const Tensor size = wa.multiply(wb + P.za.abs()) + wb.multiply(P.zb.abs()) + P.zo.abs();
    const Tensor widen = P.mix.multiply(size) * (16.0 * machine_eps(lc.dtype()));
    const Tensor off = blend(P.zo, P.o1, P.o2);
    P.off = Tensor::where(up, off + widen, off - widen);
    return P;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The lines and intervals of a layer --------------------------------------------------------------

Tensor priv_relu_chord_offset(const Tensor &l, const Tensor &u, const Tensor &chord) {
    // 1. -chord l alone can fall below relu(u) = u once the slope is rounded: the larger of the two
    return chord.multiply(l).negative().maximum(u - chord.multiply(u));
}

PrivLine priv_alpha_line(const PrivLine &base, const Tensor &l, const Tensor &u, const Tensor &a) {
    // 1. the line of the neuron at its slope
    return aux_alpha_line(base, l, u, a);
}

std::pair<Tensor, Tensor> priv_box_image(const ZonoNet &net, std::size_t k, const Tensor &lo,
                                         const Tensor &hi) {
    // 1. the image of the boxes under the layer
    return aux_box_image(net, k, lo, hi);
}

// NOLINT(length): one case per activation
PrivLine priv_verify_line(Activation activation, const Tensor &l, const Tensor &u,
                          const std::string &poly_method) {
    // 1. x^2 has one line in both methods (a ReLU follows below)
    if (activation == Activation::square) {
        return priv_square_line(l, u);
    }

    // 2. the sign's line
    if (activation == Activation::sign) {
        return priv_sign_line(l, u);
    }

    // 3. the floor's line
    if (activation == Activation::floor) {
        return priv_floor_line(l, u);
    }

    // 4. the exp's line
    if (activation == Activation::exp) {
        return priv_exp_line(l, u);
    }

    // 5. the reciprocal's line
    if (activation == Activation::reciprocal) {
        return priv_reciprocal_line(l, u);
    }

    // 6. the cube's line
    if (activation == Activation::cube) {
        return priv_cube_line(l, u);
    }

    // 7. the inverse's line
    if (activation == Activation::inverse) {
        return priv_inverse_line(l, u);
    }

    // 8. the sin's or cos's line
    if (activation == Activation::sin || activation == Activation::cos) {
        return priv_trig_line(l, u, activation == Activation::cos);
    }

    // 9. refused: a product's line needs its set
    if (activation == Activation::product) {
        CORA_FAIL(Error::not_supported, "a product's line needs its set");
    }
    // 10. softplus, root and inv_sqrt_root: Singh's line is the one line of both methods
    if (activation == Activation::softplus || activation == Activation::root ||
        activation == Activation::inv_sqrt_root) {
        return priv_monotone_line(activation, l, u, false);
    }

    // 11. refused: a group sort has no line
    if (activation == Activation::group_sort) {
        CORA_FAIL(Error::not_supported, "a group sort has no line (CORA throws too)");
    }

    // 12. a ReLU, or Singh's line, by the options' line
    if (activation == Activation::relu || poly_method == "singh") {
        return priv_line(activation, l, u, NnOptions{});
    }

    // 13. the line by the bounds
    if (poly_method == "bounds") {
        return aux_bounds_line(activation, l, u);
    }

    // 14. refused: no other method exists
    CORA_FAIL(Error::wrong_field_value,
              "the poly_method '" + poly_method + "' is unknown; use 'bounds' or 'singh'");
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
    return x.shape().size() == 3 ? aux_rows_times(x, W[k]) : x.matmul(W[k]);
}

Tensor ZonoNet::map_abs(std::size_t k, const Tensor &x) const {
    // 1. a convolution or a gather by its plan
    if (!W[k].defined()) {
        return maps[k].abs_rows(x);
    }

    // 2. a matrix: one product of the batch's rows
    return x.shape().size() == 3 ? aux_rows_times(x, abs_w[k]) : x.matmul(abs_w[k]);
}

Tensor ZonoNet::map_t(std::size_t k, const Tensor &y) const {
    // 1. a convolution or a gather by its plan
    if (!W[k].defined()) {
        return maps[k].rows_t(y);
    }

    // 2. a matrix: one product of the batch's rows
    return y.shape().size() == 3 ? aux_rows_times(y, WT[k]) : y.matmul(WT[k]);
}

Tensor ZonoNet::map_abs_t(std::size_t k, const Tensor &y) const {
    // 1. a convolution or a gather by its plan
    if (!W[k].defined()) {
        return maps[k].abs_rows_t(y);
    }

    // 2. a matrix: one product of the batch's rows
    return y.shape().size() == 3 ? aux_rows_times(y, abs_wT[k]) : y.matmul(abs_wT[k]);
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
    // 1. the source's map of its output
    const Tensor &x = outs[std::size_t(sources[k] + 1)];
    Tensor z = absolute ? map_abs(k, x) : map(k, x);

    // 2. plus each residual's map of its source
    for (std::size_t i = 0; i < residuals[k].size(); ++i) {
        z = z + residual(k, i, outs[std::size_t(residuals[k][i].source + 1)], absolute, false);
    }

    // 3. the layer's linear output
    return z;
}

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

Tensor ZonoNet::evaluate(const Tensor &x) const {
    // 1. the outputs so far, from the input x; those a later layer reads are kept
    std::vector<Tensor> outs{x};

    // 2. each layer: its linear part, the bias and the activation
    for (std::size_t k = 0; k < W.size(); ++k) {
        check_deadline(deadline);
        // the layer's linear part and activation; an output no later layer reads is dropped
        outs.push_back(aux_apply(activations[k], linear(k, outs) + b[k]));
        if (!kept[k]) {
            outs[k] = Tensor();
        }
    }

    // 3. the last layer's output
    return outs.back();
}


// Points ------------------------------------------------------------------------------------------

// NOLINT(length): the forward and the backward pass over the layers
ZonoSensitivity ZonoNet::sensitivity(const Tensor &x) const {
    // 1. the inputs of the activations and the outputs of the layers, forward from x
    std::vector<Tensor> pre, outs{x};

    // 2. each layer's input to its activation, and its output
    for (std::size_t k = 0; k < W.size(); ++k) {
        check_deadline(deadline);
        pre.push_back(linear(k, outs) + b[k]);
        outs.push_back(aux_apply(activations[k], pre.back()));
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


// Sets --------------------------------------------------------------------------------------------

// NOLINT(length): one statement per member of the zonotope
ZonoInput ZonoNet::input_zonotope(const Tensor &x, const Tensor &r, const Tensor &dims_) const {
    // 1. the generators' dimensions (the first q0, or given), their values and one-hot rows
    const Tensor dims =
        dims_.defined()
            ? dims_
            : r.arange_like(n0).slice(0, 0, q0).reshape({1, q0}).broadcast_to({x.shape()[0], q0});
    const Tensor values = r.take_along_axis(dims, 1);
    const Tensor hot = aux_onehot(dims, n0);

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

std::pair<Tensor, Tensor> ZonoNet::clamp(int64_t first_id, const Tensor &l, const Tensor &u,
                                         const Tensor &splits) const {
    // 1. the neurons that the splits constrain: -id at least 0, +id at most 0
    const auto [lower, upper] = aux_split_masks(first_id, l, splits);

    // 2. the bounds clamped to the splits' side of 0
    const Tensor zero = l.zeros_like();
    const Tensor lc = Tensor::where(lower, l.maximum(u.minimum(zero)), l);
    const Tensor uc = Tensor::where(upper, u.minimum(lc.maximum(zero)), u);

    // 3. the clamped bounds
    return {lc, uc};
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

    // 3. whether there are splits; pending errors (no record: diagonal until the next linear map)
    const bool split = splits.defined() && splits.shape()[1] > 0;
    Tensor pending_values, pending_neurons;
    bool pending_all = false;

    // 4. the pending errors as rows of the next layer's map
    const auto take_pending = [&](std::size_t k) {
        const int64_t B = pending_values.shape()[0], dn = pending_values.shape()[1];
        // a convolution or a gather maps the error block (B, dn, n) itself
        if (!W[k].defined()) {
            const int64_t n = maps[k].inputs();
            return map(k, aux_onehot(pending_neurons, n).multiply(pending_values.expand_dims(-1))) +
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

    // 5. a graph's outputs that more than the next layer read (states[j + 1]; 0: the input)
    struct State {
        Tensor c, dr, G;
    };
    std::vector<State> states(chain ? 0 : W.size() + 1);

    // 6. the graph's states start with the input
    if (!chain) {
        states[0] = {c, dr, G};
    }

    // 7. a layer's output interval at its clamped bounds, for a sole reader (aux_reads_range)
    std::vector<std::pair<Tensor, Tensor>> ranges(W.size());
    std::vector<bool> range_read(W.size(), false);

    // 8. the layers whose output interval a later layer reads
    for (std::size_t k = 0; k < W.size(); ++k) {
        if (aux_reads_range(*this, k)) {
            range_read[std::size_t(sources[k])] = true;
        }
    }

    // 9. the layers in turn: the linear layer, the activation's lines and the new error generators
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
        // the bounds of every neuron (CORALean's interval of a zonotope), then the split clamps
        const Tensor r = G.abs().sum(1);
        const Tensor mid = c + 0.0;
        Tensor l = (mid - 0.0) - r, u = (mid + 0.0) + r;
        if (dr.defined()) {
            l = l - dr;
            u = u + dr;
        }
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
        const auto [lc, uc] = split ? clamp(first_ids[k], l, u, splits) : std::pair{l, u};
        if (range_read[k]) {
            ranges[k] = aux_range(activations[k], lc, uc);
        }
        PrivLine line = aux_layer_line(*this, k, c, G, dr, lc, uc);
        if (const Tensor *a = aux_alpha_of(*this, alpha, k)) {
            line = aux_alpha_line(line, lc, uc, *a);
        }
        // held lines: constants for autograd (CORA's exact_backprop false), the same values
        if (hold_lines) {
            const auto held = [](const Tensor &t) { return t.defined() ? t.detach() : t; };
            line = {held(line.slope), held(line.offset), held(line.radius)};
        }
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
        c = priv_slope_times(act, line.slope, c) + 0.0 + middle;
        G = priv_slope_times(act, line.slope.expand_dims(1), G) + 0.0;
        if (dr.defined()) {
            dr = priv_slope_times(act, aux_abs_slope(line.slope), dr);
        }
        // the errors: a generator per slot neuron, the rest into the interval center
        const int64_t B = reach.shape()[0], n = reach.shape()[1];
        int64_t dn = slots[k];
        if (dynamic_slot_bytes > 0 && !record && dn > 0) {
            // the neurons with an error, as many as the bytes of the generators allow
            const auto with = int64_t(reach.greater(reach.zeros_like()).sum(1).max().item());
            const int64_t room = dynamic_slot_bytes / (8 * B * n) - G.shape()[1];
            dn = std::max<int64_t>(0, std::min({dn, with, room}));
        }
        // no slot: every error into the interval center; else the slots' neurons by the order
        if (dn == 0) {
            dr = dr.defined() ? dr + reach : reach;
        } else {
            Tensor neurons;
            if (dn == n || approx_error_order == "sequential") {
                neurons =
                    reach.arange_like(n).slice(0, 0, dn).reshape({1, dn}).broadcast_to({B, dn});
            } else if (approx_error_order == "length" ||
                       approx_error_order == "sensitivity*length") {
                const bool sens = approx_error_order == "sensitivity*length" && layer_sens &&
                                  (*layer_sens)[k].defined();
                const Tensor score = sens ? reach.multiply((*layer_sens)[k]) : reach;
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
            const Tensor hot = defer && dn == n ? Tensor() : aux_onehot(neurons, n);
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


// Gradients ---------------------------------------------------------------------------------------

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


// The net of a batch ------------------------------------------------------------------------------

// NOLINT(length): one statement per member of the net
ZonoNet priv_batch_net(const NeuralNetwork &nn, int64_t q, const ZonotopeBatchOptions &options) {
    // 1. every input generator is a factor of the batch (the net would clamp q to the inputs)
    ZonoNet zono(nn, double(q), options.num_approx_err, options.poly_method,
                 options.approx_error_order);
    zono.q0 = zono.q = q;
    int64_t widest = 0;

    // 2. the factors with the slots of every layer, and the widest activation layer
    for (std::size_t k = 0; k < nn.pairs().layers.size(); ++k) {
        zono.q += zono.slots[k];
        if (nn.pairs().activations[k] != Activation::identity) {
            widest = std::max(widest, zono.widths[k]);
        }
    }

    // 3. an error without a generator goes to the interval center; the options' held lines
    zono.interval_center =
        std::isfinite(options.num_approx_err) && int64_t(options.num_approx_err) < widest;
    zono.hold_lines = options.hold_lines;

    // 4. the net
    return zono;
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
        const bool split = splits.defined() && splits.shape()[1] > 0;
        const auto [lc, uc] =
            split ? net.clamp(rec.first_id, rec.l, rec.u, splits) : std::pair{rec.l, rec.u};
        // the chord's slope if crossing, else 0 or 1, where a later step may make the neuron cross
        const Tensor cross = aux_crossing(lc, uc);
        const Tensor fixed = uc.greater(uc.zeros_like()).multiply(1.0 - cross);
        alpha[k] = Tensor::where(cross, uc.divide((uc - lc).maximum(numerics::kTiny)), fixed);
    }

    // 3. the slopes
    return alpha;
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
    const bool split = splits.defined() && splits.shape()[1] > 0;

    // 10. the bounds of a layer's lines: given (opt->bounds), else the record's; a softmax's Lambda
    const auto bounds_of = [&](std::size_t k, const ZonoLayerRecord &rec) {
        const bool given =
            opt && opt->bounds && k < opt->bounds->l.size() && opt->bounds->l[k].defined();
        return given   ? std::pair{opt->bounds->l[k], opt->bounds->u[k]}
               : split ? net.clamp(rec.first_id, rec.l, rec.u, splits)
                       : std::pair{rec.l, rec.u};
    };
    std::vector<Tensor> soft_lam(top);

    // 11. back through the layers: the lines' coefficients
    for (std::size_t k = top; k-- > 0;) {
        check_deadline(net.deadline);
        const bool active = net.activations[k] != Activation::identity;
        const ZonoLayerRecord *rec = active ? &out.layers[--next] : nullptr;
        Tensor lam = std::move(lams[k + 1]);
        if (!lam.defined()) {
            continue; // an output that no layer of the pass reads
        }
        if (active) {
            auto [lc, uc] = bounds_of(k, *rec);
            const Tensor *sign = sign_of(k);
            if (sign) {
                // a split neuron's bounds on its side: [max(l, 0), u] or [l, min(u, 0)] (clamp)
                const Tensor zero = lc.zeros_like();
                lc = Tensor::where(sign->less(zero), lc.maximum(uc.minimum(zero)), lc);
                uc = Tensor::where(sign->greater(zero), uc.minimum(lc.maximum(zero)), uc);
            }
            Tensor sl, su, bl, bu, cross;
            if (net.activations[k] == Activation::relu) {
                // the chord above, a slope in [0, 1] below (alpha, else CROWN's 0 or 1)
                const Tensor zero = lc.zeros_like(), one = lc.ones_like();
                cross = aux_crossing(lc, uc);
                const Tensor on = lc.greater_equal(zero);
                const Tensor chord = uc.divide((uc - lc).maximum(numerics::kTiny));
                su = Tensor::where(cross, chord, on);
                bu = Tensor::where(cross, priv_relu_chord_offset(lc, uc, chord), zero);
                const Tensor *a = aux_alpha_of(net, alpha, k);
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
                if (kept_lines && kept_lines->line.size() < top) {
                    kept_lines->line.resize(top);
                }
                const bool known = kept_lines && kept_lines->line[k].slope.defined();
                const PrivLine line =
                    known ? kept_lines->line[k]
                          : aux_layer_line(net, k, rec->c_in, rec->G_in, rec->dr_in, lc, uc);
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
                if (kept_lines && kept_lines->soft.size() < top) {
                    kept_lines->soft.resize(top);
                }
                if (kept_lines && !kept_lines->soft[k].empty()) {
                    const std::vector<Tensor> &v = kept_lines->soft[k];
                    soft = {v[0], v[1], v[2], v[3]};
                } else {
                    soft = aux_softmax_line(net, k, lc, uc, ld, ud);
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
                planes =
                    aux_product_planes(lc, uc, sl, bl, bu, lam, (*mix)[k], (*opt->product_side)[k]);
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
            if (sign && beta && k < beta->size() && (*beta)[k].defined()) {
                lam = lam + (*beta)[k].maximum(0.0).multiply(sign->expand_dims(1));
            }
        }
        // the linear layer
        constant = constant + lam.multiply(net.b[k]).sum(-1);
        net.linear_t(k, lam, lams);
    }

    // 12. the bound over the input interval
    const Tensor &lam = lams[0];
    const Tensor value = lam.matmul(x.expand_dims(-1)).squeeze(-1) -
                         lam.abs().matmul(rad.expand_dims(-1)).squeeze(-1) + constant;

    // 13. the corner of the minimum, if asked for
    if (opt && opt->corner) {
        *opt->corner = x.expand_dims(1) - lam.sign().multiply(rad.expand_dims(1));
    }

    // 14. the input's coefficients, if asked for
    if (opt && opt->affine) {
        opt->affine->input = lam;
    }

    // 15. the bound itself, if no gradient follows
    if (!reverse) {
        return value;
    }

    // 16. storage for the gradient in the slopes: one entry per layer
    if (g_alpha) {
        g_alpha->assign(top, Tensor());
    }

    // 17. storage for the gradient in a node's multipliers
    if (g_beta) {
        g_beta->assign(top, Tensor());
    }

    // 18. storage for the gradient in the products' mix
    if (g_mix) {
        g_mix->assign(top, Tensor());
    }

    // 19. storage for the gradient in the products' side
    if (g_side) {
        g_side->assign(top, Tensor());
    }

    // 20. the corner of the minimum, and the input of an exp layer that a softmax's line reads
    std::vector<Tensor> gs{x.expand_dims(1) - lam.sign().multiply(rad.expand_dims(1))};
    Tensor d_in; // the input of an exp layer that a softmax's upper line reads

    // 21. the reverse through the layers: each layer's input at the corner, and the gradients
    for (std::size_t k = 0; k < top; ++k) {
        check_deadline(net.deadline);
        // layer k's input at the corner, through its linear part
        const Tensor g = net.linear(k, gs) + net.b[k];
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

    // 22. the bound
    return value;
}


// The slopes of the lines -------------------------------------------------------------------------

// NOLINT(length): the ascent of the slopes, which holds the lines across steps
Tensor priv_backward_alpha(const ZonoPropagation &out, const ZonoNet &net, const Tensor &splits,
                           const Tensor &x, const Tensor &rad, const Tensor &rows,
                           int64_t iterations, double step, double deadline) {
    // 1. the numbers of sets and rows, whether there are splits, and Adam's constants
    const int64_t B = x.shape()[0], R = rows.shape()[0];
    const bool split = splits.defined() && splits.shape()[1] > 0;
    constexpr double kB1 = 0.9, kB2 = 0.999;

    // 2. per activation layer the lines at the clamped bounds, a ReLU's lower slope free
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
            // the chord above where the neuron crosses zero, the identity or zero elsewhere
            const Tensor zero = lc.zeros_like(), on = lc.greater_equal(zero);
            L.cross = aux_crossing(lc, uc);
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
            const PrivLine line = aux_layer_line(net, k, rec.c_in, rec.G_in, rec.dr_in, lc, uc);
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
        const Tensor value =
            lam.matmul(xe).squeeze(-1) - lam.abs().matmul(re).squeeze(-1) + constant;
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
            Tensor g = net.linear(k, gs) + net.b[k];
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
