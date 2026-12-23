// priv_zono_activations - the lines of activations without a CORALean theorem
//
// The lines, their derivatives, a softmax's line and a product's planes for the activations other
// than ReLU and Singh's sigmoid and tanh (priv_zono_batch.cpp): bounds by the extreme points,
// monotone lines, McCormick's planes. No CORALean theorem covers verify's use of them.
//
// See also: priv_zono_batch.h, priv_zono_batch.cpp

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the parts of the batched zonotope without a CORALean theorem
// CORA.cpp: coracpp/neuralNetwork/zono_activations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <cstddef>
#include <limits>
#include <string>
#include <utility>

namespace cora::nn {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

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


// The lines of the other activations --------------------------------------------------------------

/// priv_other_line.
PrivLine aux_other_line(Activation activation, const Tensor &l, const Tensor &u,
                        const std::string &poly_method) {
    // x^2 has one line in both methods
    if (activation == Activation::square) {
        return priv_square_line(l, u);
    }

    // the sign's line
    if (activation == Activation::sign) {
        return priv_sign_line(l, u);
    }

    // the floor's line
    if (activation == Activation::floor) {
        return priv_floor_line(l, u);
    }

    // the exp's line
    if (activation == Activation::exp) {
        return priv_exp_line(l, u);
    }

    // the reciprocal's line
    if (activation == Activation::reciprocal) {
        return priv_reciprocal_line(l, u);
    }

    // the cube's line
    if (activation == Activation::cube) {
        return priv_cube_line(l, u);
    }

    // the inverse's line
    if (activation == Activation::inverse) {
        return priv_inverse_line(l, u);
    }

    // the sin's or cos's line
    if (activation == Activation::sin || activation == Activation::cos) {
        return priv_trig_line(l, u, activation == Activation::cos);
    }

    // refused: a product's line needs its set
    if (activation == Activation::product) {
        CORA_FAIL(Error::not_supported, "a product's line needs its set");
    }
    // softplus, root and inv_sqrt_root: Singh's line is the one line of both methods
    if (activation == Activation::softplus || activation == Activation::root ||
        activation == Activation::inv_sqrt_root) {
        return priv_monotone_line(activation, l, u, false);
    }

    // refused: a group sort has no line
    if (activation == Activation::group_sort) {
        CORA_FAIL(Error::not_supported, "a group sort has no line (CORA throws too)");
    }

    // Singh's line, by the options' line
    if (poly_method == "singh") {
        return priv_line(activation, l, u, NnOptions{});
    }

    // the line by the bounds
    if (poly_method == "bounds") {
        return aux_bounds_line(activation, l, u);
    }

    // refused: no other method exists
    CORA_FAIL(Error::wrong_field_value,
              "the poly_method '" + poly_method + "' is unknown; use 'bounds' or 'singh'");
}


// The derivatives ---------------------------------------------------------------------------------

/// priv_other_jacobian.
LineJacobian aux_other_jacobian(Activation activation, const Tensor &l, const Tensor &u,
                                const std::string &poly_method) {
    // x^2's line
    if (activation == Activation::square) {
        return aux_square_jacobian(l, u);
    }
    // the lines held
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
    // the lines by the bounds, and Singh's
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


// A softmax's line --------------------------------------------------------------------------------

/// priv_softmax_line.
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


// A product's planes ------------------------------------------------------------------------------

/// priv_product_planes.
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


// The lines ---------------------------------------------------------------------------------------

PrivLine priv_other_line(Activation activation, const Tensor &l, const Tensor &u,
                         const std::string &poly_method) {
    // 1. the line of the activation
    return aux_other_line(activation, l, u, poly_method);
}

LineJacobian priv_other_jacobian(Activation activation, const Tensor &l, const Tensor &u,
                                 const std::string &poly_method) {
    // 1. its derivatives in l and u
    return aux_other_jacobian(activation, l, u, poly_method);
}


// The line of a softmax ---------------------------------------------------------------------------

SoftmaxLine priv_softmax_line(const ZonoNet &net, std::size_t k, const Tensor &lc, const Tensor &uc,
                              const Tensor &ld, const Tensor &ud) {
    // 1. the line of the sums' log
    return aux_softmax_line(net, k, lc, uc, ld, ud);
}


// The planes of a product -------------------------------------------------------------------------

ProductPlanes priv_product_planes(const Tensor &lc, const Tensor &uc, const Tensor &sl,
                                  const Tensor &bl, const Tensor &bu, const Tensor &lam,
                                  const Tensor &mix, const Tensor &side) {
    // 1. the planes mixed per row
    return aux_product_planes(lc, uc, sl, bl, bu, lam, mix, side);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
