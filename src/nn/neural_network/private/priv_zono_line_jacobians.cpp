// priv_zono_line_jacobians - the derivatives of the activations' lines in their bounds
//
// The partial derivatives of a line's slope, offset and radius in l and u for the reverse pass: the
// square's, Singh's sigmoid and tanh, and the line by the secant (priv_bounds_line.cpp); the other
// lines are held (derivative 0).
//
// See also: priv_zono_batch.h, priv_zono_lines.cpp, priv_bounds_line.cpp

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       22-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA differentiates its own lines
// CORA.cpp: coracpp/neuralNetwork/zono_line_jacobians
// CORALean: NN/Layers/Theorems/Real/SecantLineJacobianIsDerivativeOf.lean,
// CORALean: NN/Layers/Theorems/Real/SinghLineJacobianIsDerivativeOf.lean,
// CORALean: NN/Layers/Theorems/SquareChordTangentRelaxationLineJacobian.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_bounds_line.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <string>
#include <utility>

namespace cora::nn {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The line by the secant --------------------------------------------------------------------------

/// The derivatives of the slope in l and u: the secant's, or those of the bracket's end; dl and du
/// the sigmoid's at the ends.
std::pair<Tensor, Tensor> aux_slope_jacobian(const SigmoidSlope &s, const Tensor &dl,
                                             const Tensor &du) {
    const auto pick = [&](const Tensor &secant, const Tensor &high, const Tensor &low) {
        return Tensor::where(s.secant, secant, Tensor::where(s.upper, high, low));
    };
    return {
        pick((s.m - dl).divide(s.width), s.at_u.multiply(dl).negative(), s.mirror_u.multiply(dl)),
        pick((du - s.m).divide(s.width), s.mirror_l.multiply(du), s.at_l.multiply(du).negative())};
}

/// The derivatives of the sigmoid's line. s(x) - m x grows on [-xu, xu] and falls outside: largest
/// at l or at xu clipped to [l, u], least at u or at the clipped -xu. In m its derivative is -x at
/// such a point x, and where x is an end, s'(x) - m in that end.
LineJacobian aux_sigmoid_jacobian(const SigmoidSlope &s, const Tensor &l, const Tensor &u) {
    const Tensor &m = s.m, zero = l.zeros_like();
    const Tensor dl = s.at_l.multiply(1.0 - s.at_l), du = s.at_u.multiply(s.mirror_u);
    const auto [m_l, m_u] = aux_slope_jacobian(s, dl, du);
    // the stationary points +-2 atanh sqrt(1 - 4 m) (by log as the oracle), clipped, and the values
    const Tensor root = (1.0 - m.minimum(0.25) * 4.0).maximum(0.0).sqrt();
    const Tensor xu = (1.0 + root).divide(1.0 - root).log() * 0.5 * 2.0;
    const Tensor xt = xu.maximum(l).minimum(u), xb = xu.negative().maximum(l).minimum(u);
    const Tensor vt = xt.sigmoid() - m.multiply(xt), vb = xb.sigmoid() - m.multiply(xb);
    const Tensor vl = s.at_l - m.multiply(l), vu = s.at_u - m.multiply(u);
    const Tensor top = Tensor::where(vt.greater(vl), xt, l);
    const Tensor low = Tensor::where(vb.less(vu), xb, u);
    // the largest and the least value in l and u: the chain through m, and through x at an end
    const Tensor slope_l = dl - m, slope_u = du - m;
    const auto chain = [&](const Tensor &x) {
        const Tensor at_l = x.equal(l), at_u = (1.0 - at_l).multiply(x.equal(u));
        return std::pair{Tensor::where(at_l, slope_l, zero) - x.multiply(m_l),
                         Tensor::where(at_u, slope_u, zero) - x.multiply(m_u)};
    };
    const auto [hi_l, hi_u] = chain(top);
    const auto [lo_l, lo_u] = chain(low);
    // the rounding's share (1 + m max(|l|, |u|)) 16 eps, m >= 0
    const Tensor size_l = l.abs(), size_u = u.abs(), reach = size_l.maximum(size_u);
    const Tensor l_larger = size_l.greater_equal(size_u);
    const Tensor share_l =
        m_l.multiply(reach) + Tensor::where(l_larger, m.multiply(l.sign()), zero);
    const Tensor share_u =
        m_u.multiply(reach) + Tensor::where(l_larger, zero, m.multiply(u.sign()));
    return {m_l,
            m_u,
            (hi_l + lo_l) * 0.5,
            (hi_u + lo_u) * 0.5,
            (hi_l - lo_l) * 0.5 + share_l * priv_sigmoid_rounding(l),
            (hi_u - lo_u) * 0.5 + share_u * priv_sigmoid_rounding(l)};
}

/// tanh's derivatives by the chain through the doubled range.
LineJacobian aux_tanh_jacobian(const LineJacobian &s) {
    return {s.m_l * 8.0, s.m_u * 8.0, s.o_l * 4.0, s.o_u * 4.0, s.r_l * 4.0, s.r_u * 4.0};
}


// The other lines ---------------------------------------------------------------------------------

/// The sigmoid's Singh line: m = min(f'(l), f'(u)), lo = f(l) - m l, hi = f(u) - m u.
LineJacobian aux_sigmoid_singh_jacobian(const Tensor &l, const Tensor &u) {
    const Tensor zero = l.zeros_like();
    const auto [dl, ddl] = priv_derivatives(Activation::sigmoid, l);
    const auto [du, ddu] = priv_derivatives(Activation::sigmoid, u);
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

/// The line of x^2 (priv_square_line): m = l + u, o = -(l u + m^2 / 4) / 2, r = (u - l)^2 / 8;
/// the rounding's margin in r, 8 eps max(l^2, u^2), is left out.
LineJacobian aux_square_jacobian(const Tensor &l, const Tensor &u) {
    const Tensor one = l.ones_like(), mid = (l + u) * 0.5, quarter = (u - l) * 0.25;
    return {one, one, (u + mid) * -0.5, (l + mid) * -0.5, quarter.negative(), quarter};
}

/// The derivatives of the line that priv_other_line picks.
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
        return priv_bounds_jacobian(activation, l, u);
    }

    // refused: no other method exists
    if (poly_method != "singh") {
        CORA_FAIL(Error::wrong_field_value,
                  "the poly_method '" + poly_method + "' is unknown; use 'bounds' or 'singh'");
    }

    if (activation == Activation::sigmoid) {
        return aux_sigmoid_singh_jacobian(l, u);
    }
    // tanh: the sigmoid's line at the doubled range, the slope times 4, the rest times 2
    const LineJacobian s = aux_sigmoid_singh_jacobian(l + l, u + u);
    return {s.m_l * 8.0, s.m_u * 8.0, s.o_l * 4.0, s.o_u * 4.0, s.r_l * 4.0, s.r_u * 4.0};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> priv_derivatives(Activation activation, const Tensor &x) {
    // 1. the sigmoid s: s (1 - s), then times 1 - 2 s
    if (activation == Activation::sigmoid) {
        const Tensor s = x.sigmoid(), d = s.multiply(1.0 - s);
        return {d, d.multiply(1.0 - s * 2.0)};
    }

    // 2. tanh t: 1 - t^2, then times -2 t
    const Tensor t = x.tanh(), d = 1.0 - t.square();
    return {d, d.multiply(t) * -2.0};
}

LineJacobian priv_slope_jacobian(bool tanh, const SigmoidSlope &s, const Tensor &l,
                                 const Tensor &u) {
    // 1. the sigmoid's, tanh's from them
    const LineJacobian J = aux_sigmoid_jacobian(s, l, u);
    return tanh ? aux_tanh_jacobian(J) : J;
}

PrivLine priv_attach_line(const PrivLine &line, const LineJacobian &J, const Tensor &l,
                          const Tensor &u) {
    // 1. zeros that carry the derivative in l and u
    const Tensor zl = l.once_differentiable() - l.detach();
    const Tensor zu = u.once_differentiable() - u.detach();

    // 2. a value with its derivatives
    const auto at = [&](const Tensor &value, const Tensor &in_l, const Tensor &in_u) {
        return value + (in_l.multiply(zl) + in_u.multiply(zu));
    };

    // 3. the slope, the offset and the radius
    return {at(line.slope, J.m_l, J.m_u), at(line.offset, J.o_l, J.o_u),
            at(line.radius, J.r_l, J.r_u)};
}

LineJacobian priv_bounds_jacobian(Activation activation, const Tensor &l, const Tensor &u) {
    // 1. the range of the sigmoid: doubled for tanh
    const bool tanh = activation == Activation::tanh;
    const Tensor a = tanh ? l + l : l, b = tanh ? u + u : u;

    // 2. the derivatives at its slope
    return priv_slope_jacobian(tanh, priv_sigmoid_slope(a, b), a, b);
}

LineJacobian priv_other_jacobian(Activation activation, const Tensor &l, const Tensor &u,
                                 const std::string &poly_method) {
    // 1. its derivatives in l and u
    return aux_other_jacobian(activation, l, u, poly_method);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
