// priv_bounds_line - the line of the sigmoid and tanh by the secant and the extremum
//
// The poly_method "bounds" of the sigmoid s: the slope m is the secant's on [l, u], clamped into
// s(l) s(-u) <= s'(x) <= s(u) s(-l) (on a point the lower end); s(x) - m x is extreme at the ends
// or where s'(x) = m, offset and radius are the middle and half of its range, and the radius grows
// by (1 + |m| max(|l|, |u|)) 16 eps for the rounding. tanh x = 2 s(2 x) - 1 takes the sigmoid's
// line on [2 l, 2 u]. With the derivatives of the line in l and u for the reverse pass.
//
// Syntax:
//           PrivLine line = priv_bounds_line(activation, l, u);
//           LineJacobian jac = priv_bounds_jacobian(activation, l, u);
//
// Inputs:
//           activation - the sigmoid or tanh
//           l - the lower bounds of the inputs (B, n)
//           u - their upper bounds (B, n)
//
// Outputs:
//           line - the slope, the offset and the radius
//           jac - their derivatives in l and u
//
// See also: priv_zono_batch.h, priv_zono_lines.cpp

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA fits its polynomials by samples and bounds the error by extreme points
// CORA.cpp: coracpp/neuralNetwork/zono_bounds_line

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <utility>

namespace cora::nn {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// What the radius grows by, relative to the line's terms: 16 eps (2^-48 in float64).
double aux_rounding(const Tensor &x) { return 16.0 * machine_eps(x.dtype()); }


// The slope ---------------------------------------------------------------------------------------

/// The slope of the sigmoid's line, where it is the secant's or an end of the bracket, and the
/// sigmoid at the ends.
struct Slope {
    Tensor m;
    Tensor secant, upper;                  ///< masks: the secant's, the bracket's upper end
    Tensor width;                          ///< u - l, 1 on a point
    Tensor at_l, at_u, mirror_l, mirror_u; ///< s(l), s(u), s(-l), s(-u)
};

/// The secant of the sigmoid on [l, u] clamped into [s(l) s(-u), s(u) s(-l)], which holds the
/// derivative there; on a point the lower end.
Slope aux_slope(const Tensor &l, const Tensor &u) {
    // s(-x) from above is 1 / (1 + exp x), and s(x) from below 1 less that: two exps in all
    const Tensor mirror_l = priv_sigmoid_upper(l.negative()), at_u = priv_sigmoid_upper(u);
    const Tensor at_l = 1.0 - mirror_l, mirror_u = 1.0 - at_u;
    const Tensor low = at_l.maximum(0.0).multiply(mirror_u.maximum(0.0));
    const Tensor high = at_u.multiply(mirror_l);
    // max(low, min(high, secant)) where l < u
    const Tensor open = l.less(u), width = Tensor::where(open, u - l, l.ones_like());
    const Tensor secant = (at_u - at_l).divide(width);
    const Tensor above = open.multiply(secant.greater(high)).multiply(low.less(high));
    const Tensor inside = open.multiply(secant.greater_equal(low)).multiply(1.0 - above);
    const Tensor m = Tensor::where(open, low.maximum(high.minimum(secant)), low);
    return {m, inside, above, width, at_l, at_u, mirror_l, mirror_u};
}


// The line ----------------------------------------------------------------------------------------

/// The sigmoid's line at the slope: the extremum's offset and radius, the rounding's share.
PrivLine aux_sigmoid_line(const Slope &s, const Tensor &l, const Tensor &u) {
    const PrivLine line = priv_sigmoid_line(s.m, l, u);
    const Tensor share = (1.0 + s.m.abs().multiply(l.abs().maximum(u.abs()))) * aux_rounding(l);
    return {s.m, line.offset, line.radius + share};
}

/// tanh's line of the sigmoid's at the doubled range: the slope times 4, offset and radius times 2.
PrivLine aux_tanh_line(const PrivLine &s) {
    const Tensor two = s.slope + s.slope;
    return {two + two, (s.offset + s.offset) + (-1.0), s.radius + s.radius};
}


// Its derivatives ---------------------------------------------------------------------------------

/// The derivatives of the slope in l and u: the secant's, or those of the bracket's end; dl and du
/// the sigmoid's at the ends.
std::pair<Tensor, Tensor> aux_slope_jacobian(const Slope &s, const Tensor &dl, const Tensor &du) {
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
LineJacobian aux_sigmoid_jacobian(const Slope &s, const Tensor &l, const Tensor &u) {
    const Tensor &m = s.m, zero = l.zeros_like();
    const Tensor dl = s.at_l.multiply(1.0 - s.at_l), du = s.at_u.multiply(s.mirror_u);
    const auto [m_l, m_u] = aux_slope_jacobian(s, dl, du);
    // the stationary points +-2 atanh sqrt(1 - 4 m), clipped, and the values there and at the ends
    const Tensor xu = (1.0 - m.minimum(0.25) * 4.0).maximum(0.0).sqrt().atanh() * 2.0;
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
            (hi_l - lo_l) * 0.5 + share_l * aux_rounding(l),
            (hi_u - lo_u) * 0.5 + share_u * aux_rounding(l)};
}

/// tanh's derivatives by the chain through the doubled range.
LineJacobian aux_tanh_jacobian(const LineJacobian &s) {
    return {s.m_l * 8.0, s.m_u * 8.0, s.o_l * 4.0, s.o_u * 4.0, s.r_l * 4.0, s.r_u * 4.0};
}

/// The derivatives of the line at the slope of [l, u] (tanh: of the doubled range).
LineJacobian aux_jacobian(bool tanh, const Slope &s, const Tensor &l, const Tensor &u) {
    const LineJacobian J = aux_sigmoid_jacobian(s, l, u);
    return tanh ? aux_tanh_jacobian(J) : J;
}

/// The line with its derivatives in l and u for autograd; a second derivative is refused
/// (Error::not_supported), as the derivatives by hand carry no graph.
PrivLine aux_attach(const PrivLine &line, const LineJacobian &J, const Tensor &l, const Tensor &u) {
    // zeros that carry the derivative in l and u
    const Tensor zl = l.once_differentiable() - l.detach();
    const Tensor zu = u.once_differentiable() - u.detach();
    const auto at = [&](const Tensor &value, const Tensor &in_l, const Tensor &in_u) {
        return value + (in_l.multiply(zl) + in_u.multiply(zu));
    };
    return {at(line.slope, J.m_l, J.m_u), at(line.offset, J.o_l, J.o_u),
            at(line.radius, J.r_l, J.r_u)};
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

PrivLine priv_bounds_line(Activation activation, const Tensor &l, const Tensor &u) {
    // 1. the range of the sigmoid: doubled for tanh; outside autograd's graph
    const bool tanh = activation == Activation::tanh;
    const Tensor l0 = l.detach(), u0 = u.detach();
    const Tensor a = tanh ? l0 + l0 : l0, b = tanh ? u0 + u0 : u0;

    // 2. the sigmoid's line at the clamped secant
    const Slope s = aux_slope(a, b);
    const PrivLine sigmoid = aux_sigmoid_line(s, a, b);

    // 3. tanh's from it
    const PrivLine line = tanh ? aux_tanh_line(sigmoid) : sigmoid;

    // 4. for autograd the derivatives by hand: finite, and a graph of few nodes
    return l.requires_grad() || u.requires_grad()
               ? aux_attach(line, aux_jacobian(tanh, s, a, b), l, u)
               : line;
}

LineJacobian priv_bounds_jacobian(Activation activation, const Tensor &l, const Tensor &u) {
    // 1. the range of the sigmoid: doubled for tanh
    const bool tanh = activation == Activation::tanh;
    const Tensor a = tanh ? l + l : l, b = tanh ? u + u : u;

    // 2. the derivatives at its slope
    return aux_jacobian(tanh, aux_slope(a, b), a, b);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
