// priv_zono_line_jacobians - the derivatives of the activations' lines in their bounds
//
// The partial derivatives of a line's slope, offset and radius in l and u for the reverse pass: the
// square's and Singh's sigmoid and tanh; the other lines are held (derivative 0). Those of the line
// by the extreme points are in priv_bounds_line.cpp.
//
// See also: priv_zono_batch.h, priv_zono_lines.cpp, priv_bounds_line.cpp

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA differentiates its own lines
// CORA.cpp: coracpp/neuralNetwork/zono_line_jacobians

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <string>
#include <utility>

namespace cora::nn {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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

/// The line of x^2 (priv_square_line): m = l + u, o = -(l u + m^2 / 4) / 2, r = (u - l)^2 / 8.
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

LineJacobian priv_other_jacobian(Activation activation, const Tensor &l, const Tensor &u,
                                 const std::string &poly_method) {
    // 1. its derivatives in l and u
    return aux_other_jacobian(activation, l, u, poly_method);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
