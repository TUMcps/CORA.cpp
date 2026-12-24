// priv_bounds_line.h - the slope that the sigmoid's line and its derivatives share
//
// Syntax:
//           SigmoidSlope s = priv_sigmoid_slope(l, u);
//           LineJacobian jac = priv_slope_jacobian(tanh, s, l, u);
//
// See also: priv_bounds_line.cpp, priv_zono_line_jacobians.cpp

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA fits its polynomials by samples and bounds the error by extreme points
// CORA.cpp: coracpp/neuralNetwork/zono_bounds_line

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "nn/neural_network/private/priv_zono_batch.h"

namespace cora::nn {

/// The slope of the sigmoid's line, where it is the secant's or an end of the bracket, and the
/// sigmoid at the ends.
struct SigmoidSlope {
    Tensor m;
    Tensor secant, upper;                  ///< masks: the secant's, the bracket's upper end
    Tensor width;                          ///< u - l, 1 on a point
    Tensor at_l, at_u, mirror_l, mirror_u; ///< s(l), s(u), s(-l), s(-u)
};

/// The secant of the sigmoid on [l, u] clamped into [s(l) s(-u), s(u) s(-l)], which holds the
/// derivative there; on a point the lower end.
SigmoidSlope priv_sigmoid_slope(const Tensor &l, const Tensor &u);

/// What the radius grows by, relative to the line's terms: 16 eps (2^-48 in float64).
double priv_sigmoid_rounding(const Tensor &x);

/// The derivatives of the line at the slope of [l, u] (tanh: of the doubled range).
LineJacobian priv_slope_jacobian(bool tanh, const SigmoidSlope &s, const Tensor &l,
                                 const Tensor &u);

/// The line with its derivatives in l and u for autograd; a second derivative is refused
/// (Error::not_supported), as the derivatives by hand carry no graph.
PrivLine priv_attach_line(const PrivLine &line, const LineJacobian &J, const Tensor &l,
                          const Tensor &u);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
