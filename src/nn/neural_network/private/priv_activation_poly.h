// priv_activation_poly - the polynomial that encloses an activation over a range, and its error
//
// CORA's computeApproxPoly of an activation layer for the order k of a neuron: the polynomial p of
// the poly_method over [l, u] (coefficients from the highest power down) and the radius d with
// |a(x) - p(x)| <= d on the range. The error is CORA's computeApproxError: of the ReLU, the sigmoid
// and tanh by priv_poly_error (there the bound holds up to the rounding of the operations), of the
// others the maximum over a grid widened by a Lipschitz bound (minMaxDiffOrder), in place of CORA's
// tables of region polynomials.
//
// Syntax:
//           PrivApprox a = priv_approx_poly(Activation::sigmoid, l, u, 3, PolyMethod::regression);
//
// Inputs:
//           activation, l <= u, order >= 1, method
//
// Outputs:
//           coeffs (highest power first, order + 1 entries; fewer where the range is linear), d
//
// See also: evaluate.cpp, neural_network.h
//
// References:
//    [1] N. Kochdumper, C. Schilling, M. Althoff, S. Bak. "Open- and closed-loop neural network
//        verification using polynomial zonotopes", NFM 2023 (arXiv:2207.02715).

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       13-November-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Niklas Kochdumper, Sebastian Sigl
// CORA: nn/layers/nonlinear/@nnActivationLayer/computeApproxPoly.m
// CORA: nn/layers/nonlinear/@nnActivationLayer/nnActivationLayer.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"

#include <vector>

namespace cora::nn {

/// A polynomial (highest power first) and the radius of its error over a range.
struct PrivApprox {
    std::vector<double> coeffs;
    double d = 0.0;
};

/// The polynomial of the method and order over [l, u] for the activation, and its error radius.
PrivApprox priv_approx_poly(Activation activation, double l, double u, int order,
                            PolyMethod method);

/// The line of evaluate (priv_line at the options' method) over [l, u] as a fit of order 1: the
/// coefficients {slope, offset} and the radius, as they are.
PrivApprox priv_line_fit(Activation activation, double l, double u, const NnOptions &options);

/// CORA's computeApproxError of a given polynomial as find_region_polys takes it: p moved by the
/// middle of its difference to the activation over [l, u], and the radius of what is left. Of the
/// ReLU the extrema on its two pieces (CORALean's findRegionPolys), not priv_poly_error's cells.
PrivApprox priv_region_error(Activation activation, std::vector<double> coeffs, double l, double u);

/// The regression fit of a region of find_region_polys over [l, u], with priv_region_error's error.
PrivApprox priv_region_fit(Activation activation, double l, double u, int order);

/// CORALean's polyErrorFit for relu, sigmoid and tanh (priv_poly_error.cpp): the constant of the
/// fit moved, and d with |f - p| <= d on [l, u] up to rounding, over `cells` cells (0: default).
PrivApprox priv_poly_error(Activation activation, std::vector<double> coeffs, double l, double u,
                           int cells = 0);

/// The values of p (highest power first) at x.
double priv_polyval(const std::vector<double> &p, double x);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
