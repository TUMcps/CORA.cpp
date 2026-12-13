// region_polys - the merge buckets of an activation and its polynomials region by region
//
// getMergeBuckets: the finite values of the activation at -inf and inf, where its output settles
// (a ReLU's 0; a sigmoid's 0 and 1); computeReducedNetwork merges the neurons whose output range
// lies near one. findRegionPolys divides [-inf, inf] into regions, each with a polynomial of the
// regression fit whose error radius is below a tolerance: it walks from l_max up to u_max by
// halving the region's upper end until the order-k fit is accurate enough (trying lower orders on
// the region found, down to a constant), then from u_max down by halving the lower end, and
// closes the two outer regions with the given polynomials. No progress is printed. Raises
// Error::wrong_value unless tol > 0, order >= 1, l_max < u_max, the radii are not negative and the
// outer polynomials are given, and Error::not_converged if no region reaches the tolerance.
//
// Syntax:
//           region_polys() - the buckets and regions, e.g.
//           buckets = NeuralNetwork::merge_buckets(activation);
//           regions = NeuralNetwork::find_region_polys(activation, tol, order, l_max, u_max,
//             p_start, d_start, p_end, d_end);
//
// Inputs:
//           activation - the layer's function
//           tol - the error below which a region's polynomial is taken
//           order - the order of the polynomials, at least 1
//           l_max - the lower end of the domain between the outer regions
//           u_max - the upper end of the domain between the outer regions
//           p_start - the polynomial of the outer region below l_max (highest power first)
//           d_start - the error radius of that region
//           p_end - the polynomial of the outer region above u_max (highest power first)
//           d_end - the error radius of that region
//
// Outputs:
//           buckets - the finite values of the activation at -inf and inf
//           regions - the regions sorted by their lower end, each with the polynomial p and the
//             error radius d
//
// See also: cora/nn/neural_network/neural_network.h, priv_activation_poly.h
//
// References: none (methods of the toolbox, no paper's algorithm)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       23-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/@nnActivationLayer/getMergeBuckets.m
// CORA: nn/layers/nonlinear/nnReLULayer.m
// CORA: nn/layers/nonlinear/@nnActivationLayer/findRegionPolys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "global/format.h"
#include "nn/neural_network/private/priv_activation_poly.h"
#include "nn/neural_network/private/priv_layers.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

/// The polynomial of the regression fit of the order over [l, u], with its error.
PrivApprox aux_fit(Activation a, double l, double u, int order) {
    return priv_approx_poly(a, l, u, order, PolyMethod::regression);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeuralNetwork::find_region_polys are wrong.
void aux_check_inputs(double tol, int order, double l_max, double u_max, double d_start,
                      double d_end, const std::vector<double> &p_start,
                      const std::vector<double> &p_end) {
    if (!(tol > 0 && order >= 1 && l_max < u_max && d_start >= 0 && d_end >= 0 &&
          !p_start.empty() && !p_end.empty())) {
        CORA_FAIL(Error::wrong_value, "tol > 0, order >= 1, l_max < u_max, radii >= 0 and "
                                      "outer polynomials, got tol = " +
                                          std::to_string(tol) +
                                          ", order = " + std::to_string(order));
    }
}


// The regions -------------------------------------------------------------------------------------

/// The region from l upward: the upper end is halved until the fit of the order is within tol, then
/// a lower order on the region, down to a constant, while it stays within tol.
RegionPoly aux_region_from_below(Activation activation, double tol, int order, double l, double u) {
    double u_i = u, d = kInfinity;
    std::vector<double> p{0.0, 0.0};
    while (d > tol) {
        if (std::isfinite(d)) {
            u_i = l + (u_i - l) * 0.5;
            if (u_i - l < tol) {
                CORA_FAIL(Error::not_converged, "no polynomial at [" + std::to_string(l) + ", " +
                                                    std::to_string(u) + "], reached " +
                                                    std::to_string(u_i));
            }
        }
        const PrivApprox fit = aux_fit(activation, l, u_i, order);
        p = fit.coeffs;
        d = fit.d;
    }
    // a lower order while it stays within tol
    for (int o = order - 1; o >= 0; --o) {
        const PrivApprox lower = aux_fit(activation, l, u_i, o);
        if (lower.d >= tol) {
            break;
        }
        p = lower.coeffs;
        d = lower.d;
    }
    return {l, u_i, p, d};
}

/// The region up to u: the lower end is halved the same way.
RegionPoly aux_region_from_above(Activation activation, double tol, int order, double l, double u) {
    double l_i = l, d = kInfinity;
    std::vector<double> p{0.0, 0.0};
    while (d > tol) {
        if (std::isfinite(d)) {
            l_i = u - (u - l_i) / 2;
            if (u - l_i < tol) {
                CORA_FAIL(Error::not_converged, "no polynomial at [" + std::to_string(l) + ", " +
                                                    std::to_string(u) + "], reached " +
                                                    std::to_string(l_i));
            }
        }
        // the polynomial, then its error again (CORA calls computeApproxError on it)
        const PrivApprox fit =
            priv_approx_error(activation, aux_fit(activation, l_i, u, order).coeffs, l_i, u);
        p = fit.coeffs;
        d = fit.d;
    }
    return {l_i, u, p, d};
}

/// The regions between l_max and u_max, alternately from below and from above.
void aux_fill_regions(std::vector<RegionPoly> &regions, Activation activation, double tol,
                      int order, double l_max, double u_max) {
    double l = l_max, u = u_max;
    while (l < u) {
        regions.push_back(aux_region_from_below(activation, tol, order, l, u));
        l = regions.back().u;
        if (l == u) {
            break;
        }
        regions.push_back(aux_region_from_above(activation, tol, order, l, u));
        u = regions.back().l;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The merge buckets -------------------------------------------------------------------------------

CORA_FROM_NUMBERS std::vector<double> NeuralNetwork::merge_buckets(Activation activation) {
    // check inputs
    InputChecks checks;

    // 1. the activation at the two infinities (NaN, as sqrt(-inf) is for MATLAB's complex inf, too)
    const Tensor limits = Tensor::from_data({-kInfinity, kInfinity}, {2});
    // 2. the buckets found
    std::vector<double> buckets;
    // 3. the finite values of the activation at the infinities
    for (const double v : priv_apply(activation, limits).data()) {
        if (std::isfinite(v)) {
            buckets.push_back(v);
        }
    }
    // 4. the buckets
    return buckets;
}


// The polynomials of the regions ------------------------------------------------------------------

std::vector<RegionPoly>
NeuralNetwork::find_region_polys(Activation activation, double tol, int order, double l_max,
                                 double u_max, const std::vector<double> &p_start, double d_start,
                                 const std::vector<double> &p_end, double d_end) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol, order, l_max, u_max, d_start, d_end, p_start, p_end);
    }

    // 1. warned if the polynomial of the outer region below l_max is off by more than tol
    if (d_start > tol) {
        warn(Warning::tolerance, "the error radius of the region below l_max, " +
                                     format_number(d_start) + ", exceeds the tolerance " +
                                     format_number(tol));
    }
    // 2. warned if the polynomial of the outer region above u_max is off by more than tol
    if (d_end > tol) {
        warn(Warning::tolerance, "the error radius of the region above u_max, " +
                                     format_number(d_end) + ", exceeds the tolerance " +
                                     format_number(tol));
    }

    // 3. the outer regions, and those between them from both sides
    std::vector<RegionPoly> regions{{-kInfinity, l_max, p_start, d_start}};
    // 4. the regions between the outer ones
    aux_fill_regions(regions, activation, tol, order, l_max, u_max);
    // 5. the outer region at the end
    regions.push_back({u_max, kInfinity, p_end, d_end});

    // 6. the regions in order
    std::sort(regions.begin(), regions.end(),
              [](const RegionPoly &a, const RegionPoly &b) { return a.l < b.l; });
    // 7. the regions sorted
    return regions;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
