// region_polys - the polynomials of an activation region by region
//
// find_region_polys divides [-inf, inf] into regions, each with a polynomial of the regression fit
// of the activation whose error radius is below a tolerance: it walks from l_max up to u_max by
// halving the region's upper end until the order-k fit is accurate enough (trying lower orders on
// the region found, down to a constant), then from u_max down by halving the lower end, and
// closes the two outer regions with the given polynomials. No progress is printed. It stays public
// for users of the regression fit; no algorithm of this port calls it. Raises
// Error::wrong_value unless the layer is one activation, tol > 0, order >= 1, l_max < u_max, the
// radii are not negative and the outer polynomials are given, and Error::not_converged if no
// region reaches the tolerance.
//
// Syntax:
//           region_polys() - the regions of an activation, e.g.
//           regions = NeuralNetwork::find_region_polys(layer, tol, order, l_max, u_max, p_start,
//             d_start, p_end, d_end);
//
// Inputs:
//           layer - the activation: ReLU(), Sigmoid(), Tanh(), ...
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
//           regions - the regions sorted by their lower end, each with the polynomial p and the
//             error radius d
//
// See also: cora/nn/neural_network/neural_network.h, priv_activation_poly.h, priv_merge_buckets.cpp
//
// References: none (methods of the toolbox, no paper's algorithm)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       23-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/@nnActivationLayer/findRegionPolys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "global/format.h"
#include "nn/neural_network/private/priv_activation_poly.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

/// The polynomial of the regression fit of the order over [l, u], with its error over `cells`.
PrivApprox aux_fit(Activation a, double l, double u, int order, int cells) {
    return priv_approx_poly(a, l, u, order, PolyMethod::regression, cells);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeuralNetwork::find_region_polys are wrong.
void aux_check_inputs(const AnyLayer &layer, double tol, int order, double l_max, double u_max,
                      double d_start, double d_end, const std::vector<double> &p_start,
                      const std::vector<double> &p_end) {
    // one activation neuron by neuron: a single pair of the identity map, not the identity
    const Block pairs = AnyLayer::pairs({layer}, layer.size() > 0 ? -1 : 1);
    if (!(!layer.is_linear() && pairs.layers.size() == 1 &&
          layer.activation() != Activation::identity)) {
        CORA_FAIL(Error::wrong_value,
                  "the layer must be an activation (ReLU(), Sigmoid(), ...), got " + layer.name());
    }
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
RegionPoly aux_region_from_below(Activation activation, double tol, int order, double l, double u,
                                 int cells) {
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
        const PrivApprox fit = aux_fit(activation, l, u_i, order, cells);
        p = fit.coeffs;
        d = fit.d;
    }
    // a lower order while it stays within tol
    for (int o = order - 1; o >= 0; --o) {
        const PrivApprox lower = aux_fit(activation, l, u_i, o, cells);
        if (lower.d >= tol) {
            break;
        }
        p = lower.coeffs;
        d = lower.d;
    }
    return {l, u_i, p, d};
}

/// The region up to u: the lower end is halved the same way.
RegionPoly aux_region_from_above(Activation activation, double tol, int order, double l, double u,
                                 int cells) {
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
            priv_approx_error(activation, aux_fit(activation, l_i, u, order, cells).coeffs, l_i, u,
                              cells);
        p = fit.coeffs;
        d = fit.d;
    }
    return {l_i, u, p, d};
}

/// The regions between l_max and u_max, alternately from below and from above.
void aux_fill_regions(std::vector<RegionPoly> &regions, Activation activation, double tol,
                      int order, double l_max, double u_max) {
    double l = l_max, u = u_max;
    // one count of cells for every fit of the call, as CORALean's findRegionPolys takes it
    const int cells = priv_poly_cells(activation, order);
    while (l < u) {
        regions.push_back(aux_region_from_below(activation, tol, order, l, u, cells));
        l = regions.back().u;
        if (l == u) {
            break;
        }
        regions.push_back(aux_region_from_above(activation, tol, order, l, u, cells));
        u = regions.back().l;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<RegionPoly>
NeuralNetwork::find_region_polys(const AnyLayer &layer, double tol, int order, double l_max,
                                 double u_max, const std::vector<double> &p_start, double d_start,
                                 const std::vector<double> &p_end, double d_end) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(layer, tol, order, l_max, u_max, d_start, d_end, p_start, p_end);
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
    // 4. the regions between the outer ones, by the function of the layer's pairs
    aux_fill_regions(regions, layer.activation(), tol, order, l_max, u_max);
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
