// pyramid - the pyramid value of a probabilistic zonotope and a polytope
//
//           pyramid = sum_i (f_{i+1} - f_i) vol(zonotope(m_i) & Q),  f_i = max_density(m_i)
//
// The confidence sets zonotope(m_i) of the levels m_1 > m_2 > ... stack like the layers of a
// pyramid whose heights are the densities f_i on the m_i-sigma bounds, the last step up to the
// peak f_{k+1} of the density. The value is the sum of each density step times the volume of its
// layer in Q. It bounds the probability of Q only together with the floor
// f_1 vol(Q): P[X in Q] <= f_1 vol(Q) + pyramid for every law of P with an invertible covariance
// and descending, nonnegative levels; alone it can lie below the probability. A singular
// covariance has no density: the value is inf or NaN.
//
// Syntax:
//           p = P.pyramid(m_array, Q);
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//           m_array - the levels m_1, ..., m_k of the m-sigma bounds, finite and nonnegative, at
//             least one; descending for the bound above
//           Q - a polytope of dimension n
//
// Outputs:
//           p - the sum of the density steps times the volumes of the layers in Q
//
// See also: max_density, zonotope, Polytope::volume

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/pyramid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/prob_zonotope/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The densities f_i = peak exp(-m_i^2 / 2) on the bounds of the levels, then the peak itself.
std::vector<double> aux_heights(double peak, const std::vector<double> &m_array) {
    std::vector<double> f;
    f.reserve(m_array.size() + 1);
    for (const double m : m_array) {
        f.push_back(peak * std::exp(-0.5 * m * m));
    }
    f.push_back(peak);
    return f;
}

/// The volume of the layer: the confidence set at m intersected with Q.
double aux_layer_volume(const ProbZonotope &P, double m, const Polytope &Q) {
    return Polytope(P.zonotope(m)).intersect(Q).volume();
}

/// The sum over the layers of the density step f_{i+1} - f_i times the volume of the layer in Q.
double aux_sum_layers(const ProbZonotope &P, const std::vector<double> &f,
                      const std::vector<double> &m_array, const Polytope &Q) {
    double total = 0.0;
    for (std::size_t i = 0; i < m_array.size(); ++i) {
        total += (f[i + 1] - f[i]) * aux_layer_volume(P, m_array[i], Q);
    }
    return total;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless the levels are finite, nonnegative and at least one, and Q has the dimension n.
void aux_check_inputs(const std::vector<double> &m_array, const Polytope &Q, int64_t n) {
    if (!(!m_array.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("m_array must hold at least one level"));
    }
    for (const double m : m_array) {
        priv_check_m(m);
    }
    if (!(Q.dim() == n)) {
        CORA_FAIL(Error::dimension_mismatch, "the polytope must have the dimension " +
                                                 std::to_string(n) + ", got " +
                                                 std::to_string(Q.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

double ProbZonotope::pyramid(const std::vector<double> &m_array, const Polytope &Q) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(m_array, Q, dim());
    }

    // 1. the heights of the layers: the densities on the bounds, then the peak
    const std::vector<double> f = aux_heights(priv_density_peak(Sigma_), m_array);
    // 2. result: the sum over the layers of the density step times the volume in Q
    return aux_sum_layers(*this, f, m_array, Q);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
