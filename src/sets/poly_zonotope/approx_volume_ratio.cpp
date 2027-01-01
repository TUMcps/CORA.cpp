// approx_volume_ratio - how large the independent part of a polynomial zonotope is
//
// The ratio (V_ind / V_dep)^(1/n) of the volumes of the interval enclosures of the independent
// part (the zonotope of GI around the origin) and of the dependent part (the set without GI),
// both taken over the coordinates where neither enclosure is flat. Method "pca" first rotates the
// set into the principal axes of all its generators (the eigenvectors of [G; GI]' [G; GI]), which
// makes the enclosures tighter. Without independent generators the ratio is 0, without dependent
// ones infinity. A heuristic of reduction and splitting: no guarantee about the set.
//
// Syntax:
//           ratio = pZ.approx_volume_ratio();
//           ratio = pZ.approx_volume_ratio(method);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           method - the coordinates of the enclosures (optional):
//             "interval" (default)   the coordinates of the set
//             "pca"                  the principal axes of the generators
//
// Outputs:
//           ratio - the approximate ratio, nonnegative, infinity without dependent generators
//
// See also: reduce, restructure

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/approxVolumeRatio.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The set in the principal axes of its generators.
PolyZonotope aux_principal_axes(const PolyZonotope &S) {
    const Tensor B =
        priv_principal_axes(Tensor::concat({S.generators(), S.independent_generators()}, -2));
    return S.linear_map(B.matrix_transpose());
}

/// The ratio (prod rad_ind / prod rad_dep)^(1/n) over the coordinates where neither is 0.
double aux_ratio(const std::vector<double> &rad_ind, const std::vector<double> &rad_dep) {
    double log_ratio = 0.0;
    for (std::size_t i = 0; i < rad_ind.size(); ++i) {
        if (rad_ind[i] > 0.0 && rad_dep[i] > 0.0) {
            log_ratio += std::log(rad_ind[i]) - std::log(rad_dep[i]);
        }
    }
    return std::exp(log_ratio / double(rad_ind.size()));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the method of approx_volume_ratio is unknown.
void aux_check_inputs(const std::string &method) {
    if (!(method == "interval" || method == "pca")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'interval' or 'pca', got '" + method + "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

double PolyZonotope::approx_volume_ratio(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method);
    }

    // 1. no independent part: 0
    if (GI_.shape()[0] == 0) {
        return 0.0;
    }
    // 2. no dependent part: infinity
    if (num_dependent() == 0) {
        return std::numeric_limits<double>::infinity();
    }
    // 3. the set in the coordinates of the method
    const PolyZonotope S =
        method == "pca" ? aux_principal_axes(priv_vectors(*this)) : priv_vectors(*this);
    // 4. the half-widths of the independent part and of the dependent part
    const std::vector<double> rad_ind = S.independent_generators().abs().sum(0).data();
    const std::vector<double> rad_dep = S.no_indep().interval().half_width().data();
    // 5. the ratio of the volumes of the enclosures
    return aux_ratio(rad_ind, rad_dep);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
