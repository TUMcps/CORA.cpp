// center - a point of a spectrahedral shadow
//
// The point of a feasibility program over the variables: a point of the set, not a center of
// symmetry. NaN for the empty set.
//
// Syntax:
//           Tensor x = S.center();
//
// Inputs:
//           S - a spectrahedral shadow of dimension n
//
// Outputs:
//           x - a point of S (n)
//
// See also: spectra_shadow

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"

#include <limits>
#include <optional>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor SpectraShadow::center_impl() const {
    // 1. variables that solve the inequality
    const std::optional<std::vector<double>> beta = priv_feasible(*this);
    // 2. none: the set is empty
    if (!beta) {
        return c_.full_like({dim()}, std::numeric_limits<double>::quiet_NaN());
    }
    // 3. the point of the variables
    return Tensor::like(c_, priv_point(*this, *beta), {dim()});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
