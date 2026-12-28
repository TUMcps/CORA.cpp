// support_function - the largest value of d'x over a spectrahedral shadow
//
// One program per direction over the variables of the matrix inequality: linear for a polytopic
// shadow, else semidefinite. The value is the dual value of the program, enlarged by the error of
// the multipliers, so that it bounds d'x (up to the accuracy of the solver; a polytopic shadow as
// linprog). -inf for the empty set, +inf where d'x grows without end.
//
// Syntax:
//           Tensor rho = S.support_function(d);
//           Tensor rho = S.support_function(d, "lower");
//           Interval I = S.support_function_range(d);
//
// Inputs:
//           S - a spectrahedral shadow of dimension n
//           d - directions (..., n)
//
// Outputs:
//           rho - the bounds (...)
//
// Guarantee: outer
//
// See also: spectra_shadow

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"

#include <cstddef>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor SpectraShadow::support_function_impl(const Tensor &d) const {
    // 1. the directions one after the other
    const std::vector<double> rows = priv_host(d);
    const std::size_t n = std::size_t(dim());
    // 2. their results have the shape without the last dimension
    Shape shape = d.shape();
    shape.pop_back();
    std::vector<double> values;
    // 3. one program each
    for (std::size_t k = 0; n > 0 && k < rows.size() / n; ++k) {
        const auto first = rows.begin() + std::ptrdiff_t(k * n);
        values.push_back(priv_support(*this, {first, first + std::ptrdiff_t(n)}).value);
    }
    // 4. in the shape of the directions
    return Tensor::like(d, values, shape);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
