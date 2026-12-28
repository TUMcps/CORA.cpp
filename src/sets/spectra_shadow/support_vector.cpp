// support_vector - the point of a spectrahedral shadow with the largest d'x
//
// The point of the program of the support function: it solves the matrix inequality up to the
// accuracy of the solver. Infinite where d'x has no largest value; the value is the outer bound.
//
// Syntax:
//           SupportVector sv = S.support_vector(d);
//           SupportVector sv = S.support_vector(d, "lower");
//
// Inputs:
//           S - a spectrahedral shadow of dimension n
//           d - directions (..., n)
//
// Outputs:
//           sv - the values (...) and the points (..., n), NaN for the empty set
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
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The values and the points of the directions, the rows of `rows`; infinite points where there
/// is none.
std::pair<std::vector<double>, std::vector<double>> aux_vectors(const SpectraShadow &S,
                                                                const std::vector<double> &rows) {
    const std::size_t n = std::size_t(S.dim());
    std::vector<double> values, points;
    for (std::size_t k = 0; n > 0 && k < rows.size() / n; ++k) {
        const auto first = rows.begin() + std::ptrdiff_t(k * n);
        const ShadowSupport s = priv_support(S, {first, first + std::ptrdiff_t(n)});
        values.push_back(s.value);
        const std::vector<double> none(n, std::numeric_limits<double>::infinity());
        const std::vector<double> &x = s.x.empty() ? none : s.x;
        points.insert(points.end(), x.begin(), x.end());
    }
    return {values, points};
}

} // namespace


// ===========================================  MAIN  =========================================== //

SupportVector SpectraShadow::support_vector_impl(const Tensor &d) const {
    // 1. one program per direction
    const auto [values, points] = aux_vectors(*this, priv_host(d));
    // 2. in the shape of the directions
    Shape shape = d.shape();
    shape.pop_back();
    return {Tensor::like(d, values, shape), Tensor::like(d, points, d.shape()), std::nullopt};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
