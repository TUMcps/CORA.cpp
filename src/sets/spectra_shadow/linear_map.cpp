// linear_map - the image of a spectrahedral shadow under a matrix, and its projection
//
// The point z of the set becomes a variable, so that the image M z is made without a product of M
// and the generators, whose rounding a variable without bounds would enlarge.
//
// Syntax:
//           SpectraShadow R = S.linear_map(M);
//           Set R = S.project(dims);
//           Set R = S.minus(v);
//
// Inputs:
//           S - a spectrahedral shadow of dimension n
//           M - a matrix (k, n)
//           dims - the dimensions to keep, from 0
//           v - a vector (n), which is subtracted
//
// Outputs:
//           R - the image
//
// Guarantee: exact
//
// See also: plus

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/mtimes.m
// CORA: contSet/@spectraShadow/project.m
// CORALean: ContSet/SpectraShadow/Float/Operations/Mtimes.lean
// CORALean: ContSet/SpectraShadow/Float/Operations/Project.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of SpectraShadow::linear_map are wrong.
void aux_check_inputs(const Tensor &M, int64_t n) {
    if (!(M.ndim() == 2 && M.size(1) == n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the matrix must have " + std::to_string(n) + " columns");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

SpectraShadow SpectraShadow::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(M, dim());
    }

    // 1. the point z = c + G' beta as new variables, by two rows per dimension
    const int64_t n = dim(), m = num_generators();
    const Tensor R = Tensor::concat({G_.matrix_transpose(), c_.eye_like(n) * -1.0}, 1);
    const Tensor A =
        priv_blocks({priv_with_variables(A_, 0, n), priv_equalities(priv_negated(c_), R)});
    // 2. the image M z
    return SpectraShadow(A, c_.zeros_like({M.size(0)}),
                         Tensor::concat({c_.zeros_like({m, M.size(0)}), M.matrix_transpose()}, 0));
}

Set SpectraShadow::linear_map_impl(const Tensor &M) const {
    // 1. the image
    return linear_map(M);
}

Set SpectraShadow::project_impl(const std::vector<int64_t> &dims) const {
    // 1. the entries of the center and the generators
    return SpectraShadow(A_, c_.take(dims, 0), G_.take(dims, 1));
}

Set SpectraShadow::translate_impl(const Tensor &v) const {
    // 1. the center moved
    return plus(v);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
