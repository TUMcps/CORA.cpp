// linear_map - the image of the whole space under a matrix, as CORA's fullspace.mtimes
//
// A matrix with a zero row gives the box with the zero rows of M at 0 and the other coordinates
// unbounded, else the whole space of dimension m. This is an enclosure, and exact only for M of
// full row rank, as CORA. Error::not_supported in R^0; an Interval factor (CORA: an
// intervalMatrix) is Error::noops.
//
// Syntax:
//           Set R = F.linear_map(M);
//           Set R = F.linear_map(arg);
//
// Inputs:
//           M - a matrix (m, n), or a 1 x 1 matrix (a scalar, whatever n)
//           arg - a box (an interval)
//
// Outputs:
//           R - for a scalar the origin {0} (an Interval) if 0, else F; for a matrix a box or F
//
// See also: Interval::linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "global/format.h"

#include <cstdint>
#include <limits>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The image by a number: the whole space, or the origin for 0.
Set aux_scalar_image(const Fullspace &S, const Tensor &M) {
    if (!within_tol(M.item(), 0.0, machine_eps(M.dtype()))) {
        return S;
    }
    const Tensor origin = M.zeros_like({S.dim()});
    return Interval(origin, origin);
}

/// The image by a matrix: rows that are entirely zero stay at 0, all others are unbounded.
Set aux_matrix_image(const Fullspace &S, const Tensor &M) {
    const int64_t m = M.size(-2);
    const Tensor zero_row = M.abs().max(-1, true).equal(M.zeros_like({m, 1}));
    if (zero_row.max().item() == 0) {
        return m == S.dim() ? Set(S) : Set(Fullspace(m));
    }
    const double kInf = std::numeric_limits<double>::infinity();
    const Tensor zero = M.zeros_like({m}), zero_rows = zero_row.squeeze(-1);
    return Interval(Tensor::where(zero_rows, zero, zero.full_like({m}, -kInf)),
                    Tensor::where(zero_rows, zero, zero.full_like({m}, kInf)));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Fullspace::linear_map are wrong.
void aux_check_inputs(const Tensor &M, bool scalar, int64_t n) {
    if (!(M.ndim() == 2 && (scalar || M.size(-1) == n))) {
        CORA_FAIL(Error::dimension_mismatch, "linear_map: the matrix must have " +
                                                 std::to_string(n) + " columns, got the shape " +
                                                 shape_text(M.shape()));
    }
    if (!(n > 0)) {
        CORA_FAIL(Error::not_supported,
                  std::string("linear_map: the linear map of R^0 is not supported"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set Fullspace::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(M, M.numel() == 1, n_);
    }

    // 1. a number or a matrix
    const bool scalar = M.numel() == 1;
    // 2. a number keeps the space or maps it to 0
    if (scalar) {
        return aux_scalar_image(*this, M);
    }
    // 3. a matrix
    return aux_matrix_image(*this, M);
}

Set Fullspace::linear_map(const Interval &) const {
    // check inputs
    InputChecks checks;

    // 1. not supported
    CORA_FAIL(Error::noops, "linear_map: the product of an interval matrix and the whole space "
                            "is not implemented (CORA: CORA:noops)");
}

Set Fullspace::linear_map_impl(const Tensor &M) const { return linear_map(M); }

/// A translation leaves the whole space as it is.
Set Fullspace::translate_impl(const Tensor &) const { return *this; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
