// within_tol - whether the entries of two tensors agree up to a tolerance, absolutely or relatively
//
// An entry pair agrees if the two are equal (also the same infinity), or |a - b| <= tol, or
// |a - b| / min(|a|, |b|) <= tol. Opposite infinities and NaN never agree. The tolerance resolves
// for the dtype of a. Raises Error::wrong_value if tol is negative or NaN; the
// scalar form in within_tol.h is noexcept and checks nothing: there a negative tol makes only
// equal numbers agree.
//
// Syntax:
//           same = within_tol(a, b);
//           same = within_tol(a, b, tol);
//           same = within_tol(a_tensor, b, tol);
//
// Inputs:
//           a - first tensor (batch..., n)
//           b - second tensor (batch..., n), broadcast against a
//           tol - how far entries may differ, absolute or relative; optional, default: the
//             repository tolerance (docs/architecture.md)
//           a_tensor - first tensor (batch..., n) of the overload of tensors
//
// Outputs:
//           same - 1 where the entries agree, else 0 (batch..., n)
//
// See also: cora/global/within_tol.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   26-December-2026
// Reviewed:      ---

// CORA.cpp only: the tensor form of withinTol, which MATLAB gets by vectorization
// CORA.cpp: coracpp/global/within_tol

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/within_tol.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor within_tol(const Tensor &a, const Tensor &b, Tol tol) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        check_tol(tol, a.dtype());
    }

    // 1. the absolute difference
    const Tensor difference = (a - b).abs();
    // 2. the tolerance as a tensor
    const Tensor bound = difference.full_like(difference.shape(), resolve_tol(tol, a.dtype()));
    // 3. the difference relative to the smaller value
    const Tensor relative = difference.divide(a.abs().minimum(b.abs()));
    // 4. within the bound absolutely or relatively, or equal (also the equal infinities)
    return difference.less_equal(bound).maximum(relative.less_equal(bound)).maximum(a.equal(b));
}

Tensor within_distance(const Tensor &a, const Tensor &b, Tol tol) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        check_tol(tol, a.dtype());
    }

    // 1. the tolerance
    const double t = resolve_tol(tol, a.dtype());
    // 2. a tol of rounding size is the comparison of numbers
    if (distance_beyond_rounding(t) == 0) {
        return within_tol(a, b, t);
    }
    // 3. the absolute difference
    const Tensor difference = (a - b).abs();
    // 4. how far the smaller value allows them to lie apart
    const Tensor reach = outside_reach(t, a.abs().minimum(b.abs()));
    // 5. within that and finite, or equal (also the equal infinities)
    return difference.less_equal(reach).multiply(difference.isfinite()).maximum(a.equal(b));
}

bool all_within_tol(const Tensor &a, const Tensor &b, double tol) {
    // 1. the shapes, then every entry
    return std::vector<int64_t>(a.shape()) == std::vector<int64_t>(b.shape()) &&
           (a.numel() == 0 || within_tol(a, b, tol).min().item() != 0);
}

bool all_within_tol(const std::optional<Tensor> &a, const std::optional<Tensor> &b, double tol) {
    // 1. both absent, or both present and equal
    return a.has_value() == b.has_value() && (!a || all_within_tol(*a, *b, tol));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
