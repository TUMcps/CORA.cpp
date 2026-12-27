// within_tol - whether numbers agree up to a tolerance, absolutely or relatively
//
// The one comparison behind every `tol` argument: a and b agree if
// |a - b| <= tol, or |a - b| <= tol * min(|a|, |b|), or both are the same infinity. Opposite
// infinities and NaN never agree. The number form is noexcept and checks nothing: a negative tol
// lets only equal numbers agree; the operations check their tol (check_tol), and the tensor form
// raises Error::wrong_value for a negative or NaN tol.
//
// within_tol compares numbers: entries, offsets, times. How far a point or a set may lie outside a
// set is a distance: contains and is_intersecting compare by within_distance, |a - b| <= tol, which
// forgives besides it only rounding (rounding_share: with nothing set 100 machine epsilons of the
// size of the numbers, at tol = 0 nothing).
//
// Syntax:
//           same = within_tol(a, b);
//           same = within_tol(a, b, tol);
//           same = within_distance(a, b, tol);
//
// Inputs:
//           a - a number, or a tensor (batch..., n)
//           b - a number, or a tensor (batch..., n) that broadcasts with a, of the kind of a
//           tol - how far a and b may differ, absolute or relative to the smaller magnitude;
//             default: the repository tolerance (docs/architecture.md)
//
// Outputs:
//           same - whether a and b agree for numbers, else 1 where the entries agree and 0 where
//             not (batch..., n)
//
// See also: global/tolerance.h, sets/interval/interval.h (contains)

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   26-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: global/functions/matlab/validate/check/withinTol.m
// CORA.cpp: coracpp/global/within_tol

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include <cmath>
#include <optional>

namespace cora {

/// |a - b| <= tol, absolutely or relative to the smaller magnitude; equal infinities agree.
inline bool within_tol(double a, double b, Tol tol = std::nullopt) noexcept {
    if (a == b) {
        return true; // includes the equal infinities
    }
    if (std::isinf(a) || std::isinf(b)) {
        return false;
    }
    const double t = resolve_tol(tol);
    const double difference = std::abs(a - b);
    return difference <= t || difference <= t * std::fmin(std::abs(a), std::abs(b));
}

/// Whether two coordinates of a set lie at most tol apart (outside_reach); a tol of rounding size,
/// the default and 0, is within_tol. Equal infinities agree.
inline bool within_distance(double a, double b, Tol tol = std::nullopt) noexcept {
    if (a == b) {
        return true; // includes the equal infinities
    }
    if (std::isinf(a) || std::isinf(b)) {
        return false;
    }
    const double t = resolve_tol(tol);
    if (distance_beyond_rounding(t) == 0) {
        return within_tol(a, b, t);
    }
    return std::abs(a - b) <= outside_reach(t, std::fmin(std::abs(a), std::abs(b)));
}

/// within_distance of every entry, as a 0/1 mask; tol resolves for the dtype of a.
Tensor within_distance(const Tensor &a, const Tensor &b, Tol tol = std::nullopt);

/// within_tol of every entry, as a 0/1 mask; tol resolves for the dtype of a.
Tensor within_tol(const Tensor &a, const Tensor &b, Tol tol = std::nullopt);

/// Whether a and b have one shape and every entry is within_tol: how isequal compares matrices.
bool all_within_tol(const Tensor &a, const Tensor &b, double tol);

/// The same for optional tensors: both absent, or both present and all_within_tol.
bool all_within_tol(const std::optional<Tensor> &a, const std::optional<Tensor> &b, double tol);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
