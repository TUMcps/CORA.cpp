// mink_diff - the Minkowski difference of an interval and a set
//
// The set {x | x + S in I}. For an interval S it is [inf - inf_S, sup - sup_S], for a point p it is
// [inf
// - p, sup - p], and for any other set S it is [inf + h_S(-e_i), sup - h_S(e_i)] per coordinate i,
// where h_S is the support function of S and e_i the i-th unit vector. If a lower bound then
// exceeds the upper one the difference is empty and the result is the empty interval; in a batch
// all members must agree on that (Error::not_supported).
//
// Syntax:
//           R = I.mink_diff(I2);
//           R = I.mink_diff(p);
//           R = I.mink_diff(S);
//           R = I.mink_diff(S, method);
//
// Inputs:
//           I - an interval of dimension n with bounds (batch..., n)
//           I2 - an interval of dimension n (Error::dimension_mismatch otherwise)
//           p - a point (n), of the dimension of I (Error::dimension_mismatch otherwise)
//           S - a set of dimension n, not an interval
//           method - how the difference is found, for a set S other than an interval (optional):
//             "inner" (default)   from the support function of S
//             "exact"             Error::no_exact_alg: there is no exact algorithm for a set
//
// Outputs:
//           R - the interval {x | x + S in I}, or the empty interval
//
// See also: minus, plus

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_empty.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The interval [lower, upper] of the shape of I, or the empty one if a bound crosses (all
/// members alike).
Interval aux_box_or_empty(const Interval &I, const Tensor &lower, const Tensor &upper) {
    const Tensor crossed = lower.greater(upper);
    if (crossed.max().item() == 0) {
        return I.elem_rank() == 1 ? Interval(lower, upper) : Interval::matrix(lower, upper);
    }
    // every member crossed in some entry, or none
    Tensor per_member = crossed;
    for (int64_t a = 0; a < I.elem_rank(); ++a) {
        per_member = per_member.any(-1);
    }
    if (per_member.min().item() == 0) {
        CORA_FAIL(Error::not_supported,
                  "mink_diff: the members of a batch must all be empty or none");
    }
    return priv_empty(I);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::mink_diff are wrong.
void aux_check_inputs(const Interval &self, const Interval &S) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "mink_diff: the intervals differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

/// Raises if the inputs of Interval::mink_diff are wrong.
void aux_check_inputs(const Interval &self, int elem_rank, const Tensor &p) {
    if (!(elem_rank == 1 && is_vector(p, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "mink_diff: the point must be a vector of the dimension " +
                      std::to_string(self.dim()) + " of the interval, got the shape " +
                      shape_text(p.shape()));
    }
}

/// Raises if the inputs of Interval::mink_diff are wrong.
void aux_check_inputs(const Interval &self, const ContSet &S,
                      const std::optional<std::string> &method) {
    // CORA raises for these as for the other operands
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "mink_diff: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
    if (!(!method || *method == "exact" || *method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "mink_diff: method must be 'exact' or 'inner', got '" + *method + "'");
    }
    // there is no exact algorithm for a set that is no interval
    if (!(!method || *method != "exact")) {
        CORA_FAIL(Error::no_exact_alg,
                  "mink_diff: there is no exact algorithm for a " + S.class_name());
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::mink_diff(const Interval &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the difference of the bounds
    return aux_box_or_empty(*this, inf_ - S.inf(), sup_ - S.sup());
}

Interval Interval::mink_diff(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, elem_rank_, p);
    }

    // 1. minus the point
    return minus(p);
}

Interval Interval::mink_diff(const ContSet &S, const std::optional<std::string> &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S, method);
    }

    // 1. the support function of S along +-e_i bounds coordinate i of the difference
    const Tensor axes = inf_.eye_like(dim());
    // 2. the lower and upper parts
    std::vector<Tensor> up, down;
    // 3. per coordinate
    for (int64_t i = 0; i < dim(); ++i) {
        const Tensor e = axes.slice(-2, i, i + 1).squeeze(-2);
        // a direction is a vector (n), its support (...) one coordinate
        up.push_back(S.support_function(e).expand_dims(-1));
        down.push_back(S.support_function(-e).expand_dims(-1));
    }
    // 4. the interval, empty if the bounds cross
    return aux_box_or_empty(*this, inf_ + Tensor::concat(down, -1), sup_ - Tensor::concat(up, -1));
}

Set Interval::mink_diff_impl(const ContSet &S2, const std::optional<std::string> &method) const {
    // 1. an interval takes the exact rule, any other set the support function
    if (S2.class_id() == ClassId::interval) {
        return mink_diff(static_cast<const Interval &>(S2));
    }
    // 2. the difference
    return mink_diff(S2, method);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
