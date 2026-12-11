// mask - the answer of a predicate for a batch of sets, one flag per member
//
// The predicates on a batch (contains, is_intersecting, isequal, is_full_dim, is_bounded) return a
// mask of the batch shape, 0-d for one set. As in NumPy, a mask converts to bool only if it has
// exactly one member; for a batch, all() says whether every member has the property (true without
// members) and any() whether some member has it (false without members). Raises Error::wrong_value
// if a mask of several or no members is converted to bool.
//
// Syntax:
//           Mask m(flags);
//           Mask m(answer, like);
//           Mask m = I.contains(p);
//
// Inputs:
//           flags - one flag per member (...), 0 or 1
//           answer - the answer for one set
//           like - a tensor of any shape that gives the backend, the device and the dtype
//           I - a set
//           p - points (..., n)
//
// Outputs:
//           m - the mask; m.tensor() holds 1 for a member that has the property, else 0
//
// See also: EmptyMask, Interval::contains

// Authors:       Claude Opus 5.5
// Written:       22-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's predicates answer one logical for one set; the batch is CORA.cpp's.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <string>
#include <utility>

namespace cora::sets {

/// What a predicate answers for a batch of sets: one flag per member.
class Mask {
  public:
    /// The flags of the members: 0 or 1, of the batch shape.
    explicit Mask(Tensor flags) : flags_(std::move(flags)) {}

    /// The answer for one set, on the backend and dtype of `like`.
    Mask(bool answer, const Tensor &like) : flags_(like.full_like(Shape{}, answer ? 1.0 : 0.0)) {}

    /// The flags, 1 where the member has the property.
    const Tensor &tensor() const noexcept { return flags_; }

    /// Whether every member has the property (a batch without members: true).
    bool all() const { return flags_.numel() == 0 || flags_.min().item() != 0; }

    /// Whether some member has it.
    bool any() const { return flags_.numel() != 0 && flags_.max().item() != 0; }

    /// The answer for one set; throws for a batch (use all() or any()), like NumPy.
    // NOLINTNEXTLINE(google-explicit-constructor): the answer for one set is its bool
    operator bool() const {
        if (flags_.numel() != 1) {
            CORA_FAIL(Error::wrong_value, "the truth value of a mask of " +
                                              std::to_string(flags_.numel()) +
                                              " members is ambiguous: use all() or any()");
        }
        return flags_.item() != 0;
    }

  private:
    Tensor flags_;
};

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
