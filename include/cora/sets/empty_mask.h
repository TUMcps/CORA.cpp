// empty_mask - which members of a batch of sets are the empty set (#163)
//
// A set that can be empty says so by a mask of its batch shape, one flag per member, and never by
// its data: no zero columns, negative radii or infeasible rows. The data of an empty member keeps
// the shapes of the set (n stays) and is not read. A mask whose members are all empty or none is
// empty keeps no flags, whatever the batch shape. Error::dimension_mismatch if the number of flags
// is not the number of members of the batch, or two batch shapes do not broadcast.
//
// Syntax:
//           EmptyMask none;
//           EmptyMask all = EmptyMask::all_members();
//           EmptyMask m(batch, flags);
//           const EmptyMask &m = S.empty_mask();
//           bool some = m.any();
//           bool every = m.all();
//           std::vector<uint8_t> f = m.flags(batch);
//           EmptyMask e = m.either(other);
//           EmptyMask b = m.both(other);
//           EmptyMask s = EmptyMask::stack(masks, batch);
//
// Inputs:
//           batch - the batch shape of the sets, (batch...)
//           flags - one flag per member of the batch, row major, nonzero for an empty member
//           other - a second mask, broadcast against this one
//           masks - the masks of sets of one batch shape, stacked along a new first batch axis
//           S - a set whose class keeps the mask
//
// Outputs:
//           m - the mask: none empty, every member empty, or a flag per member
//           some - whether some member is empty
//           every - whether every member is empty
//           f - the flags of the members of batch, the mask broadcast to it as numpy broadcasts
//           e - empty where either mask is empty
//           b - empty where both masks are empty
//           s - the stacked mask
//
// See also: sets/cont_set/cont_set.h, sets/interval/interval.h

// Authors:       Claude Opus 5.5
// Written:       19-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: CORA stores an empty set in its data (zeros(n, 0), an infeasible constraint).

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <vector>

namespace cora::sets {

/// Which members of a batch of sets are the empty set.
class EmptyMask {
  public:
    /// No member is empty.
    EmptyMask() = default;

    /// Every member is empty, whatever the batch shape.
    static EmptyMask all_members() {
        EmptyMask m;
        m.state_ = State::all;
        return m;
    }

    /// One flag per member of the batch shape `batch`, row major (nonzero: empty).
    EmptyMask(const Shape &batch, std::vector<uint8_t> flags);

    /// Whether some member, or every member, is empty (a batch without members has none).
    bool any() const noexcept { return state_ != State::none; }

    /// Whether every member is empty.
    bool all() const noexcept { return state_ == State::all; }

    /// The flags of the members of `batch`, row major: the mask broadcast to it.
    std::vector<uint8_t> flags(const Shape &batch) const;

    /// The mask of a result that is empty where either operand is (a sum, a product), or where
    /// both are (a hull, a union).
    EmptyMask either(const EmptyMask &other) const;

    /// The members that are empty in both masks.
    EmptyMask both(const EmptyMask &other) const;

    /// The masks of sets of one batch shape `batch`, stacked along a new first batch axis.
    static EmptyMask stack(const std::vector<EmptyMask> &masks, const Shape &batch);

    friend bool operator==(const EmptyMask &a, const EmptyMask &b) {
        return a.state_ == b.state_ && a.shape_ == b.shape_ && a.flags_ == b.flags_;
    }

  private:
    enum class State : uint8_t {
        none,
        all,
        mixed,
    };
    State state_ = State::none;
    Shape shape_;                // the batch shape of the flags (mixed only)
    std::vector<uint8_t> flags_; // one per member (mixed only)
};

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
