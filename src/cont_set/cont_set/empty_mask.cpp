// empty_mask - the construction, queries and combinations of the mask of empty members (#163)
//
// A set that can be empty says so by a mask of its batch shape, one flag per member, and never by
// its data: no zero columns, negative radii or infeasible rows. The data of an empty member keeps
// the shapes of the set (n stays) and is not read. A mask whose members are all empty or none is
// empty keeps no flags, whatever the batch shape. Error::dimension_mismatch if the number of flags
// is not the number of members of the batch, or two batch shapes do not broadcast.
//
// The mask lives in ContSet, so every class adopts it the same way; a set without empty members
// holds no flags at all. This file defines the constructor, flags, either, both and stack.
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
// See also: ContSet::empty_mask, Interval::empty

// Authors:       Claude Opus 5.5
// Written:       19-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA stores an empty set in its data (zeros(n, 0), an infeasible constraint).

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_mask.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The flags of `shape` broadcast to `batch` (numpy's rule, axes aligned at the end).
std::vector<uint8_t> aux_broadcast(const Shape &shape, const std::vector<uint8_t> &flags,
                                   const Shape &batch) {
    const int64_t rank = batch.size(), offset = rank - shape.size();
    if (offset < 0) {
        CORA_FAIL(Error::dimension_mismatch, "EmptyMask: the batch " + shape_text(shape) +
                                                 " does not broadcast to " + shape_text(batch));
    }
    for (int64_t a = 0; a < shape.size(); ++a) {
        if (shape[a] != 1 && shape[a] != batch[a + offset]) {
            CORA_FAIL(Error::dimension_mismatch, "EmptyMask: the batch " + shape_text(shape) +
                                                     " does not broadcast to " + shape_text(batch));
        }
    }
    std::vector<uint8_t> out(batch.numel());
    std::vector<int64_t> index(rank, 0);
    for (uint8_t &flag : out) {
        int64_t source = 0;
        for (int64_t a = 0; a < shape.size(); ++a) {
            source = source * shape[a] + (shape[a] == 1 ? 0 : index[a + offset]);
        }
        flag = flags[source];
        for (int64_t a = rank - 1; a >= 0; --a) { // the next index, row major
            if (++index[a] < batch[a]) {
                break;
            }
            index[a] = 0;
        }
    }
    return out;
}

/// The batch shape both shapes broadcast to.
Shape aux_joint(const Shape &a, const Shape &b) {
    const int64_t rank = std::max(a.size(), b.size());
    Shape out;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t x = i - (rank - a.size()) >= 0 ? a[i - (rank - a.size())] : 1;
        const int64_t y = i - (rank - b.size()) >= 0 ? b[i - (rank - b.size())] : 1;
        if (x != y && x != 1 && y != 1) {
            CORA_FAIL(Error::dimension_mismatch, "EmptyMask: the batches " + shape_text(a) +
                                                     " and " + shape_text(b) + " do not broadcast");
        }
        out.push_back(x == 1 ? y : x);
    }
    return out;
}

/// The flags as 0 and 1.
std::vector<uint8_t> aux_normalize(std::vector<uint8_t> flags) {
    for (uint8_t &f : flags) {
        f = f != 0;
    }
    return flags;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Construction ------------------------------------------------------------------------------------

EmptyMask::EmptyMask(const Shape &batch, std::vector<uint8_t> flags) {
    // check inputs
    InputChecks checks;

    // 1. a flag per member
    if (static_cast<int64_t>(flags.size()) != batch.numel()) {
        CORA_FAIL(Error::dimension_mismatch, "EmptyMask: " + std::to_string(flags.size()) +
                                                 " flags for the batch " + shape_text(batch));
    }
    // 2. the members that are empty
    const auto set = std::count_if(flags.begin(), flags.end(), [](uint8_t f) { return f != 0; });
    // 3. none or all are empty: a uniform mask, which keeps no flags
    if (set == 0 || set == static_cast<int64_t>(flags.size())) {
        state_ = set == 0 ? State::none : State::all;
        return;
    }
    // 4. some members are empty: keep the flags
    state_ = State::mixed;
    // 5. the batch shape
    shape_ = batch;
    // 6. the flags as 0 and 1
    flags_ = aux_normalize(std::move(flags));
}


// Queries -----------------------------------------------------------------------------------------

std::vector<uint8_t> EmptyMask::flags(const Shape &batch) const {
    // check inputs
    InputChecks checks;

    // 1. a uniform mask
    if (state_ != State::mixed) {
        return std::vector<uint8_t>(batch.numel(), state_ == State::all);
    }
    // 2. the flags broadcast to the batch
    return aux_broadcast(shape_, flags_, batch);
}


// Combination -------------------------------------------------------------------------------------

EmptyMask EmptyMask::either(const EmptyMask &other) const {
    // check inputs
    InputChecks checks;

    // 1. a uniform mask decides alone; else the flags of the joint batch, or-ed
    if (state_ == State::all || other.state_ == State::none) {
        return *this;
    }
    // 2. a uniform mask decides
    if (other.state_ == State::all || state_ == State::none) {
        return other;
    }
    // 3. the joint batch
    const Shape batch = aux_joint(shape_, other.shape_);
    // 4. flags of this mask
    std::vector<uint8_t> a = flags(batch);
    // 5. flags of the other
    const std::vector<uint8_t> b = other.flags(batch);
    // 6. or-ed
    for (std::size_t k = 0; k < a.size(); ++k) {
        a[k] = a[k] | b[k];
    }
    // 7. the mask
    return {batch, std::move(a)};
}

EmptyMask EmptyMask::both(const EmptyMask &other) const {
    // check inputs
    InputChecks checks;

    // 1. a uniform mask decides alone; else the flags of the joint batch, and-ed
    if (state_ == State::none || other.state_ == State::all) {
        return *this;
    }
    // 2. a uniform mask decides
    if (other.state_ == State::none || state_ == State::all) {
        return other;
    }
    // 3. the joint batch
    const Shape batch = aux_joint(shape_, other.shape_);
    // 4. flags of this mask
    std::vector<uint8_t> a = flags(batch);
    // 5. flags of the other
    const std::vector<uint8_t> b = other.flags(batch);
    // 6. and-ed
    for (std::size_t k = 0; k < a.size(); ++k) {
        a[k] = a[k] & b[k];
    }
    // 7. the mask
    return {batch, std::move(a)};
}

EmptyMask EmptyMask::stack(const std::vector<EmptyMask> &masks, const Shape &batch) {
    // check inputs
    InputChecks checks;

    // 1. the stacked batch shape
    Shape stacked;
    // 2. the number of masks
    stacked.push_back(static_cast<int64_t>(masks.size()));
    // 3. the batch
    for (const int64_t d : batch) {
        stacked.push_back(d);
    }
    // 4. the members' flags one after the other, each broadcast to the batch
    std::vector<uint8_t> flags;
    // 5. room for the flags
    flags.reserve(stacked.numel());
    // 6. one mask after the other
    for (const EmptyMask &m : masks) {
        const std::vector<uint8_t> f = m.flags(batch);
        flags.insert(flags.end(), f.begin(), f.end());
    }
    // 7. the mask
    return {stacked, std::move(flags)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
