// basic - the accessors of Partition: its segments and its state space
//
// See also: cora/dynamics/partition/partition.h

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of segments of every dimension.
std::vector<int64_t> aux_segments(const std::vector<std::vector<double>> &dividers) {
    std::vector<int64_t> segments;
    segments.reserve(dividers.size());
    for (const std::vector<double> &d : dividers) {
        segments.push_back(int64_t(d.size()) - 1);
    }
    return segments;
}

/// The first and the last divider of every dimension.
std::pair<std::vector<double>, std::vector<double>>
aux_ends(const std::vector<std::vector<double>> &dividers) {
    std::vector<double> lo, hi;
    for (const std::vector<double> &d : dividers) {
        lo.push_back(d.front());
        hi.push_back(d.back());
    }
    return {lo, hi};
}

} // namespace


// ===========================================  MAIN  =========================================== //


// =====================================  nr_of_segments  ===================================== //
// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// The number of segments of every dimension.
std::vector<int64_t> Partition::nr_of_segments() const {
    // check inputs
    InputChecks checks;

    // 1. one segment between two dividers
    return aux_segments(dividers_);
}


// ========================================  intervals  ======================================= //
// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// The state space, from the first to the last divider of every dimension.
Interval Partition::intervals() const {
    // check inputs
    InputChecks checks;

    // 1. the first and the last divider of every dimension
    const auto [lo, hi] = aux_ends(dividers_);
    // 2. the state space
    return {Tensor::like(like_, lo, {dim()}), Tensor::like(like_, hi, {dim()})};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
