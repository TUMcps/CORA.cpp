// priv_ids - the identifiers of the factors of a polynomial zonotope
//
// priv_ids: the identifiers 1, ..., p (the choice of a block operation): the k-th factor, counted
// from 1, has the identifier k. priv_draw_ids: new identifiers from the process-wide counter, none
// of which was returned before or given to a constructor. priv_reserve_ids: the counter counts on
// above the identifiers of a new set, so that no later draw is one of them.
//
// Syntax:
//           std::vector<int64_t> id = priv_ids(p);
//           std::vector<int64_t> id = priv_draw_ids(count);
//           priv_reserve_ids(id);
//
// See also: priv.h

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the identifiers 1, ..., p that CORA writes inline (1:p)
// CORA.cpp: coracpp/polyZonotope/ids

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The largest identifier drawn or reserved so far, over all threads.
std::atomic<int64_t> g_top{0};

/// The identifiers first, first + 1, ..., first + count - 1.
std::vector<int64_t> aux_consecutive(int64_t first, int64_t count) {
    std::vector<int64_t> id(static_cast<std::size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        id[std::size_t(i)] = first + i;
    }
    return id;
}

/// The counter at least top: raised if it is below, left as it is if another thread went higher.
void aux_raise_to(int64_t top) {
    int64_t seen = g_top.load();
    while (seen < top && !g_top.compare_exchange_weak(seen, top)) {
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<int64_t> priv_ids(int64_t p) {
    // 1. the identifiers, still zero
    std::vector<int64_t> id(static_cast<std::size_t>(p));
    // 2. the identifiers 1, ..., p
    for (int64_t i = 0; i < p; ++i) {
        id[std::size_t(i)] = i + 1;
    }
    // 3. as the list
    return id;
}

std::vector<int64_t> priv_draw_ids(int64_t count) {
    // 1. the block of count identifiers, reserved at once so that no other thread gets one of them
    const int64_t first = g_top.fetch_add(count) + 1;
    // 2. the consecutive identifiers
    return aux_consecutive(first, count);
}

void priv_reserve_ids(const std::vector<int64_t> &id) {
    // 1. the largest identifier of the set
    const int64_t top = id.empty() ? int64_t(0) : *std::max_element(id.begin(), id.end());
    // 2. the counter counts on above it
    aux_raise_to(top);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
