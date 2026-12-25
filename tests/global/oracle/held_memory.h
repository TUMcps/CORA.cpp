// held_memory - the bytes that a test program holds, and the number of its allocations
//
// The global operator new counts for the libraries of the program too, so that a test sees memory
// that no result shows. The bytes are those of malloc, so they depend on the machine: compare two
// calls of one run, never with a fixed number. Linux alone.
//
// Syntax:
//           const int64_t peak = test::peak_bytes([&] { nn.verify(p, 60, o); });
//           const int64_t n = test::allocations([&] { nn.verify(p, 60, o); });
//
// See also: step_clock.h, test_lean_nn_verify_costs

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#if defined(__linux__)

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <malloc.h>
#include <new>

namespace test {

/// The bytes held, their peak, and the number of allocations.
inline std::atomic<int64_t> held_bytes{0}, held_peak{0}, held_count{0};

/// The most bytes that a call held on top of those before it.
template <typename Call>
int64_t peak_bytes(const Call &call) {
    const int64_t before = held_bytes;
    held_peak = before;
    call();
    return held_peak - before;
}

/// The number of allocations of a call.
template <typename Call>
int64_t allocations(const Call &call) {
    const int64_t before = held_count;
    call();
    return held_count - before;
}

} // namespace test

void *operator new(std::size_t n) {
    void *at = std::malloc(n == 0 ? 1 : n);
    if (!at) {
        throw std::bad_alloc();
    }
    ++test::held_count;
    const int64_t held = test::held_bytes += int64_t(malloc_usable_size(at));
    int64_t peak = test::held_peak;
    while (held > peak && !test::held_peak.compare_exchange_weak(peak, held)) {
    }
    return at;
}
[[gnu::noinline]] void operator delete(void *at) noexcept {
    test::held_bytes -= int64_t(malloc_usable_size(at));
    std::free(at);
}
void operator delete(void *at, std::size_t) noexcept { operator delete(at); }

#endif

// ---------------------------------------  END OF CODE  ---------------------------------------- //
