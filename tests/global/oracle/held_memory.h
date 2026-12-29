// held_memory - the bytes that a test program holds, and the number of its allocations
//
// The global operator new counts for the libraries of the program too, so that a test sees memory
// that no result shows. The bytes are those of malloc, so they depend on the machine: compare two
// calls of one run, never with a fixed number. On request new gives memory filled with ones.
//
// CORA_TEST_OWN_NEW is defined where the program has these operators: on Linux without
// AddressSanitizer, which pairs its own new and delete. Elsewhere a test names what it leaves out.
//
// Syntax:
//           const int64_t peak = test::peak_bytes([&] { nn.verify(p, 60, o); });
//           const int64_t n = test::allocations([&] { nn.verify(p, 60, o); });
//
// See also: step_clock.h, test_lean_nn_verify_costs, test_lean_nn_verify_budgets

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#if defined(__SANITIZE_ADDRESS__)
#define CORA_TEST_ASAN
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define CORA_TEST_ASAN
#endif
#endif
#if defined(__linux__) && !defined(CORA_TEST_ASAN)
#define CORA_TEST_OWN_NEW
#endif

#include <atomic>
#include <cstddef>

namespace test {

/// Whether the memory that new gives holds the integer 1 in every eight bytes; as a double that is
/// the least number above 0. Without effect where the program has no new of its own.
inline std::atomic<bool> fresh_ones{false};

/// With fresh_ones, the size of the blocks that hold the double 1.0 instead (0: none).
inline std::atomic<std::size_t> fresh_doubles{0};

} // namespace test

#if defined(CORA_TEST_OWN_NEW)

#include <algorithm>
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
    if (test::fresh_ones && n == test::fresh_doubles) {
        std::fill_n(static_cast<double *>(at), n / sizeof(double), 1.0);
    } else if (test::fresh_ones) {
        std::fill_n(static_cast<int64_t *>(at), n / sizeof(int64_t), 1);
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
