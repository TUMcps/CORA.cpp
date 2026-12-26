// step_clock - a clock that moves one second per read, for the tests of deadlines
//
// While a StepClock lives, the monotonic clock of the whole test program shows 1, 2, 3, ... at its
// reads, so that a deadline falls exactly on a read. A condition that the clock has reached the
// deadline d holds from the read d on, and as well from there for the deadline d - 1/2, which no
// read shows: a run ends in the same way at both, after the same number of reads. Linux alone.
//
// Syntax:
//           const test::StepClock clock;
//           const NnVerifyResult r = nn.verify(p, 7, o);
//           const int64_t n = clock.reads();
//
// See also: test_lean_nn_deadlines

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#if defined(__linux__)

#include <atomic>
#include <cstdint>
#include <ctime>
#include <sys/syscall.h>
#include <unistd.h>

namespace test {

/// The reads since the clock was started, -1 while the machine's clock runs.
inline std::atomic<int64_t> &step_clock_reads() {
    static std::atomic<int64_t> reads{-1};
    return reads;
}

/// The monotonic clock as the number of its reads, one at a time.
class StepClock {
  public:
    StepClock() { step_clock_reads() = 0; }
    ~StepClock() { step_clock_reads() = -1; }
    StepClock(const StepClock &) = delete;
    StepClock &operator=(const StepClock &) = delete;

    /// The number of reads so far.
    [[nodiscard]] int64_t reads() const { return step_clock_reads(); }
};

} // namespace test

/// The C library's clock, which this definition replaces for the libraries of the program too.
extern "C" __attribute__((used, visibility("default"))) int clock_gettime(clockid_t id,
                                                                          timespec *at) noexcept {
    if (id == CLOCK_MONOTONIC && test::step_clock_reads() >= 0) {
        at->tv_sec = ++test::step_clock_reads();
        at->tv_nsec = 0;
        return 0;
    }
    return int(syscall(SYS_clock_gettime, id, at));
}

#endif

// ---------------------------------------  END OF CODE  ---------------------------------------- //
