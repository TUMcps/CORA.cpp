// priv_verify_pass_memory - the memory that a pass of verify over N steps takes
//
// The support function algorithm keeps the rows l_k of all steps, their products with the columns
// of the sets, and the sums over them: for tight specifications, whose passes take millions of
// steps, more than a machine has. The number is computed before a pass allocates, from the sizes
// alone, so that a verdict never depends on the machine.
//
// Syntax:
//           const std::uint64_t bytes = priv_verify_pass_bytes(N, S, n, columns);
//           if (bytes > kPassBytes) { ... }
//
// Inputs:
//           N - the number of steps
//           S - the number of halfspaces
//           n - the number of states
//           columns - the number of products kept per row l_k
//
// Outputs:
//           bytes - an upper estimate of the peak, the largest 64-bit number if none holds it
//
// See also: priv_verify_ra_support_function.cpp

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no limit
// CORA.cpp: coracpp/linearSys/verify_pass_memory

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_verify_pass_memory.h"

#include <cstdint>
#include <limits>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr std::uint64_t kRowCopies = 3;     // the rows l_k, their absolute values and one copy
constexpr std::uint64_t kProductCopies = 2; // the products as computed, and by columns
constexpr std::uint64_t kRowSums = 24;      // the distances, errors and sums per row
constexpr std::uint64_t kStepOverhead = 32; // a tensor per step while the rows are propagated

constexpr std::uint64_t kMost = std::numeric_limits<std::uint64_t>::max();

/// a + b, or the largest number if it does not hold it.
std::uint64_t aux_plus(std::uint64_t a, std::uint64_t b) { return a > kMost - b ? kMost : a + b; }

/// a b, or the largest number if it does not hold it.
std::uint64_t aux_times(std::uint64_t a, std::uint64_t b) {
    return b != 0 && a > kMost / b ? kMost : a * b;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::uint64_t priv_verify_pass_bytes(std::int64_t N, std::int64_t S, std::int64_t n,
                                     std::int64_t columns) {
    // 1. the numbers of one row
    const std::uint64_t row = aux_plus(aux_plus(aux_times(kRowCopies, std::uint64_t(n)),
                                                aux_times(kProductCopies, std::uint64_t(columns))),
                                       kRowSums);
    // 2. of one time point: a row per halfspace
    const std::uint64_t point = aux_plus(aux_times(row, std::uint64_t(S)), kStepOverhead);
    // 3. result: over the N + 1 time points
    return aux_times(aux_times(point, std::uint64_t(N) + 1), sizeof(double));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
