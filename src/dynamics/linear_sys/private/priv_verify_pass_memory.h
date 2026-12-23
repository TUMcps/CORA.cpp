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
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no limit

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>

namespace cora::dynamics {

/// The most that a pass may take, 8 GiB: a desktop of 16 GB survives it, and no benchmark comes
/// near it. Tuning, no part of a proof.
inline constexpr std::uint64_t kPassBytes = std::uint64_t{8} << 30U;

/// The peak memory of a pass, estimated from above.
std::uint64_t priv_verify_pass_bytes(std::int64_t N, std::int64_t S, std::int64_t n,
                                     std::int64_t columns);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
