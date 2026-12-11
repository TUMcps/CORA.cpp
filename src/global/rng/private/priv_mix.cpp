// priv_mix - the SplitMix64 mix of a counter into a seed
//
// See also: priv_mix.h

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/rng/private/priv_mix.h"

#include <cmath>
#include <cstdint>

namespace cora {


// ===========================================  MAIN  =========================================== //

/// SplitMix64, to turn a counter into an uncorrelated seed.
std::uint64_t priv_mix(std::uint64_t z) {
    // 1. the counter moved by the golden-ratio increment
    z += 0x9e3779b97f4a7c15ULL;
    // 2. the first xor-shift and multiply
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    // 3. the second xor-shift and multiply
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    // 4. the final xor-shift
    return z ^ (z >> 31);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
