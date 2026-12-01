// priv_xoshiro - a helper of the functions of Rng that several files share
//
// See also: priv_xoshiro.cpp

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "global/rng/private/priv_mix.h"

#include <algorithm>
#include <cmath>

namespace cora {

/// xoshiro256++: four multiply-free operations per number, and long enough for any
/// instance in the catalog.
struct Xoshiro {
    std::uint64_t s[4];

    explicit Xoshiro(std::uint64_t seed) {
        for (auto &v : s) {
            seed = priv_mix(seed);
            v = seed;
        }
    }

    std::uint64_t next() {
        const std::uint64_t r = rotl(s[0] + s[3], 23) + s[0];
        const std::uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return r;
    }

    // U(0, 1]: the open end keeps the logarithm of Box–Muller finite.
    double unit() { return static_cast<double>((next() >> 11) + 1) * 0x1p-53; }

    static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
