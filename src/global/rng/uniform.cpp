// uniform - uniformly distributed random numbers from a Rng, in an interval
//
// Draws lo + u (hi - lo) with u uniform in (0, 1], so the numbers lie in (lo, hi]. The output is
// cut into chunks of 65536 numbers, each from a stream of its own, derived from the seed and the
// number of draws made so far: the numbers do not depend on how many threads fill the chunks, and
// two draws of the same Rng differ.
//
// Syntax:
//           R.uniform(out, n, lo, hi);
//           x = R.uniform(n, lo, hi);
//           x = R.uniform(lo, hi);
//
// Inputs:
//           R - the generator
//           out - where the n numbers are written (n doubles)
//           n - the number of draws
//           lo - the lower end of the interval
//           hi - the upper end of the interval
//
// Outputs:
//           x - the n draws (n), or one draw
//
// See also: normal, rng

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Rng, split from rng.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "global/rng/private/priv_chunked.h"
#include "global/rng/private/priv_grain.h" // IWYU pragma: keep
#include "global/rng/private/priv_mix.h"
#include "global/rng/private/priv_stream.h" // IWYU pragma: keep
#include "global/rng/private/priv_xoshiro.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace cora {


// ===========================================  MAIN  =========================================== //

void Rng::uniform(double *out, std::size_t n, double lo, double hi) {
    // 1. the width of the interval
    const double span = hi - lo;
    // 2. the stream of this draw
    const std::uint64_t base = priv_mix(seed_ ^ priv_mix(++draws_));
    // 3. every chunk of the output has a stream of its own
    priv_chunked(out, n, base, [=](Xoshiro &s, double *o, std::size_t k) {
        for (std::size_t i = 0; i < k; ++i) {
            o[i] = s.unit() * span + lo;
        }
    });
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
