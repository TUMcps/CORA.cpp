// uniform - the uniform of Rng
//
// Syntax:
//           R.uniform(out, n, lo, hi);
//           res = R.uniform(n, lo, hi);
//           res = R.uniform(lo, hi);
//
// Inputs:
//           out - a double
//           n - a std::size_t
//           lo - a double
//           hi - a double
//
// Outputs:
//           -
//
// See also: rng

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of Rng, split from rng.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "global/rng/private/priv_chunked.h"
#include "global/rng/private/priv_grain.h"
#include "global/rng/private/priv_mix.h"
#include "global/rng/private/priv_stream.h"
#include "global/rng/private/priv_xoshiro.h"

#include <algorithm>
#include <cmath>

namespace cora {


// ===========================================  MAIN  =========================================== //

void Rng::uniform(double *out, std::size_t n, double lo, double hi) {
    const double span = hi - lo;
    const std::uint64_t base = priv_mix(seed_ ^ priv_mix(++draws_));
    priv_chunked(out, n, base, [=](Xoshiro &s, double *o, std::size_t k) {
        for (std::size_t i = 0; i < k; ++i) o[i] = s.unit() * span + lo;
    });
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
