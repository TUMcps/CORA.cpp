// priv_chunked - a helper of the functions of Rng that several files share
//
// See also: priv_chunked.cpp

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/rng/private/priv_grain.h" // IWYU pragma: keep
#include "global/rng/private/priv_mix.h"
#include "global/rng/private/priv_stream.h"
#include "global/rng/private/priv_xoshiro.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace cora {

/// Runs fill(stream, out, count) over the output, chunk by chunk.
template <typename F>
void priv_chunked(double *out, std::size_t n, std::uint64_t base, F fill) {
    const std::size_t chunks = (n + kStream - 1) / kStream;
#pragma omp parallel for schedule(static) if (n >= kGrain)
    for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(chunks); ++c) {
        const std::size_t start = static_cast<std::size_t>(c) * kStream;
        Xoshiro stream(priv_mix(base ^ priv_mix(static_cast<std::uint64_t>(c))));
        fill(stream, out + start, std::min(kStream, n - start));
    }
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
