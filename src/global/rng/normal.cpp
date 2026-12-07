// normal - the normal of Rng
//
// Syntax:
//           R.normal(out, n, scale);
//           res = R.normal(n, scale);
//
// Inputs:
//           out - a double
//           n - a std::size_t
//           scale - a double
//
// Outputs:
//           -
//
// See also: rng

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


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Box-Muller over the whole chunk: uniforms first, so the transcendentals vectorize.
void aux_box_muller(Xoshiro &s, double *o, std::size_t k, double scale) {
    const std::size_t pairs = k / 2;
    for (std::size_t i = 0; i < pairs; ++i) {
        o[2 * i] = s.unit();
        o[2 * i + 1] = s.unit();
    }
    for (std::size_t i = 0; i < pairs; ++i) {
        const double radius = scale * std::sqrt(-2.0 * std::log(o[2 * i]));
        const double angle = 6.283185307179586 * o[2 * i + 1];
        o[2 * i] = radius * std::cos(angle);
        o[2 * i + 1] = radius * std::sin(angle);
    }
    if (k & 1) {
        const double radius = scale * std::sqrt(-2.0 * std::log(s.unit()));
        o[k - 1] = radius * std::cos(6.283185307179586 * s.unit());
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void Rng::normal(double *out, std::size_t n, double scale) {
    // 1. the stream of this draw
    const std::uint64_t base = priv_mix(seed_ ^ priv_mix(++draws_));
    // 2. every chunk of the output has a stream of its own
    priv_chunked(out, n, base,
                 [=](Xoshiro &s, double *o, std::size_t k) { aux_box_muller(s, o, k, scale); });
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
