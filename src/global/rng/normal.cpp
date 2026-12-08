// normal - normally distributed random numbers from a Rng, scaled
//
// Draws scale * N(0, 1) by the Box-Muller transform, from uniforms in (0, 1]. The output is cut
// into chunks of 65536 numbers, each from a stream of its own, derived from the seed and the number
// of draws made so far: the numbers do not depend on how many threads fill the chunks, and two
// draws of the same Rng differ.
//
// Syntax:
//           R.normal(out, n, scale);
//           x = R.normal(n, scale);
//
// Inputs:
//           R - the generator
//           out - where the n numbers are written (n doubles)
//           n - the number of draws
//           scale - the standard deviation of the draws
//
// Outputs:
//           x - the n draws (n)
//
// See also: uniform, rng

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
