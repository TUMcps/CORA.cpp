// rng - a fast, deterministic source of uniforms and normals
//
// generate_random and rand_point are bound by how quickly numbers can be produced, so this is a
// xoshiro256++ stream with Box-Muller rather than <random>. rng.cpp is the one translation unit
// compiled with -ffast-math (the logarithm and the sine vectorize); the rest keeps strict IEEE.
// The output is split into fixed-size chunks, each from its own stream, so the numbers do not
// depend on how many threads filled them.
//
// Syntax:
//           Rng rng(seed);
//           rng.uniform(out, n, lo, hi);
//           rng.normal(out, n, scale);
//           x = rng.uniform(n, lo, hi);
//           x = rng.uniform(lo, hi);
//           x = rng.normal(n, scale);
//
// See also: cont_set/zonotope/generate_random.cpp

// Authors:       Claude Opus 5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora {

/// The seed every instance starts from, so a warm daemon behaves like a fresh process.
inline constexpr unsigned long long kSeed = 0;

/// A fast, deterministic source of uniform and normal random numbers.
class Rng {
  public:
    /// The generator with a seed.
    explicit Rng(std::uint64_t seed) : seed_(seed) {}

    /// Restarts the stream, so a warm daemon behaves like a fresh process.
    void reset() { draws_ = 0; }

    /// Fills out[0..n) with draws uniform in (lo, hi].
    void uniform(double *out, std::size_t n, double lo, double hi);

    /// Fills out[0..n) with scale * N(0, 1).
    void normal(double *out, std::size_t n, double scale);

    /// n draws uniform in (lo, hi], as one call of the filling form.
    std::vector<double> uniform(std::size_t n, double lo, double hi) {
        std::vector<double> out(n);
        uniform(out.data(), n, lo, hi);
        return out;
    }

    /// One draw uniform in (lo, hi], as one call of the filling form.
    double uniform(double lo, double hi) { return uniform(std::size_t{1}, lo, hi)[0]; }

    /// n draws of scale * N(0, 1), as one call of the filling form.
    std::vector<double> normal(std::size_t n, double scale) {
        std::vector<double> out(n);
        normal(out.data(), n, scale);
        return out;
    }

  private:
    std::uint64_t seed_;
    std::uint64_t draws_ = 0;
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
