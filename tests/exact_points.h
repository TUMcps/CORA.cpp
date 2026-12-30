// exact_points - points of zonotopes and their images under linear maps in exact arithmetic
//
// A real number as a sum of doubles that do not overlap: sums and products without any rounding,
// for the tests of bounds that must contain the exact values (outward rounding).

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace test {

using cora::Rng;
using cora::Tensor;
using Vec = std::vector<double>;


// Exact numbers -----------------------------------------------------------------------------------

/// A real number as a sum of doubles that do not overlap, the least first (Shewchuk's expansions):
/// sums and products without rounding while nothing leaves the float range.
struct Exact {
    Vec parts;

    /// Adds a double.
    void add(double x) {
        Vec out;
        for (const double p : parts) {
            const double s = x + p, t = s - x;
            const double rest = (x - (s - t)) + (p - t);
            if (rest != 0) {
                out.push_back(rest);
            }
            x = s;
        }
        if (x != 0) {
            out.push_back(x);
        }
        parts = out;
    }

    /// Adds a times the number z.
    void add(double a, const Exact &z) {
        for (const double p : z.parts) {
            const double m = a * p;
            add(std::fma(a, p, -m));
            add(m);
        }
    }

    /// The sign: that of the largest part (0 for a part of 0 alone).
    double sign() const { return parts.empty() ? 0 : parts.back(); }
};

/// The points of a set are exact vectors.
using Point = std::vector<Exact>;

/// The rows W z + b.
inline Point exact_linear(const Tensor &W, const Tensor &b, const Point &z) {
    const Vec w = W.data(), offset = b.data();
    Point y(offset.size());
    for (std::size_t i = 0; i < y.size(); ++i) {
        y[i].add(offset[i]);
        for (std::size_t j = 0; j < z.size(); ++j) {
            y[i].add(w[i * z.size() + j], z[j]);
        }
    }
    return y;
}

/// The point c + sum_i beta_i G_i + side dr of the set (side per entry; undefined dr: none).
inline Point exact_point(const Tensor &c, const Tensor &G, const Tensor &dr, const Vec &beta,
                         const Vec &side) {
    const Vec cv = c.data(), g = G.data(), d = dr.defined() ? dr.data() : Vec(cv.size(), 0.0);
    Point z(cv.size());
    for (std::size_t j = 0; j < z.size(); ++j) {
        z[j].add(cv[j]);
        for (std::size_t i = 0; i < beta.size(); ++i) {
            z[j].add(beta[i], Exact{{g[i * z.size() + j]}});
        }
        z[j].add(side[j], Exact{{d[j]}});
    }
    return z;
}

/// Whether z - c - sum_i beta_i G_i is within dr in every entry.
inline bool exact_inside(const Point &z, const Tensor &c, const Tensor &G, const Tensor &dr,
                         const Vec &beta) {
    const Point at = exact_point(c, G, dr, beta, Vec(z.size(), 0.0));
    const Vec d = dr.defined() ? dr.data() : Vec(z.size(), 0.0);
    for (std::size_t j = 0; j < z.size(); ++j) {
        for (const double sign : {1.0, -1.0}) {
            // sign (z - at) - dr <= 0
            Exact gap;
            gap.add(sign, z[j]);
            gap.add(-sign, at[j]);
            gap.add(-d[j]);
            if (gap.sign() > 0) {
                return false;
            }
        }
    }
    return true;
}


// The random numbers ------------------------------------------------------------------------------

/// Random numbers; `wide`: of sizes 2^-20 to 2^20, so that sums cancel.
struct Random {
    Rng rng;
    bool wide = false;

    double number() {
        // (the factor: a uniform number alone has too few digits for a sum to round)
        const double x = rng.uniform(-1.0, 1.0) * 0.7;
        return wide ? std::ldexp(x, int(std::floor(rng.uniform(-20.0, 21.0)))) : x;
    }
    Tensor matrix(int64_t m, int64_t n) {
        Vec v(std::size_t(m * n));
        for (double &x : v) {
            x = number();
        }
        return Tensor::from_data(v, {m, n});
    }
    /// n signs.
    Vec corner(std::size_t n) {
        Vec v(n);
        for (double &x : v) {
            x = rng.uniform(-1.0, 1.0) > 0 ? 1.0 : -1.0;
        }
        return v;
    }
};

/// How many of the points lie outside, with outward rounding and without.
struct Outside {
    int on = 0, off = 0;
};

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
