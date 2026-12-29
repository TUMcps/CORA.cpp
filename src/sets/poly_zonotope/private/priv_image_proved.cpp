// priv_image_proved - an exact proof that a point is a value of a polynomial map on the unit box
//
// The candidate x is a preimage of y itself, or n of its factors are left free within a radius r
// (2^-30, 2^-20 or 2^-12) and Krawczyk's test is passed: with the exact slopes J at x and the
// approximate inverse C, every row of |I - C J| plus what the slopes may change within r sums up to
// q < 1, and q r + |C (f(x) - y)| <= r. Then the free factors have a value in [-1, 1] at which f is
// y. A monomial changes by at most prod (|x_j| + r_j)^e_j - prod |x_j|^e_j. All numbers are
// rationals, so the answer true is a proof.
//
// Syntax:
//           bool res = priv_image_proved(f, y, hint);
//
// Inputs:
//           f - the map x -> c + sum_i G_i x^E_i with n values and p factors
//           y - the point (n)
//           hint - the candidate, its free factors and the approximate inverse
//
// Outputs:
//           res - whether y is proved to be a value of f; false proves nothing
//
// See also: priv_image, exact_rational
//
// References:
//    [1] R. Krawczyk, "Newton-Algorithmen zur Bestimmung von Nullstellen mit Fehlerschranken",
//        Computing 4, 1969

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/contains_.m
// CORALean: ContSet/PolyZonotope/Float/Operations/NewtonTestTerms.lean, ZeroCertified.lean,
// CORALean: ContSet/ConPolyZono/Float/Operations/ContainsCertified.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "global/exact_rational.h"
#include "sets/poly_zonotope/private/priv_image.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;
using Qs = std::vector<Q>;

Q aux_abs(const Q &q) { return q.sign() < 0 ? -q : q; }


// The map -----------------------------------------------------------------------------------------

/// The map f - y over the rationals.
struct Exact {
    std::size_t n = 0, p = 0;
    Qs c;              // the offset (n)
    std::vector<Qs> G; // one coefficient vector (n) per monomial
    const Exponents *E = nullptr;
};

Exact aux_exact(const PolyMap &f, const std::vector<double> &y) {
    Exact out{std::size_t(f.n), std::size_t(f.p), {}, {}, &f.E};
    for (std::size_t i = 0; i < out.n; ++i) {
        out.c.push_back(Q::from_double(f.c[i]) - Q::from_double(y[i]));
    }
    for (const std::vector<double> &g : f.G) {
        Qs row;
        for (const double v : g) {
            row.push_back(Q::from_double(v));
        }
        out.G.push_back(std::move(row));
    }
    return out;
}

/// The monomial with the exponents e, one less of the factor `less` if it is one.
Q aux_monomial(const Qs &x, const std::vector<int> &e, std::size_t less) {
    Q out(1);
    for (std::size_t j = 0; j < x.size(); ++j) {
        for (int k = j == less ? 1 : 0; k < e[j]; ++k) {
            out = out * x[j];
        }
    }
    return out;
}

/// The values at x.
Qs aux_values(const Exact &f, const Qs &x) {
    Qs out = f.c;
    for (std::size_t m = 0; m < f.G.size(); ++m) {
        const Q at = aux_monomial(x, (*f.E)[m], f.p);
        for (std::size_t i = 0; i < f.n; ++i) {
            out[i] = out[i] + f.G[m][i] * at;
        }
    }
    return out;
}


// The test ----------------------------------------------------------------------------------------

/// The slopes along the free factors and what they may change within the radii, both (n, n).
struct Slopes {
    std::vector<Qs> J, D;
};

/// The candidate and the certificate over the rationals, with the sizes |x_j| and |x_j| + r_j.
struct Candidate {
    Qs x, size, reach;
    std::vector<std::size_t> ind;
    std::vector<Qs> C;
};

Slopes aux_slopes(const Exact &f, const Candidate &a) {
    Slopes out{std::vector<Qs>(f.n, Qs(f.n)), std::vector<Qs>(f.n, Qs(f.n))};
    for (std::size_t m = 0; m < f.G.size(); ++m) {
        const std::vector<int> &e = (*f.E)[m];
        for (std::size_t j = 0; j < f.n; ++j) {
            const std::size_t l = a.ind[j];
            if (e[l] == 0) {
                continue;
            }
            const Q at = Q(e[l]) * aux_monomial(a.x, e, l);
            const Q off = Q(e[l]) * (aux_monomial(a.reach, e, l) - aux_monomial(a.size, e, l));
            for (std::size_t i = 0; i < f.n; ++i) {
                out.J[i][j] = out.J[i][j] + f.G[m][i] * at;
                out.D[i][j] = out.D[i][j] + aux_abs(f.G[m][i]) * off;
            }
        }
    }
    return out;
}

/// The row sum of |I - C J| within the radii.
Q aux_residual(const Candidate &a, const Slopes &s, std::size_t i) {
    Q sum;
    for (std::size_t j = 0; j < a.ind.size(); ++j) {
        Q entry(i == j ? 1 : 0), off;
        for (std::size_t k = 0; k < a.ind.size(); ++k) {
            entry = entry - a.C[i][k] * s.J[k][j];
            off = off + aux_abs(a.C[i][k]) * s.D[k][j];
        }
        sum = sum + aux_abs(entry) + off;
    }
    return sum;
}

/// Whether the test is passed with the radius r.
bool aux_passes(const Exact &f, Candidate a, const Q &r) {
    a.reach = a.size;
    for (const std::size_t l : a.ind) {
        a.reach[l] = a.size[l] + r;
    }
    if (std::any_of(a.reach.begin(), a.reach.end(), [](const Q &v) { return v > Q(1); })) {
        return false;
    }
    const Slopes s = aux_slopes(f, a);
    const Qs v = aux_values(f, a.x);
    for (std::size_t i = 0; i < f.n; ++i) {
        const Q q = aux_residual(a, s, i);
        Q step;
        for (std::size_t k = 0; k < f.n; ++k) {
            step = step + a.C[i][k] * v[k];
        }
        if (!(q < Q(1) && q * r + aux_abs(step) <= r)) {
            return false;
        }
    }
    return true;
}

/// The candidate over the rationals.
Candidate aux_candidate(const ImageHint &hint) {
    Candidate a;
    for (const double v : hint.x) {
        a.x.push_back(Q::from_double(v));
        a.size.push_back(aux_abs(a.x.back()));
    }
    a.ind.assign(hint.ind.begin(), hint.ind.end());
    a.C.resize(a.ind.size());
    for (std::size_t k = 0; k < hint.C.size(); ++k) {
        a.C[k / a.ind.size()].push_back(Q::from_double(hint.C[k]));
    }
    return a;
}

/// Whether all numbers are finite.
bool aux_finite(const std::vector<double> &v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_image_proved(const PolyMap &f, const std::vector<double> &y, const ImageHint &hint) {
    // 1. only finite numbers are rationals
    if (!aux_finite(y) || !aux_finite(hint.x) || !aux_finite(hint.C)) {
        return false;
    }
    // 2. the candidate itself is a preimage in the unit box
    const Exact g = aux_exact(f, y);
    const Candidate a = aux_candidate(hint);
    const Qs v = aux_values(g, a.x);
    // 3. exactly
    if (std::all_of(a.size.begin(), a.size.end(), [](const Q &x) { return x <= Q(1); }) &&
        std::all_of(v.begin(), v.end(), [](const Q &x) { return x.is_zero(); })) {
        return true;
    }
    // 4. else a zero near it, by one of the radii
    return a.ind.size() == g.n &&
           (aux_passes(g, a, Q::pow2(-30)) || aux_passes(g, a, Q::pow2(-20)) ||
            aux_passes(g, a, Q::pow2(-12)));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
