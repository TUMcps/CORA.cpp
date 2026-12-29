// priv_factors_proved - whether factors prove points of a constrained polynomial zonotope
//
// The factors of every point lie in the unit box, miss no constraint by more than the tolerance
// times the sum of the magnitudes of its row, and give the point up to the tolerance, or that share
// of a coordinate. Everything is evaluated over the rationals.
//
// Syntax:
//           bool res = priv_factors_proved(S, r);
//
// Inputs:
//           S - a constrained polynomial zonotope of dimension n
//           r - points and the factors of each, the dependent ones first
//
// Outputs:
//           res - whether all of them are proved
//
// See also: priv_rand_factors, ConPolyZono::rand_point

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA does not check the points
// CORALean: ContSet/ConPolyZono/Float/Operations/PointsCertified.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "global/exact_rational.h"
#include "sets/con_poly_zono/private/priv.h"
#include "sets/cont_set/private/priv_require_proved.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;

/// |q|.
Q aux_abs(const Q &q) { return q.sign() < 0 ? -q : q; }

/// The monomials a^E_j of the rows of E.
std::vector<Q> aux_monomials(const Exponents &E, const std::vector<double> &a) {
    std::vector<Q> out;
    for (const auto &row : E) {
        Q value(1);
        for (std::size_t k = 0; k < row.size(); ++k) {
            for (int64_t e = 0; e < int64_t(row[k]); ++e) {
                value = value * Q::from_double(a[k]);
            }
        }
        out.push_back(value);
    }
    return out;
}

/// The set on the host.
struct Host {
    std::size_t n, p, q;
    std::vector<double> c, G, GI, A, b; ///< G (h, n) and GI (q, n) row-major, A (m, l)
};

/// Whether the factors x hold every constraint up to tol in the size of its row.
bool aux_on_constraints(const Host &H, const Exponents &E, const std::vector<double> &x,
                        const Q &tol) {
    const std::vector<Q> mono = aux_monomials(E, x);
    for (std::size_t r = 0; r < H.b.size(); ++r) {
        Q miss = -Q::from_double(H.b[r]), size = aux_abs(miss);
        for (std::size_t l = 0; l < mono.size(); ++l) {
            const Q a = Q::from_double(H.A[r * mono.size() + l]);
            miss = miss + a * mono[l];
            size = size + aux_abs(a);
        }
        if (tol * size < aux_abs(miss)) {
            return false;
        }
    }
    return true;
}

/// Whether the factors x give the point y up to tol, or that share of a coordinate.
bool aux_gives(const Host &H, const Exponents &E, const std::vector<double> &x, const double *y,
               const Q &tol) {
    const std::vector<Q> mono = aux_monomials(E, x);
    for (std::size_t i = 0; i < H.n; ++i) {
        const Q at = Q::from_double(y[i]);
        Q miss = Q::from_double(H.c[i]) - at;
        for (std::size_t l = 0; l < mono.size(); ++l) {
            miss = miss + Q::from_double(H.G[l * H.n + i]) * mono[l];
        }
        // the independent generators
        for (std::size_t j = 0; j < H.q; ++j) {
            miss = miss + Q::from_double(H.GI[j * H.n + i]) * Q::from_double(x[H.p + j]);
        }
        if (tol * std::max(Q(1), aux_abs(at)) < aux_abs(miss)) {
            return false;
        }
    }
    return true;
}

/// The set on the host.
Host aux_host(const ConPolyZono &S) {
    const auto n = std::size_t(S.dim());
    const std::vector<double> GI = S.independent_generators().data();
    return {n,
            S.ids().size(),
            n == 0 ? 0 : GI.size() / n,
            S.c().data(),
            S.generators().data(),
            GI,
            S.A().data(),
            S.b().data()};
}

/// Whether the factors x are factors of S that give the point y.
bool aux_proved(const Host &H, const ConPolyZono &S, const std::vector<double> &x,
                const double *y) {
    const Q tol = Q::from_double(kPointsProved);
    return std::all_of(x.begin(), x.end(), [](double v) { return std::abs(v) <= 1.0; }) &&
           aux_on_constraints(H, S.constraint_exponents(), x, tol) &&
           aux_gives(H, S.exponents(), x, y, tol);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_factors_proved(const ConPolyZono &S, const RandomFactors &r) {
    // 1. the set on the host
    const Host H = aux_host(S);
    // 2. every point by its factors
    for (std::size_t k = 0; k < r.factors.size(); ++k) {
        if (!aux_proved(H, S, r.factors[k], &r.points[k * H.n])) {
            return false;
        }
    }
    // 3. all of them
    return true;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
