// con_zonotope - a constrained zonotope that encloses a constrained polynomial zonotope
//
// The factors are first rescaled to the domain that the contraction leaves. Without constraints
// the result is the zonotope of the set. "extend" makes the constraint rows extra coordinates:
// the zonotope of [c; -b] + [G 0; 0 A'] over [E, EC], its last m coordinates set to 0.
// "linearize" keeps the linear generators on their factors and puts every other one on a free
// factor (only even exponents: half into the center); the constraints f(a) = 0 become
// f(0) + J a + R = 0 with the Jacobian J at 0 and the box R of the interval Jacobian minus J
// over the domain, one more factor per row. "all" intersects both. The independent generators
// join as a zonotope. Every point of the set satisfies each form, so the result contains it.
//
// Syntax:
//           cz = cPZ.con_zonotope();
//           cz = cPZ.con_zonotope(method);
//           cz = cPZ.con_zonotope(method, contraction);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           method - the enclosure of the constraints (optional):
//             "all" (default)   the intersection of "extend" and "linearize"
//             "extend"          the constraints as extra coordinates of the zonotope enclosure
//             "linearize"       the constraints linearized at the center of the factors
//           contraction - the contraction of the factors first (optional):
//             "linearize" (default)   rescale with the linearized constraints
//             "forwardBackward"       rescale by forward-backward propagation
//             "polynomial"            rescale by the polynomial in each factor
//             "interval"              rescale by interval Newton
//             "all"                   rescale by all of them
//             "none"                  no contraction
//
// Outputs:
//           cz - a constrained zonotope that contains cPZ; Error::empty_set if the contraction
//             shows that the set is empty
//
// Guarantee: outer
//
// See also: rescale, zonotope, polytope, ConZonotope
//
// References: none (CORA cites a textbook for the contractors, which are those of rescale)

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/conZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_poly_zono/private/priv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Extend ------------------------------------------------------------------------------------------

/// The constraints as extra coordinates: [c; -b] + [G 0; 0 A'] over [E, EC], its zonotope cut by
/// the last m coordinates = 0.
ConZonotope aux_extend(const ConPolyZono &S) {
    const int64_t n = S.dim(), m = S.A().shape()[0];
    // the generators of both blocks side by side, as rows (h + q, n + m)
    const Tensor rows = Tensor::concat(
        {Tensor::concat({S.generators(), S.generators().zeros_like({S.generators().shape()[0], m})},
                        -1),
         Tensor::concat({S.A().zeros_like({S.A().shape()[1], n}), S.A().matrix_transpose()}, -1)},
        -2);
    Exponents E = S.exponents();
    E.insert(E.end(), S.constraint_exponents().begin(), S.constraint_exponents().end());
    const PolyZonotope lifted(Tensor::concat({S.c(), -S.b()}, 0), rows,
                              S.c().zeros_like({0, n + m}), E, S.ids());
    // the zonotope enclosure, its last m coordinates the constraints
    const Zonotope Z = lifted.zonotope();
    const Tensor &ZG = Z.generators();
    return {Z.center().slice(0, 0, n), ZG.slice(-1, 0, n),
            ZG.slice(-1, n, n + m).matrix_transpose(), -Z.center().slice(0, n, n + m)};
}


// Linearize ---------------------------------------------------------------------------------------

/// The range of the monomial a^e over [-1, 1]^p: [1, 1] for no exponent, [0, 1] for only even
/// ones, [-1, 1] otherwise.
std::array<double, 2> aux_range(const std::vector<int> &e) {
    const bool none = std::all_of(e.begin(), e.end(), [](int x) { return x == 0; });
    const bool even = std::all_of(e.begin(), e.end(), [](int x) { return x % 2 == 0; });
    return none ? std::array<double, 2>{1.0, 1.0}
                : (even ? std::array<double, 2>{0.0, 1.0} : std::array<double, 2>{-1.0, 1.0});
}

/// The linearized rows: J at 0 (m, p), f(0) (m) and the radius (m) of the box of the remainder
/// (Jint - J) [-1, 1]^p, for the rows -b + A mu(a) = 0.
struct Linearized {
    std::vector<double> J, f0, rad;
};

/// The Jacobian at 0, the value at 0 and the remainder radius of the constraint rows.
Linearized aux_linearized(const ConPolyZono &S) {
    const auto m = std::size_t(S.A().shape()[0]), q = std::size_t(S.A().shape()[1]);
    const auto p = std::size_t(S.ids().size());
    const std::vector<double> A = S.A().data(), b = S.b().data();
    const Exponents &EC = S.constraint_exponents();
    Linearized out{std::vector<double>(m * p, 0.0), std::vector<double>(m, 0.0),
                   std::vector<double>(m, 0.0)};
    for (std::size_t r = 0; r < m; ++r) {
        out.f0[r] = -b[r];
        std::vector<double> lo(p, 0.0), hi(p, 0.0);
        for (std::size_t t = 0; t < q; ++t) {
            const double a = A[r * q + t];
            out.f0[r] += aux_range(EC[t])[0] == 1.0 && aux_range(EC[t])[1] == 1.0 ? a : 0.0;
            for (std::size_t i = 0; i < p; ++i) {
                if (EC[t][i] == 0) {
                    continue;
                }
                // the derivative a EC_i a^(EC - e_i): its value at 0 and its range
                std::vector<int> d = EC[t];
                d[i] -= 1;
                const double k = a * EC[t][i];
                const std::array<double, 2> range = aux_range(d);
                out.J[r * p + i] += range[0] == 1.0 && range[1] == 1.0 ? k : 0.0;
                lo[i] += std::min(k * range[0], k * range[1]);
                hi[i] += std::max(k * range[0], k * range[1]);
            }
        }
        for (std::size_t i = 0; i < p; ++i) {
            out.rad[r] +=
                std::max(std::abs(lo[i] - out.J[r * p + i]), std::abs(hi[i] - out.J[r * p + i]));
        }
    }
    return out;
}

/// The constrained zonotope of the linearization: the linear generators on the factors, the
/// others free, the linearized rows with one more factor each for their remainder.
ConZonotope aux_linearize(const ConPolyZono &S) {
    const auto n = std::size_t(S.dim()), p = std::size_t(S.ids().size());
    const std::vector<double> G = S.generators().data();
    std::vector<double> c = S.c().data(), G1(p * n, 0.0), free;
    for (std::size_t j = 0; j < S.exponents().size(); ++j) {
        const std::vector<int> &e = S.exponents()[j];
        int degree = 0;
        for (int x : e) {
            degree += x;
        }
        const bool even = std::all_of(e.begin(), e.end(), [](int x) { return x % 2 == 0; });
        for (std::size_t i = 0; i < n; ++i) {
            const double g = G[j * n + i];
            if (degree == 0) {
                c[i] += g;
            } else if (degree == 1) {
                // the generator of the factor it is linear in
                G1[std::size_t(std::find(e.begin(), e.end(), 1) - e.begin()) * n + i] += g;
            } else if (even) {
                c[i] += 0.5 * g;
            }
        }
        if (degree > 1) {
            for (std::size_t i = 0; i < n; ++i) {
                free.push_back((even ? 0.5 : 1.0) * G[j * n + i]);
            }
        }
    }
    const Linearized L = aux_linearized(S);
    const std::size_t m = L.f0.size(), r = free.size() / n, cols = p + r + m;
    // the rows of the constrained zonotope: J on the factors, 0 on the free ones, rad on the new
    std::vector<double> Acz(m * cols, 0.0), bcz(m);
    for (std::size_t k = 0; k < m; ++k) {
        std::copy(L.J.begin() + std::ptrdiff_t(k * p), L.J.begin() + std::ptrdiff_t(k * p + p),
                  Acz.begin() + std::ptrdiff_t(k * cols));
        Acz[k * cols + p + r + k] = L.rad[k];
        bcz[k] = -L.f0[k];
    }
    std::vector<double> Gcz = G1;
    Gcz.insert(Gcz.end(), free.begin(), free.end());
    Gcz.resize(cols * n, 0.0);
    const Tensor &like = S.c();
    return {Tensor::like(like, c, {int64_t(n)}),
            Tensor::like(like, Gcz, {int64_t(cols), int64_t(n)}),
            Tensor::like(like, Acz, {int64_t(m), int64_t(cols)}),
            Tensor::like(like, bcz, {int64_t(m)})};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the method or the contraction of con_zonotope is unknown.
void aux_check_inputs(const std::string &method, const std::string &contraction) {
    priv_check_enclosure_methods(method, contraction);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope ConPolyZono::con_zonotope(const std::string &method,
                                      const std::string &contraction) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, contraction);
    }

    // 1. the factors on the domain that the constraints leave
    const ConPolyZono S = contraction == "none" ? *this : rescale(contraction);
    // 2. no constraint: the zonotope of the set
    if (S.A().shape()[0] == 0) {
        return ConZonotope(S.poly_part().zonotope());
    }
    // 3. the constraints enclosed by the method
    const ConZonotope cz = method == "extend"      ? aux_extend(S)
                           : method == "linearize" ? aux_linearize(S)
                                                   : aux_extend(S).intersect(aux_linearize(S));
    // 4. the independent generators join as a zonotope
    const Tensor &GI = S.independent_generators();
    return GI.shape()[0] == 0 ? cz : cz.plus(Zonotope(S.c().zeros_like(), GI));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
