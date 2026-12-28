// rand_point - random points of a constrained polynomial zonotope
//
// The factors a in [-1, 1]^p must satisfy the constraints h(a) = sum_j A(:, j) a^EC_j - b = 0. Of
// the type "standard" a uniform factor vector is moved onto the constraints by Gauss-Newton steps
// of least norm, clipped to the box, and the independent factors are uniform. Of the type "extreme"
// the dependent part is minimized along a random direction d by projected gradient steps on the
// constraints, from a uniform point, and the independent part is the vertex of its zonotope that is
// least along d. A start that does not reach the constraints is replaced by another one; after 10 N
// of them the points found are returned, fewer than N, or none for a set that seems to be empty.
// Every point satisfies the constraints up to 1e-10 relative to them.
//
// Syntax:
//           P = cPZ.rand_point(N);
//           P = cPZ.rand_point(N, type);
//           P = cPZ.rand_point(N, type, rng);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           N - the number of points
//           type - "standard" (default) or "extreme"; "all" is not supported
//           rng - the random generator; default: a fresh Rng(kSeed)
//
// Outputs:
//           P - the points (N, n), one per row, fewer rows if no more were found
//
// See also: cont_set.h, PolyZonotope::rand_point

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Factors = std::vector<double>;


// Constraints -------------------------------------------------------------------------------------

/// The monomials a^E_j of the rows of E and their derivatives by each factor.
struct Monomials {
    Factors value;              ///< per monomial
    std::vector<Factors> slope; ///< per monomial, per factor
};

Monomials aux_monomials(const Exponents &E, const Factors &a) {
    const std::size_t p = a.size();
    Monomials m{Factors(E.size(), 1.0), std::vector<Factors>(E.size(), Factors(p, 0.0))};
    for (std::size_t j = 0; j < E.size(); ++j) {
        for (std::size_t k = 0; k < p; ++k) {
            m.value[j] *= std::pow(a[k], E[j][k]);
        }
        for (std::size_t k = 0; k < p; ++k) {
            if (E[j][k] == 0) {
                continue;
            }
            double d = E[j][k] * std::pow(a[k], E[j][k] - 1);
            for (std::size_t l = 0; l < p; ++l) {
                d *= l == k ? 1.0 : std::pow(a[l], E[j][l]);
            }
            m.slope[j][k] = d;
        }
    }
    return m;
}


// Solving -----------------------------------------------------------------------------------------

/// The solution x of M x = y for a small symmetric positive definite M (n x n, row-major).
Factors aux_solve(Factors M, Factors y) {
    const std::size_t n = y.size();
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t r = i + 1; r < n; ++r) {
            const double f = M[r * n + i] / M[i * n + i];
            for (std::size_t c = i; c < n; ++c) {
                M[r * n + c] -= f * M[i * n + c];
            }
            y[r] -= f * y[i];
        }
    }
    for (std::size_t i = n; i-- > 0;) {
        for (std::size_t c = i + 1; c < n; ++c) {
            y[i] -= M[i * n + c] * y[c];
        }
        y[i] /= M[i * n + i];
    }
    return y;
}

/// The constraints of the set on the host.
struct Constraints {
    Exponents E;
    Factors A, b; ///< A (m, q) row-major
    double tol = 0;

    Factors value(const Monomials &mono) const {
        const std::size_t m = b.size(), q = E.size();
        Factors h(m, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < q; ++j) {
                h[i] += A[i * q + j] * mono.value[j];
            }
            h[i] -= b[i];
        }
        return h;
    }

    /// The Jacobian (m, p) row-major.
    Factors jacobian(const Monomials &mono, std::size_t p) const {
        const std::size_t m = b.size(), q = E.size();
        Factors J(m * p, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < q; ++j) {
                for (std::size_t k = 0; k < p; ++k) {
                    J[i * p + k] += A[i * q + j] * mono.slope[j][k];
                }
            }
        }
        return J;
    }

    bool holds(const Factors &h) const {
        return std::all_of(h.begin(), h.end(), [&](double v) { return std::abs(v) <= tol; });
    }
};

/// w with J J' w = v (m), regularized a little for dependent constraints.
Factors aux_normal(const Factors &J, const Factors &v, std::size_t p) {
    const std::size_t m = v.size();
    Factors M(m * m, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            for (std::size_t k = 0; k < p; ++k) {
                M[i * m + j] += J[i * p + k] * J[j * p + k];
            }
        }
        M[i * m + i] += numerics::kRangeEigenvalue;
    }
    return aux_solve(std::move(M), v);
}

/// a moved onto the constraints by Gauss-Newton steps of least norm within the box; whether it is.
bool aux_restore(const Constraints &c, Factors &a) {
    const std::size_t p = a.size();
    for (int i = 0; i < 100; ++i) {
        const Monomials mono = aux_monomials(c.E, a);
        const Factors h = c.value(mono);
        if (c.holds(h)) {
            return true;
        }
        const Factors J = c.jacobian(mono, p), w = aux_normal(J, h, p);
        for (std::size_t k = 0; k < p; ++k) {
            double step = 0;
            for (std::size_t r = 0; r < h.size(); ++r) {
                step += J[r * p + k] * w[r];
            }
            a[k] = std::clamp(a[k] - step, -1.0, 1.0);
        }
    }
    return false;
}


// The Points --------------------------------------------------------------------------------------

/// The value g' a^E and the gradient of the objective.
double aux_objective(const Exponents &E, const Factors &g, const Factors &a, Factors *gradient) {
    const Monomials mono = aux_monomials(E, a);
    double v = 0;
    for (std::size_t j = 0; j < g.size(); ++j) {
        v += g[j] * mono.value[j];
    }
    if (gradient != nullptr) {
        gradient->assign(a.size(), 0.0);
        for (std::size_t j = 0; j < g.size(); ++j) {
            for (std::size_t k = 0; k < a.size(); ++k) {
                (*gradient)[k] += g[j] * mono.slope[j][k];
            }
        }
    }
    return v;
}

/// The gradient without its part across the constraints and out of the box.
Factors aux_tangent(const Constraints &c, const Factors &a, Factors g) {
    const std::size_t p = a.size(), m = c.b.size();
    Factors J = c.jacobian(aux_monomials(c.E, a), p);
    // the factors held by their bound do not move
    for (std::size_t k = 0; k < p; ++k) {
        if ((a[k] >= 1.0 && g[k] < 0) || (a[k] <= -1.0 && g[k] > 0)) {
            g[k] = 0;
            for (std::size_t i = 0; i < m; ++i) {
                J[i * p + k] = 0;
            }
        }
    }
    Factors Jg(m, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t k = 0; k < p; ++k) {
            Jg[i] += J[i * p + k] * g[k];
        }
    }
    const Factors w = aux_normal(J, Jg, p);
    for (std::size_t k = 0; k < p; ++k) {
        for (std::size_t i = 0; i < m; ++i) {
            g[k] -= J[i * p + k] * w[i];
        }
    }
    return g;
}

/// The feasible a that makes g' a^E small, from a feasible one.
void aux_descend(const Constraints &c, const Exponents &E, const Factors &g, Factors &a) {
    double step = 0.5;
    Factors gradient;
    for (int i = 0; i < 300 && step > numerics::kZeroWidth; ++i) {
        const double v = aux_objective(E, g, a, &gradient);
        const Factors d = aux_tangent(c, a, gradient);
        Factors next = a;
        for (std::size_t k = 0; k < a.size(); ++k) {
            next[k] = std::clamp(a[k] - step * d[k], -1.0, 1.0);
        }
        if (aux_restore(c, next) &&
            aux_objective(E, g, next, nullptr) < v - numerics::kHorizonEnd) {
            a = std::move(next);
            step *= 2;
        } else {
            step /= 2;
        }
    }
}

/// The set on the host and what one point of it needs.
struct Points {
    Constraints c;
    Exponents E;
    Factors center, G, GI; ///< G (h, n), GI (q, n) row-major
    std::size_t n = 0, p = 0;

    /// The point at the dependent factors a and the independent ones beta.
    Factors at(const Factors &a, const Factors &beta) const {
        const Monomials mono = aux_monomials(E, a);
        Factors x = center;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < E.size(); ++j) {
                x[i] += G[j * n + i] * mono.value[j];
            }
            for (std::size_t j = 0; j < beta.size(); ++j) {
                x[i] += GI[j * n + i] * beta[j];
            }
        }
        return x;
    }
};

/// One point of the type from a random start; empty if the start reaches no feasible factors.
Factors aux_point(const Points &s, bool extreme, Rng &rng) {
    Factors a(s.p);
    rng.uniform(a.data(), a.size(), -1.0, 1.0);
    if (!aux_restore(s.c, a)) {
        return {};
    }
    const std::size_t q = s.n == 0 ? 0 : s.GI.size() / s.n;
    Factors beta(q);
    if (!extreme) {
        rng.uniform(beta.data(), q, -1.0, 1.0);
        return s.at(a, beta);
    }
    // the least of the direction d: over the dependent factors, then over the independent ones
    Factors d(s.n);
    rng.uniform(d.data(), s.n, -1.0, 1.0);
    Factors g(s.E.size(), 0.0);
    for (std::size_t j = 0; j < g.size(); ++j) {
        for (std::size_t i = 0; i < s.n; ++i) {
            g[j] += d[i] * s.G[j * s.n + i];
        }
    }
    aux_descend(s.c, s.E, g, a);
    for (std::size_t j = 0; j < q; ++j) {
        double along = 0;
        for (std::size_t i = 0; i < s.n; ++i) {
            along += d[i] * s.GI[j * s.n + i];
        }
        beta[j] = along > 0 ? -1.0 : 1.0;
    }
    return s.at(a, beta);
}

/// Up to N points of the type, at most 10 N starts.
Tensor aux_points(const ConPolyZono &S, int64_t N, bool extreme, Rng &rng) {
    Points s{{S.constraint_exponents(), S.A().data(), S.b().data(), 0.0},
             S.exponents(),
             S.c().data(),
             S.generators().data(),
             S.independent_generators().data(),
             std::size_t(S.dim()),
             S.ids().size()};
    double scale = 1.0;
    for (const double v : s.c.A) {
        scale = std::max(scale, std::abs(v));
    }
    for (const double v : s.c.b) {
        scale = std::max(scale, std::abs(v));
    }
    s.c.tol = numerics::kNewtonStep * scale;
    // up to 10 N starts, the points of the feasible ones kept
    Factors out;
    int64_t found = 0;
    for (int64_t i = 0; i < 10 * N && found < N; ++i) {
        const Factors x = aux_point(s, extreme, rng);
        if (!x.empty()) {
            out.insert(out.end(), x.begin(), x.end());
            ++found;
        }
    }
    return Tensor::like(S.c(), out, {found, S.dim()});
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ConPolyZono::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. points of the interior of the factor box, moved onto the constraints
    return aux_points(*this, num_samples, false, rng);
}

Tensor ConPolyZono::rand_point_type_impl(int64_t num_samples, const std::string &type,
                                         Rng &rng) const {
    // 1. "extreme" is the only other type
    if (type != "extreme") {
        return ContSet::rand_point_type_impl(num_samples, type, rng);
    }
    // 2. points that minimize random directions
    return aux_points(*this, num_samples, true, rng);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
