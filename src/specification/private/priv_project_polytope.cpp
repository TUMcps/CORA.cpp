// priv_project_polytope - the point of a polytope nearest to a point
//
// Syntax:
//           bool ok = priv_project_polytope(A, b, n, p, q);
//
// See also: priv_project_polytope.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: stands in for CORAquadprog with H = I and f = -p, as robustness asks it

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "specification/private/priv_project_polytope.h"

#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The least squares problem -----------------------------------------------------------------------

/// The least squares solution of B z = f for the columns cols of the (r, m) matrix E, by
/// Householder reflections; false if those columns are linearly dependent.
bool aux_least_squares(const std::vector<double> &E, std::size_t r, std::size_t m,
                       const std::vector<std::size_t> &cols, const std::vector<double> &f,
                       std::vector<double> &z) {
    const std::size_t k = cols.size();
    std::vector<double> B(r * k), g = f;
    for (std::size_t i = 0; i < r; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            B[i * k + j] = E[i * m + cols[j]];
        }
    }
    double scale = 0;
    for (const double v : B) {
        scale = std::max(scale, std::abs(v));
    }
    // reflect column j to zero below its diagonal
    for (std::size_t j = 0; j < k; ++j) {
        double norm = 0;
        for (std::size_t i = j; i < r; ++i) {
            norm += B[i * k + j] * B[i * k + j];
        }
        norm = std::sqrt(norm);
        if (norm <= numerics::kRankDrop * scale) {
            return false;
        }
        const double alpha = B[j * k + j] > 0 ? -norm : norm;
        std::vector<double> v(r, 0.0);
        for (std::size_t i = j; i < r; ++i) {
            v[i] = B[i * k + j];
        }
        v[j] -= alpha;
        double vv = 0;
        for (std::size_t i = j; i < r; ++i) {
            vv += v[i] * v[i];
        }
        if (vv == 0) {
            continue;
        }
        // apply I - 2 v v'/(v'v) to the remaining columns and to g
        for (std::size_t c = j; c < k; ++c) {
            double s = 0;
            for (std::size_t i = j; i < r; ++i) {
                s += v[i] * B[i * k + c];
            }
            for (std::size_t i = j; i < r; ++i) {
                B[i * k + c] -= 2 * s / vv * v[i];
            }
        }
        double s = 0;
        for (std::size_t i = j; i < r; ++i) {
            s += v[i] * g[i];
        }
        for (std::size_t i = j; i < r; ++i) {
            g[i] -= 2 * s / vv * v[i];
        }
    }
    // back substitution in the triangle
    z.assign(k, 0.0);
    for (std::size_t j = k; j-- > 0;) {
        double s = g[j];
        for (std::size_t c = j + 1; c < k; ++c) {
            s -= B[j * k + c] * z[c];
        }
        z[j] = s / B[j * k + j];
    }
    return true;
}


// The nonnegative least squares problem -----------------------------------------------------------

/// Lawson and Hanson's NNLS: u >= 0 minimizing |E u - f| for the (r, m) matrix E.
std::vector<double> aux_nnls(const std::vector<double> &E, std::size_t r, std::size_t m,
                             const std::vector<double> &f) {
    std::vector<double> u(m, 0.0);
    std::vector<char> passive(m, 0), excluded(m, 0);
    const double eps = machine_eps();
    for (std::size_t outer = 0; outer < 10 * m + 10; ++outer) {
        // the gradient of the free columns
        std::vector<double> res = f;
        for (std::size_t i = 0; i < r; ++i) {
            for (std::size_t j = 0; j < m; ++j) {
                res[i] -= E[i * m + j] * u[j];
            }
        }
        std::size_t best = m;
        double wbest = 1e3 * eps;
        for (std::size_t j = 0; j < m; ++j) {
            if (passive[j] || excluded[j]) {
                continue;
            }
            double w = 0;
            for (std::size_t i = 0; i < r; ++i) {
                w += E[i * m + j] * res[i];
            }
            if (w > wbest) {
                wbest = w, best = j;
            }
        }
        if (best == m) {
            break;
        }
        // the column joins the passive set, then the solution on that set is found
        passive[best] = 1;
        // solve on the passive columns, stepping back to the boundary while one turns negative
        bool dependent = false;
        while (true) {
            std::vector<std::size_t> cols;
            for (std::size_t j = 0; j < m; ++j) {
                if (passive[j]) {
                    cols.push_back(j);
                }
            }
            // the passive columns are solved; dependent ones are put aside
            std::vector<double> z;
            if (!aux_least_squares(E, r, m, cols, f, z)) {
                passive[best] = 0, excluded[best] = 1, dependent = true;
                break;
            }
            // the step to the boundary of the non-negative orthant
            double alpha = 1;
            for (std::size_t c = 0; c < cols.size(); ++c) {
                if (z[c] <= 0) {
                    alpha = std::min(alpha, u[cols[c]] / (u[cols[c]] - z[c]));
                }
            }
            for (std::size_t c = 0; c < cols.size(); ++c) {
                u[cols[c]] += alpha * (z[c] - u[cols[c]]);
            }
            if (alpha == 1) {
                break;
            }
            for (const std::size_t j : cols) {
                if (u[j] <= 1e3 * eps) {
                    u[j] = 0, passive[j] = 0;
                }
            }
        }
        if (!dependent) {
            std::fill(excluded.begin(), excluded.end(), 0);
        }
    }
    return u;
}


// The least distance system ----------------------------------------------------------------------

/// The system E = [G'; h'], f = (0, ..., 0, 1) of the least distance problem for the rows G z >= h
/// of the shift z = y - x (G = -A, h = A p - b): the matrix E as (n + 1, m) row-major, the
/// vector f, and whether p satisfies every row (every h is at most 0).
struct LeastDistance {
    std::vector<double> E, f;
    bool inside = true;
};

LeastDistance aux_least_distance(const std::vector<double> &A, const std::vector<double> &b,
                                 std::size_t n, const std::vector<double> &p) {
    const std::size_t m = b.size();
    LeastDistance sys{std::vector<double>((n + 1) * m), std::vector<double>(n + 1, 0.0), true};
    sys.f[n] = 1;
    for (std::size_t i = 0; i < m; ++i) {
        double h = -b[i];
        for (std::size_t j = 0; j < n; ++j) {
            sys.E[j * m + i] = -A[i * n + j];
            h += A[i * n + j] * p[j];
        }
        sys.E[n * m + i] = h;
        sys.inside = sys.inside && h <= 0;
    }
    return sys;
}

/// The residual r = E u - f of the NNLS problem, for the (n + 1, m) matrix E.
std::vector<double> aux_residual(const std::vector<double> &E, const std::vector<double> &f,
                                 const std::vector<double> &u, std::size_t n) {
    const std::size_t m = u.size();
    std::vector<double> res(n + 1);
    for (std::size_t i = 0; i <= n; ++i) {
        res[i] = -f[i];
        for (std::size_t j = 0; j < m; ++j) {
            res[i] += E[i * m + j] * u[j];
        }
    }
    return res;
}

/// The nearest point q = p - r[0..n) / r[n] from the residual r of the NNLS problem.
void aux_shift(const std::vector<double> &p, const std::vector<double> &res,
               std::vector<double> &q) {
    const std::size_t n = p.size();
    for (std::size_t j = 0; j < n; ++j) {
        q[j] = p[j] - res[j] / res[n];
    }
}

/// The Euclidean norm of a vector.
double aux_norm(const std::vector<double> &v) {
    double norm = 0;
    for (const double x : v) {
        norm += x * x;
    }
    return std::sqrt(norm);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The point q of the polytope A x <= b nearest to p, by the least distance problem of Lawson and
/// Hanson: min |y| s.t. -A y >= A p - b, y = x - p. False if the polytope has no such point.
bool priv_project_polytope(const std::vector<double> &A, const std::vector<double> &b,
                           std::size_t n, const std::vector<double> &p, std::vector<double> &q) {
    // 1. the nearest point starts at p
    q = p;
    // 2. the rows G z >= h of the shift, as the system E = [G'; h'], f = (0, ..., 0, 1)
    const LeastDistance sys = aux_least_distance(A, b, n, p);
    // 3. p is its own nearest point where it satisfies every row
    if (sys.inside) {
        return true;
    }
    // 4. the nonnegative least squares solution u
    const std::vector<double> u = aux_nnls(sys.E, n + 1, b.size(), sys.f);
    // 5. the residual r = E u - f
    const std::vector<double> res = aux_residual(sys.E, sys.f, u, n);
    // 6. no nearest point where the residual vanishes
    if (aux_norm(res) <= 1e3 * machine_eps() || res[n] == 0) {
        return false;
    }
    // 7. the shift -r[0..n) / r[n] gives the nearest point
    aux_shift(p, res, q);
    // 8. a nearest point was found
    return true;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
