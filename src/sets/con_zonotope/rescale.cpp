// rescale - the same constrained zonotope with every factor scaled to the range it takes
//
// The result has the center c + G m, the generators G diag(r) and the constraints A diag(r) x = b -
// A m for the middle m and the radius r of the ranges of the factors. Method "exact" finds the
// range of each factor by two linear programs; "iter" eliminates [A b] by Gauss-Jordan with full
// pivoting (the generators follow the columns) and then runs one pass of interval arithmetic over
// the constraints. A set without constraints is Error::special_error and an empty one
// Error::empty_set. Not a batch.
//
// Syntax:
//           cZres = cz.rescale();
//           cZres = cz.rescale(method);
//
// Inputs:
//           cz - constrained zonotope with constraints
//           method - how the ranges are found (optional):
//             "exact" (default)   two linear programs per factor
//             "iter"              elimination and interval arithmetic
//
// Outputs:
//           cZres - the same set whose factors in [-1, 1] take every value of the range
//
// Guarantee: exact
//
// See also: quad_map, compact
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@conZonotope/rescale.m
// CORA: contSet/@conZonotope/private/priv_ksi_optimizer.m
// CORA: contSet/@conZonotope/private/priv_ksi_iterative.m
// CORALean: ContSet/ConZonotope/Float/Operations/KsiIterativeFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/con_zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Elimination -------------------------------------------------------------------------------------

/// The constraints [A b] (p x (m+1), row-major) and the order of the generator columns.
struct Eliminated {
    std::vector<double> M;
    std::vector<int64_t> order;
};

/// Gauss-Jordan elimination of [A b] with the pivot of the largest row-normalized entry of the
/// remaining block; the columns are permuted with the pivots.
Eliminated aux_eliminate(const HostConZonotope &H, double eps) {
    const int64_t p = H.p, m = H.m, w = m + 1;
    Eliminated e;
    e.M.resize(std::size_t(p * w));
    double norm_inf = 0.0;
    for (int64_t i = 0; i < p; ++i) {
        double row = std::abs(H.b()[i]);
        for (int64_t j = 0; j < m; ++j) {
            e.M[i * w + j] = H.A()[i * m + j];
            row += std::abs(H.A()[i * m + j]);
        }
        e.M[i * w + m] = H.b()[i];
        norm_inf = std::max(norm_inf, row);
    }
    const double tol = double(std::max(p, w)) * eps * norm_inf;
    // the pivot is the entry of the largest share of its row in the block that is left
    e.order.resize(static_cast<std::size_t>(m));
    for (int64_t j = 0; j < m; ++j) {
        e.order[j] = j;
    }
    for (int64_t i = 0; i < p && i < m; ++i) {
        double best = 0.0;
        int64_t row_best = i, col_best = i;
        for (int64_t j = i; j < m; ++j) {
            for (int64_t r = i; r < p; ++r) {
                double sum = 0.0;
                for (int64_t k = i; k < m; ++k) {
                    sum += std::abs(e.M[r * w + k]);
                }
                const double v = sum == 0.0 ? 0.0 : std::abs(e.M[r * w + j]) / sum;
                if (v > best) {
                    best = v;
                    row_best = r;
                    col_best = j;
                }
            }
        }
        // no entry above the tolerance: nothing to pivot on
        if (best <= tol) {
            continue;
        }
        for (int64_t k = 0; k < w; ++k) {
            std::swap(e.M[i * w + k], e.M[row_best * w + k]);
        }
        for (int64_t r = 0; r < p; ++r) {
            std::swap(e.M[r * w + i], e.M[r * w + col_best]);
        }
        // pivot rows and columns are swapped into place
        std::swap(e.order[i], e.order[col_best]);
        // the pivot row, scaled to 1, leaves every other row without this column
        const double pivot = e.M[i * w + i];
        std::vector<double> scaled(static_cast<std::size_t>(w));
        for (int64_t k = i; k < w; ++k) {
            scaled[k] = e.M[i * w + k] / pivot;
        }
        for (int64_t r = 0; r < p; ++r) {
            const double factor = e.M[r * w + i];
            for (int64_t k = i; k < w; ++k) {
                e.M[r * w + k] -= factor * scaled[k];
            }
        }
        for (int64_t k = i; k < w; ++k) {
            e.M[i * w + k] = scaled[k];
        }
    }
    return e;
}

/// The ranges of the factors by one pass of interval arithmetic over the constraints:
/// factor j of row i lies in (b_i - sum_{k != j} a_ik [lo_k, hi_k]) / a_ij.
/// False if a range becomes empty.
bool aux_iterate(const std::vector<double> &M, int64_t p, int64_t m, std::vector<double> &lo,
                 std::vector<double> &hi) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const int64_t w = m + 1;
    // the ranges start unbounded; the factors start in the unit box
    std::vector<double> range_lo(std::size_t(m), -kInf), range_hi(std::size_t(m), kInf);
    lo.assign(std::size_t(m), -1.0);
    hi.assign(std::size_t(m), 1.0);
    for (int64_t i = 0; i < p; ++i) {
        for (int64_t j = 0; j < m; ++j) {
            const double a = M[i * w + j];
            if (a == 0.0) {
                continue;
            }
            double sum_lo = 0.0, sum_hi = 0.0;
            for (int64_t k = 0; k < m; ++k) {
                if (k == j) {
                    continue;
                }
                const double u = M[i * w + k] * lo[k], v = M[i * w + k] * hi[k];
                sum_lo += std::min(u, v);
                sum_hi += std::max(u, v);
            }
            const double u = (M[i * w + m] - sum_hi) / a, v = (M[i * w + m] - sum_lo) / a;
            range_lo[j] = std::max(range_lo[j], std::min(u, v));
            range_hi[j] = std::min(range_hi[j], std::max(u, v));
            lo[j] = std::max(lo[j], range_lo[j]);
            hi[j] = std::min(hi[j], range_hi[j]);
            // the ranges are intersected; empty means infeasible
            if (lo[j] > hi[j]) {
                return false;
            }
        }
    }
    return true;
}


// Steps -------------------------------------------------------------------------------------------

/// The set on which the rescaling runs: the generators as columns (possibly permuted), the
/// constraints, and the ranges of the factors.
struct Rescaling {
    Tensor G;
    Polytope F;
    std::vector<double> lo, hi;
};

/// The host form of the set; fails if it is empty.
HostConZonotope aux_nonempty_host(const ConZonotope &self) {
    HostConZonotope H = priv_host_con_zonotope(self);
    if (priv_is_empty(H)) {
        CORA_FAIL(Error::empty_set, std::string("the constrained zonotope is empty"));
    }
    return H;
}

/// The exact ranges of the factors, by a linear program per bound.
Rescaling aux_exact_ranges(const ConZonotope &self, const HostConZonotope &H) {
    Rescaling s{self.generators().matrix_transpose(), self.factor_polytope(), {}, {}};
    std::tie(s.lo, s.hi) = priv_factor_ranges(H);
    return s;
}

/// The ranges by elimination of the constraints and iteration of interval arithmetic, on the
/// permuted factors.
Rescaling aux_iterated_ranges(const ConZonotope &self, const HostConZonotope &H) {
    const Eliminated e = aux_eliminate(H, machine_eps(self.c().dtype()));
    const int64_t p = H.p, m = H.m, w = m + 1;
    std::vector<double> a(std::size_t(p * m)), rhs(static_cast<std::size_t>(p));
    for (int64_t i = 0; i < p; ++i) {
        for (int64_t j = 0; j < m; ++j) {
            a[i * m + j] = e.M[i * w + j];
        }
        rhs[i] = e.M[i * w + m];
    }
    // the eliminated rows on the permuted factors
    Rescaling s{
        self.generators().matrix_transpose().take(e.order, -1),
        Polytope::equalities(Tensor::like(self.A(), a, {p, m}), Tensor::like(self.b(), rhs, {p})),
        {},
        {}};
    if (!aux_iterate(e.M, p, m, s.lo, s.hi)) {
        CORA_FAIL(Error::empty_set, "the constrained zonotope is empty");
    }
    return s;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::rescale are wrong.
void aux_check_inputs(const std::string &method, const ConZonotope &self) {
    if (!(method == "exact" || method == "iter")) {
        CORA_FAIL(Error::wrong_value, "the method must be 'exact' or 'iter', got '" + method + "'");
    }
    if (!(self.c().ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("a linear program per factor; it supports a single set, not a "
                              "batch"));
    }
    if (!(self.A().numel() != 0)) {
        CORA_FAIL(Error::special_error, std::string("no constraints left!"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::rescale(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, *this);
    }

    // 1. the host form of the set
    const HostConZonotope H = aux_nonempty_host(*this);
    // 2. the ranges of the factors of a set whose generators and constraints may be permuted
    const Rescaling s =
        method == "exact" ? aux_exact_ranges(*this, H) : aux_iterated_ranges(*this, H);
    // 3. the ranges as an interval
    const Interval ranges(Tensor::like(c_, s.lo, {int64_t(s.lo.size())}),
                          Tensor::like(c_, s.hi, {int64_t(s.lo.size())}));
    // 4. its middle
    const Tensor middle = ranges.center();
    // 5. its radius reaches both ends, as in Interval::zonotope
    const Tensor radius = (ranges.sup() - middle).maximum(middle - ranges.inf());
    // 6. the factors x = middle + diag(radius) y in the generators and in the rows
    return {(c_.expand_dims(-1) + s.G.matmul(middle.expand_dims(-1))).squeeze(-1),
            s.G.multiply(radius.expand_dims(0)).matrix_transpose(),
            s.F.rescale_cols(middle, radius)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
