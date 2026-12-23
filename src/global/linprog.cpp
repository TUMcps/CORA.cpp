// linprog - a dense linear program solver (two-phase simplex)
//
// The program is brought to  min c'y, M y = r, y >= 0  by shifting bounded variables, splitting
// free ones and adding slacks; phase 1 minimizes the artificial variables of a full tableau,
// phase 2 the cost. Dantzig's rule pivots until a run of degenerate pivots, then Bland's rule
// pivots, which cannot cycle. Raises Error::wrong_value if the program has no variable or a lower
// bound exceeds its upper bound, and Error::special_error if a phase needs more than 200000 pivots.
//
// Syntax:
//           LinProgResult r = linprog(lp);
//           std::vector<LinProgResult> rs = linprog_costs(lp, {f1, f2});
//           LinProg scaled = linprog_scale_rows(lp);
//           LinProg scaled = linprog_scale_rows(lp, keep);
//
// Inputs:
//           lp - the program: cost, inequality and equality constraints, bounds
//           costs - the costs (n) to minimize over the constraints of lp, one vector per result
//           keep - rows with the largest coefficient in [1 / keep, keep] stay; default: 1
//
// Outputs:
//           r - status (optimal, infeasible, unbounded), the minimizer x (n), the value fval and
//             the multipliers dual_ineq and dual_eq of the constraints; x, fval and the multipliers
//             are only set if the status is optimal
//           rs - one such result per cost
//           scaled - the program with every row of the constraints multiplied by a power of two
//
// See also: contDynamics/linear_sys/private/priv_verify_ra_zonotope.cpp

// Authors:       Claude Sonnet 5.5
// Written:       30-September-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: global/functions/matlab/converter/CORAlinprog.m
// CORA.cpp: coracpp/global/linprog

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "global/priv_linprog.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The change of the answers that a test sets (priv_tamper_linprog), usually none.
std::function<void(const LinProg &, LinProgResult &)> aux_tamper;
constexpr int kMaxPivots = 200000;

/// How one original variable is written with nonnegative ones: x = offset + s1 y[c1] + s2 y[c2].
struct VarMap {
    double offset = 0;
    int c1 = -1, c2 = -1;
    double s1 = 0, s2 = 0;
};

/// The standard form rows M y = r with the basis column of each row.
struct Standard {
    int m = 0, N = 0;
    std::vector<double> M; // (m, N) row-major
    std::vector<double> r;
    std::vector<int> basis;    // slack column with +1 of the row, or -1
    std::vector<char> flipped; // the row was multiplied by -1 (its right-hand side was negative)
};


// Simplex -----------------------------------------------------------------------------------------

/// Pivots the tableau T (rows of width W) on entry (row, col). The tableaus are sparse (slacks,
/// bound rows): only the nonzero entries of the pivot row are updated, as runs of columns.
void aux_pivot(std::vector<double> &T, int m, int W, int row, int col) {
    double *prow = &T[std::size_t(row) * W];
    const double p = prow[col];
    // the runs [first, last) of nonzero entries of the pivot row (buffer kept per thread)
    thread_local std::vector<std::pair<int, int>> runs;
    runs.clear();
    for (int j = 0; j < W; ++j) {
        prow[j] /= p;
        if (prow[j] == 0) {
            continue;
        }
        if (!runs.empty() && runs.back().second == j) {
            ++runs.back().second;
        } else {
            runs.emplace_back(j, j + 1);
        }
    }
    // every row with an entry in the column loses its multiple of the (nonzero) pivot row
    const double *__restrict pr = prow;
    for (int i = 0; i < m; ++i) {
        if (i == row) {
            continue;
        }
        double *__restrict irow = &T[std::size_t(i) * W];
        const double f = irow[col];
        if (f == 0) {
            continue;
        }
        for (const auto &[first, last] : runs) {
            for (int j = first; j < last; ++j) {
                irow[j] -= f * pr[j];
            }
        }
        irow[col] = 0;
    }
}

/// Simplex pivots on the tableau for the cost `cost` over the columns allowed to enter; the
/// return value is 0 (optimal), 1 (unbounded) or 2 (pivot limit).
int aux_simplex(std::vector<double> &T, std::vector<int> &basis, int m, int W,
                const std::vector<double> &cost, const std::vector<char> &allowed) {
    const int N = W - 1;
    int stall = 0;
    std::vector<double> red(N);
    for (int iter = 0; iter < kMaxPivots; ++iter) {
        // Reduced costs r_j = c_j - c_B' T[:, j]; entering column by Dantzig or Bland.
        const bool bland = stall > 100;
        int enter = -1;
        double best = -numerics::kSimplexOptimal;
        // Row by row, in the order of the rows; basic variables of cost 0 subtract nothing.
        red = cost;
        for (int i = 0; i < m; ++i) {
            const double cb = cost[basis[i]];
            if (cb == 0) {
                continue;
            }
            const double *irow = &T[std::size_t(i) * W];
            for (int j = 0; j < N; ++j) {
                red[j] -= cb * irow[j];
            }
        }
        for (int j = 0; j < N; ++j) {
            if (!allowed[j]) {
                continue;
            }
            const double r = red[j];
            if (bland ? r < -numerics::kSimplexOptimal : r < best) {
                best = r;
                enter = j;
                if (bland) {
                    break;
                }
            }
        }
        if (enter < 0) {
            return 0;
        }
        // Ratio test; ties go to the larger pivot (Bland: the lowest basis index).
        int leave = -1;
        double min_ratio = kInf;
        for (int i = 0; i < m; ++i) {
            const double a = T[std::size_t(i) * W + enter];
            if (a <= numerics::kSimplexPivot) {
                continue;
            }
            const double ratio = std::max(T[std::size_t(i) * W + N], 0.0) / a;
            if (leave < 0 || ratio < min_ratio - numerics::kSimplexTie * (1 + min_ratio)) {
                min_ratio = ratio;
                leave = i;
            } else if (ratio <= min_ratio + numerics::kSimplexTie * (1 + min_ratio) &&
                       (bland ? basis[i] < basis[leave] : a > T[std::size_t(leave) * W + enter])) {
                min_ratio = std::min(ratio, min_ratio);
                leave = i;
            }
        }
        if (leave < 0) {
            return 1;
        }
        stall = min_ratio < numerics::kSimplexTie ? stall + 1 : 0;
        aux_pivot(T, m, W, leave, enter);
        basis[leave] = enter;
    }
    // no pivot ended the loop within the iteration limit: status 2
    return 2;
}


// Standard form -----------------------------------------------------------------------------------

/// The standard form of lp and the map of each original variable.
Standard aux_standard_form(const LinProg &lp, std::vector<VarMap> &map) {
    const int n = lp.n;
    const int m_ineq = lp.Aineq.empty() ? 0 : static_cast<int>(lp.bineq.size());
    const int m_eq = lp.Aeq.empty() ? 0 : static_cast<int>(lp.beq.size());
    Standard s;
    map.assign(n, VarMap{});
    int cols = 0;
    std::vector<std::pair<int, double>> bound_rows; // (column, upper bound of the shifted y)
    for (int j = 0; j < n; ++j) {
        const double lo = lp.lb.empty() ? -kInf : lp.lb[j];
        const double hi = lp.ub.empty() ? kInf : lp.ub[j];
        if (lo > hi) {
            CORA_FAIL(Error::wrong_value, "a lower bound exceeds its upper bound");
        }
        if (std::isfinite(lo)) {
            map[j] = {lo, cols, -1, 1.0, 0.0};
            if (std::isfinite(hi)) {
                bound_rows.emplace_back(cols, hi - lo);
            }
            ++cols;
        } else if (std::isfinite(hi)) {
            map[j] = {hi, cols++, -1, -1.0, 0.0};
        } else {
            map[j] = {0.0, cols, cols + 1, 1.0, -1.0};
            cols += 2;
        }
    }
    const int n_var = cols;
    s.m = m_ineq + m_eq + static_cast<int>(bound_rows.size());
    // One slack per inequality and per bound row.
    s.N = n_var + m_ineq + static_cast<int>(bound_rows.size());
    s.M.assign(std::size_t(s.m) * s.N, 0.0);
    s.r.assign(s.m, 0.0);
    s.basis.assign(s.m, -1);
    s.flipped.assign(std::size_t(s.m), 0);
    auto fill_row = [&](int row, const double *a, double rhs) {
        for (int j = 0; j < n; ++j) {
            if (map[j].c1 >= 0) {
                s.M[std::size_t(row) * s.N + map[j].c1] += a[j] * map[j].s1;
            }
            if (map[j].c2 >= 0) {
                s.M[std::size_t(row) * s.N + map[j].c2] += a[j] * map[j].s2;
            }
            rhs -= a[j] * map[j].offset;
        }
        s.r[row] = rhs;
    };
    // The rows: inequalities with a slack, equalities, then the upper bounds of shifted variables.
    int row = 0;
    for (int i = 0; i < m_ineq; ++i, ++row) {
        fill_row(row, &lp.Aineq[std::size_t(i) * n], lp.bineq[i]);
        s.M[std::size_t(row) * s.N + n_var + i] = 1.0;
    }
    for (int i = 0; i < m_eq; ++i, ++row) {
        fill_row(row, &lp.Aeq[std::size_t(i) * n], lp.beq[i]);
    }
    for (std::size_t b = 0; b < bound_rows.size(); ++b, ++row) {
        s.M[std::size_t(row) * s.N + bound_rows[b].first] = 1.0;
        s.M[std::size_t(row) * s.N + n_var + m_ineq + b] = 1.0;
        s.r[row] = bound_rows[b].second;
    }
    // A row with a nonnegative right-hand side and its own slack starts with that slack basic.
    for (int i = 0; i < s.m; ++i) {
        if (s.r[i] < 0) {
            for (int j = 0; j < s.N; ++j) {
                s.M[std::size_t(i) * s.N + j] *= -1;
            }
            s.r[i] *= -1;
            s.flipped[std::size_t(i)] = 1;
        }
        for (int j = n_var; j < s.N; ++j) {
            if (s.M[std::size_t(i) * s.N + j] == 1.0) {
                bool unique = true;
                for (int k = 0; k < s.m; ++k) {
                    if (k != i && s.M[std::size_t(k) * s.N + j] != 0) {
                        unique = false;
                    }
                }
                if (unique) {
                    s.basis[i] = j;
                }
            }
        }
    }
    return s;
}

} // namespace


namespace {
// The phases --------------------------------------------------------------------------------------

// The program up to the end of phase 1: it does not depend on the cost.
struct Prepared {
    std::vector<VarMap> map;
    Standard s;
    int n_art = 0, W = 0;
    std::vector<double> T;
    std::vector<int> basis, start; ///< start: the unit column of each row, where B^-1 sits
    bool feasible = false;
};

/// The standard form and the tableau after phase 1 (the cost f is not used).
Prepared aux_prepare(const LinProg &lp) {
    Prepared P;
    P.s = aux_standard_form(lp, P.map);
    const Standard &s = P.s;
    // Tableau with one artificial column per row that has no basic slack, then the rhs.
    for (int i = 0; i < s.m; ++i) {
        P.n_art += s.basis[i] < 0;
    }
    const int W = P.W = s.N + P.n_art + 1;
    P.T.assign(std::size_t(std::max(s.m, 1)) * W, 0.0);
    std::vector<double> &T = P.T;
    P.basis.assign(s.m, 0);
    P.start.assign(s.m, 0);
    std::vector<int> &basis = P.basis;
    std::vector<double> phase1(s.N + P.n_art, 0.0);
    int art = s.N;
    // each row: the standard form and rhs, then its basic column (the slack, else an artificial)
    for (int i = 0; i < s.m; ++i) {
        for (int j = 0; j < s.N; ++j) {
            T[std::size_t(i) * W + j] = s.M[std::size_t(i) * s.N + j];
        }
        T[std::size_t(i) * W + W - 1] = s.r[i];
        if (s.basis[i] >= 0) {
            basis[i] = s.basis[i];
            P.start[i] = s.basis[i];
        } else {
            T[std::size_t(i) * W + art] = 1.0;
            phase1[art] = 1.0;
            P.start[i] = art;
            basis[i] = art++;
        }
    }
    // Phase 1 (the basis columns are unit columns already): drive the artificials to zero.
    if (P.n_art > 0) {
        std::vector<char> all(s.N + P.n_art, 1);
        if (aux_simplex(T, basis, s.m, W, phase1, all) == 2) {
            CORA_FAIL(Error::special_error, "the simplex method did not finish (phase 1)");
        }
        double infeasibility = 0, scale = 1;
        for (int i = 0; i < s.m; ++i) {
            if (basis[i] >= s.N) {
                infeasibility += std::abs(T[std::size_t(i) * W + W - 1]);
            }
            scale = std::max(scale, std::abs(s.r[i]));
        }
        if (infeasibility > numerics::kSimplexFeasible * scale) {
            return P;
        }
        // Basic artificials at zero leave if a real column replaces them, else the row is dropped.
        for (int i = 0; i < s.m; ++i) {
            if (basis[i] < s.N) {
                continue;
            }
            for (int j = 0; j < s.N; ++j) {
                if (std::abs(T[std::size_t(i) * W + j]) > numerics::kSimplexDrive) {
                    aux_pivot(T, s.m, W, i, j);
                    basis[i] = j;
                    break;
                }
            }
        }
    }
    P.feasible = true;
    return P;
}

/// Phase 2 for the cost f on a copy of the prepared tableau.
LinProgResult aux_optimize(const LinProg &lp, const Prepared &P, const std::vector<double> &f) {
    LinProgResult result;
    const Standard &s = P.s;
    const int W = P.W, n_art = P.n_art;
    std::vector<double> T = P.T;
    std::vector<int> basis = P.basis;
    // the cost of the standard form
    std::vector<double> cost(s.N + n_art, 0.0);
    for (int j = 0; j < lp.n; ++j) {
        const double fj = f.empty() ? 0.0 : f[j];
        if (P.map[j].c1 >= 0) {
            cost[P.map[j].c1] += fj * P.map[j].s1;
        }
        if (P.map[j].c2 >= 0) {
            cost[P.map[j].c2] += fj * P.map[j].s2;
        }
    }
    // Phase 2: the cost over the real columns only.
    std::vector<char> real(s.N + n_art, 0);
    std::fill(real.begin(), real.begin() + s.N, 1);
    const int status = aux_simplex(T, basis, s.m, W, cost, real);
    if (status == 2) {
        CORA_FAIL(Error::special_error, "the simplex method did not finish (phase 2)");
    }
    if (status == 1) {
        result.status = LinProgResult::Status::unbounded;
        return result;
    }

    // Back to the original variables.
    std::vector<double> y(s.N + n_art, 0.0);
    for (int i = 0; i < s.m; ++i) {
        y[basis[i]] = std::max(T[std::size_t(i) * W + W - 1], 0.0);
    }
    result.x.assign(lp.n, 0.0);
    result.fval = 0;
    for (int j = 0; j < lp.n; ++j) {
        double v = P.map[j].offset;
        if (P.map[j].c1 >= 0) {
            v += P.map[j].s1 * y[P.map[j].c1];
        }
        if (P.map[j].c2 >= 0) {
            v += P.map[j].s2 * y[P.map[j].c2];
        }
        result.x[j] = v;
        if (!f.empty()) {
            result.fval += f[j] * v;
        }
    }
    // A row's multiplier is -pi (+pi if flipped), pi = c_B' B^-1 read at the starting unit column.
    const int m_ineq = lp.Aineq.empty() ? 0 : static_cast<int>(lp.bineq.size());
    const int m_eq = lp.Aeq.empty() ? 0 : static_cast<int>(lp.beq.size());
    for (int k = 0; k < m_ineq + m_eq; ++k) {
        double pi = 0.0;
        for (int i = 0; i < s.m; ++i) {
            pi += cost[basis[i]] * T[std::size_t(i) * W + P.start[k]];
        }
        const double lambda = s.flipped[std::size_t(k)] ? pi : -pi;
        (k < m_ineq ? result.dual_ineq : result.dual_eq).push_back(lambda);
    }
    result.status = LinProgResult::Status::optimal;
    return result;
}


// Scaling of the rows -----------------------------------------------------------------------------

/// The rows of A x <= b (A row-major with n columns) whose largest coefficient is outside
/// [1 / keep, keep], multiplied by powers of two, exactly.
void aux_scale_rows(std::vector<double> &A, std::vector<double> &b, std::size_t n, double keep) {
    for (std::size_t i = 0; i < b.size(); ++i) {
        double coefficient = 0, largest = std::abs(b[i]), smallest = kInf;
        const auto count = [&](double x) {
            largest = std::max(largest, std::abs(x));
            smallest = x != 0 ? std::min(smallest, std::abs(x)) : smallest;
        };
        count(b[i]);
        for (std::size_t j = 0; j < n; ++j) {
            coefficient = std::max(coefficient, std::abs(A[i * n + j]));
            count(A[i * n + j]);
        }
        if (!(coefficient > 0) || !std::isfinite(largest) ||
            (coefficient >= 1.0 / keep && coefficient <= keep)) {
            continue;
        }
        // up: the largest value stays finite; down: the smallest one stays a normal number
        const int wanted = -std::ilogb(coefficient);
        const int e = wanted > 0 ? std::min(wanted, 1023 - std::ilogb(largest))
                                 : std::max(wanted, std::min(0, -1022 - std::ilogb(smallest)));
        b[i] = std::ldexp(b[i], e);
        for (std::size_t j = 0; j < n; ++j) {
            A[i * n + j] = std::ldexp(A[i * n + j], e);
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Linear programs ---------------------------------------------------------------------------------

LinProgResult linprog(const LinProg &lp) {
    // 1. the messages of linprog_costs name this call
    const detail::NamedCall call("linprog");
    // 2. the program with its own cost
    return linprog_costs(lp, {lp.f}).front();
}

std::vector<LinProgResult> linprog_costs(const LinProg &lp,
                                         const std::vector<std::vector<double>> &costs) {
    // 1. the program has a variable
    if (lp.n <= 0) {
        CORA_FAIL(Error::wrong_value, "the program needs at least one variable");
    }
    // 2. the constraints prepared once for all costs
    const Prepared P = aux_prepare(lp);
    // 3. one result per cost
    std::vector<LinProgResult> out;
    // 4. its size
    out.reserve(costs.size());
    // 5. each cost is solved on the prepared constraints
    for (const std::vector<double> &f : costs) {
        out.push_back(P.feasible ? aux_optimize(lp, P, f) : LinProgResult{});
        if (aux_tamper) {
            aux_tamper(lp, out.back());
        }
    }
    // 6. result
    return out;
}

void detail::priv_tamper_linprog(std::function<void(const LinProg &, LinProgResult &)> tamper) {
    // 1. the change of the answers, none to end it
    aux_tamper = std::move(tamper);
}

LinProg linprog_scale_rows(LinProg lp, double keep) {
    // 1. the number of columns
    const std::size_t n = std::size_t(lp.n);
    // 2. the inequalities: a positive factor keeps their direction
    aux_scale_rows(lp.Aineq, lp.bineq, n, keep);
    // 3. the equalities
    aux_scale_rows(lp.Aeq, lp.beq, n, keep);
    // 4. the program with the same cost and bounds
    return lp;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
