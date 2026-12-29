// priv_milinprog_relax - the relaxation of one node: propagation, reduction, linear program
//
// Bounds are propagated along the rows (integer bounds rounded inward) until none moves. Fixed
// variables and rows that the bounds already meet are removed before linprog solves the rest, with
// its rows scaled. Where linprog finds no point, the least total violation of the rows decides: a
// positive one proves "infeasible", a solve that fails leaves the node "failed".
//
// Syntax:
//           std::vector<MilpRow> rows = priv_milinprog_rows(lp);
//           MilpRelaxation r = priv_milinprog_relax(rows, f, lb, ub, integer, programs);
//
// See also: priv_milinprog.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA calls the intlinprog of MATLAB
// CORA.cpp: coracpp/global/milinprog

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/tensor/tolerance.h"
#include "global/priv_milinprog.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <utility>
#include <vector>

namespace cora::detail {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();

/// Rows whose largest coefficient is within this factor of 1 are not scaled: the big-M rows need
/// the scaling, while scaling every row costs the simplex ten times the pivots on programs with
/// small coefficients.
constexpr double kKeepRows = 16.0;


// Propagation -------------------------------------------------------------------------------------

/// The least activity of a row over the bounds: its finite part and the number of infinite terms.
struct Activity {
    double sum = 0;
    int infinite = 0;
};

/// The least value of the term a x_j over the bounds, -Inf if there is none.
double aux_low(double a, double lb, double ub) { return a > 0 ? a * lb : a * ub; }

/// The least activity of the row times sign.
Activity aux_least(const MilpRow &row, double sign, const std::vector<double> &lb,
                   const std::vector<double> &ub) {
    Activity out;
    for (const auto &[j, a] : row.a) {
        const double low = aux_low(sign * a, lb[std::size_t(j)], ub[std::size_t(j)]);
        if (std::isinf(low)) {
            ++out.infinite;
        } else {
            out.sum += low;
        }
    }
    return out;
}

/// Tightens the bounds of one variable to lo <= x_j <= hi; whether one moved by enough.
bool aux_tighten(std::size_t j, double lo, double hi, bool integer, std::vector<double> &lb,
                 std::vector<double> &ub) {
    if (integer) {
        lo = std::ceil(lo - numerics::kMilpInteger);
        hi = std::floor(hi + numerics::kMilpInteger);
    }
    bool moved = false;
    const auto gain = [](double by, double v) {
        return by > numerics::kMilpProgress * std::max(1.0, std::abs(v));
    };
    if (lo > lb[j] && (std::isinf(lb[j]) || gain(lo - lb[j], lo))) {
        lb[j] = lo;
        moved = true;
    }
    if (hi < ub[j] && (std::isinf(ub[j]) || gain(ub[j] - hi, hi))) {
        ub[j] = hi;
        moved = true;
    }
    return moved;
}

/// Propagates one side sign * (a'x) <= sign * rhs of a row; false if no point meets it.
bool aux_propagate_side(const MilpRow &row, double sign, const std::vector<char> &integer,
                        std::vector<double> &lb, std::vector<double> &ub, bool &moved) {
    const double rhs = sign * row.rhs;
    const Activity least = aux_least(row, sign, lb, ub);
    // the row is missed even by the least activity
    const double slack = numerics::kMilpRowProof * std::max(1.0, std::abs(rhs));
    if (least.infinite == 0 && least.sum > rhs + slack) {
        return false;
    }
    if (least.infinite > 1) {
        return true;
    }
    // each variable may use what the others leave
    for (const auto &[j, raw] : row.a) {
        const std::size_t k = std::size_t(j);
        const double a = sign * raw, low = aux_low(a, lb[k], ub[k]);
        if (least.infinite == 1 && !std::isinf(low)) {
            continue;
        }
        const double limit = (rhs - (std::isinf(low) ? least.sum : least.sum - low)) / a;
        // a margin for the rounding of the sum, on continuous variables only
        const double margin = integer[k] ? 0.0 : numerics::kMilpFixed * (1 + std::abs(limit));
        moved |= aux_tighten(k, a > 0 ? -kInf : limit - margin, a > 0 ? limit + margin : kInf,
                             integer[k], lb, ub);
    }
    return true;
}

/// Propagates all rows until no bound moves; false if the bounds or a row have no point.
bool aux_propagate(const std::vector<MilpRow> &rows, const std::vector<char> &integer,
                   std::vector<double> &lb, std::vector<double> &ub) {
    bool moved = true;
    for (int pass = 0; moved && pass < 20; ++pass) {
        moved = false;
        for (const MilpRow &row : rows) {
            if (!aux_propagate_side(row, 1.0, integer, lb, ub, moved) ||
                (row.equality && !aux_propagate_side(row, -1.0, integer, lb, ub, moved))) {
                return false;
            }
        }
        for (std::size_t j = 0; j < lb.size(); ++j) {
            if (lb[j] > ub[j] + numerics::kMilpRowProof * std::max(1.0, std::abs(lb[j]))) {
                return false;
            }
        }
    }
    return true;
}


// Reduction ---------------------------------------------------------------------------------------

/// The linear program over the free variables, and their indices in the whole program.
struct Reduced {
    LinProg lp;
    std::vector<int> free;
    std::vector<double> x; ///< the fixed values, 0 for the free variables
};

/// The bounds the program sees: integers as propagated, continuous variables fixed if the
/// propagation fixed them, else as given.
void aux_fix(const std::vector<double> &plb, const std::vector<double> &pub,
             const std::vector<char> &integer, std::vector<double> &lb, std::vector<double> &ub) {
    for (std::size_t j = 0; j < lb.size(); ++j) {
        if (pub[j] - plb[j] <= numerics::kMilpFixed) {
            const double v = integer[j] ? std::round(plb[j]) : 0.5 * (plb[j] + pub[j]);
            lb[j] = ub[j] = std::clamp(v, lb[j], ub[j]);
        } else if (integer[j]) {
            lb[j] = plb[j];
            ub[j] = pub[j];
        }
    }
}

/// Adds the row over the free variables unless the bounds meet it already.
void aux_add_row(const MilpRow &row, const std::vector<int> &column, const Reduced &R,
                 const std::vector<double> &lb, const std::vector<double> &ub, LinProg &lp) {
    std::vector<double> dense(R.free.size(), 0.0);
    double rhs = row.rhs, most = 0;
    bool any = false;
    for (const auto &[j, a] : row.a) {
        const int c = column[std::size_t(j)];
        if (c < 0) {
            rhs -= a * R.x[std::size_t(j)];
        } else {
            dense[std::size_t(c)] += a;
            most += a > 0 ? a * ub[std::size_t(j)] : a * lb[std::size_t(j)];
            any = true;
        }
    }
    if (!any || (!row.equality && most <= rhs)) {
        return;
    }
    std::vector<double> &A = row.equality ? lp.Aeq : lp.Aineq;
    A.insert(A.end(), dense.begin(), dense.end());
    (row.equality ? lp.beq : lp.bineq).push_back(rhs);
}

/// The program over the variables that the bounds lb, ub leave free.
Reduced aux_reduce(const std::vector<MilpRow> &rows, const std::vector<double> &f,
                   const std::vector<double> &lb, const std::vector<double> &ub) {
    Reduced R;
    std::vector<int> column(lb.size(), -1);
    R.x.assign(lb.size(), 0.0);
    for (std::size_t j = 0; j < lb.size(); ++j) {
        if (lb[j] == ub[j]) {
            R.x[j] = lb[j];
            continue;
        }
        column[j] = int(R.free.size());
        R.free.push_back(int(j));
        R.lp.f.push_back(f[j]);
        R.lp.lb.push_back(lb[j]);
        R.lp.ub.push_back(ub[j]);
    }
    R.lp.n = int(R.free.size());
    for (const MilpRow &row : rows) {
        aux_add_row(row, column, R, lb, ub, R.lp);
    }
    return R;
}


// The linear program ------------------------------------------------------------------------------

/// The least total violation of the rows: a slack per inequality, two per equality.
LinProg aux_elastic(const LinProg &lp) {
    const std::size_t n = std::size_t(lp.n), mi = lp.bineq.size(), me = lp.beq.size();
    const std::size_t s = mi + 2 * me, N = n + s;
    LinProg E;
    E.n = int(N);
    E.f.assign(n, 0.0);
    E.f.resize(N, 1.0);
    E.lb = lp.lb;
    E.lb.resize(N, 0.0);
    E.ub = lp.ub;
    E.ub.resize(N, kInf);
    // the rows with their slacks
    E.Aineq.assign(mi * N, 0.0);
    E.Aeq.assign(me * N, 0.0);
    E.bineq = lp.bineq;
    E.beq = lp.beq;
    for (std::size_t i = 0; i < mi; ++i) {
        std::copy_n(&lp.Aineq[i * n], n, &E.Aineq[i * N]);
        E.Aineq[i * N + n + i] = -1.0;
    }
    for (std::size_t i = 0; i < me; ++i) {
        std::copy_n(&lp.Aeq[i * n], n, &E.Aeq[i * N]);
        E.Aeq[i * N + n + mi + i] = 1.0;
        E.Aeq[i * N + n + mi + me + i] = -1.0;
    }
    return E;
}

/// The status of the program with its answer r: "no point" only if the violation proves it.
MilpRelaxation::Status aux_status(const LinProg &lp, const LinProgResult &r, int64_t &programs) {
    if (r.status == LinProgResult::Status::optimal) {
        return MilpRelaxation::Status::optimal;
    }
    if (r.status == LinProgResult::Status::unbounded) {
        return MilpRelaxation::Status::unbounded;
    }
    ++programs;
    const LinProgResult least = linprog(aux_elastic(lp), false);
    return least.status == LinProgResult::Status::optimal && least.fval > numerics::kMilpRowProof
               ? MilpRelaxation::Status::infeasible
               : MilpRelaxation::Status::failed;
}

/// Solves the reduced program; a solver that gives up leaves it failed.
MilpRelaxation aux_solve(Reduced &R, const std::vector<double> &f, int64_t &programs) {
    MilpRelaxation out;
    out.status = MilpRelaxation::Status::optimal;
    out.x = R.x;
    if (R.lp.n > 0) {
        const LinProg lp = linprog_scale_rows(R.lp, kKeepRows);
        try {
            ++programs;
            const LinProgResult r = linprog(lp, false);
            out.status = aux_status(lp, r, programs);
            for (std::size_t c = 0; out.status == MilpRelaxation::Status::optimal && c < r.x.size();
                 ++c) {
                out.x[std::size_t(R.free[c])] = r.x[c];
            }
        } catch (const std::exception &) {
            out.status = MilpRelaxation::Status::failed;
        }
    }
    for (std::size_t j = 0; out.status == MilpRelaxation::Status::optimal && j < f.size(); ++j) {
        out.value += f[j] * out.x[j];
    }
    return out;
}


// The rows ----------------------------------------------------------------------------------------

/// Appends the rows of a matrix with n columns, its nonzero entries only.
void aux_add_rows(const std::vector<double> &A, const std::vector<double> &b, std::size_t n,
                  bool equality, std::vector<MilpRow> &rows) {
    for (std::size_t i = 0; !A.empty() && i < b.size(); ++i) {
        MilpRow row{{}, b[i], equality};
        for (std::size_t j = 0; j < n; ++j) {
            if (A[i * n + j] != 0) {
                row.a.emplace_back(int(j), A[i * n + j]);
            }
        }
        rows.push_back(std::move(row));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<MilpRow> priv_milinprog_rows(const LinProg &lp) {
    // 1. the inequalities, then the equalities, without their zeros
    std::vector<MilpRow> rows;
    aux_add_rows(lp.Aineq, lp.bineq, std::size_t(lp.n), false, rows);
    aux_add_rows(lp.Aeq, lp.beq, std::size_t(lp.n), true, rows);
    // 2. the rows
    return rows;
}

MilpRelaxation priv_milinprog_relax(const std::vector<MilpRow> &rows, const std::vector<double> &f,
                                    std::vector<double> lb, std::vector<double> ub,
                                    const std::vector<char> &integer, int64_t &programs) {
    // 1. the bounds that the rows imply
    std::vector<double> plb = lb, pub = ub;
    // 2. no point if a row cannot be met
    if (!aux_propagate(rows, integer, plb, pub)) {
        return {MilpRelaxation::Status::infeasible, {}, 0};
    }
    // 3. what they fix
    aux_fix(plb, pub, integer, lb, ub);
    // 4. the program over the rest
    Reduced R = aux_reduce(rows, f, lb, ub);
    // 5. solved
    return aux_solve(R, f, programs);
}

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
