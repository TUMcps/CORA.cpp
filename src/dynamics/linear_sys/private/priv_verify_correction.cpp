// priv_verify_correction - the interval matrices F and G of verify's support function algorithm
//
// Every rounded operation is at nearest, in a fixed order: the sums over the inner index of a
// product from the last index down (nested to the right), the sums of the Taylor terms from the
// first term up. A term with a zero factor is skipped only where the other factor is finite; after
// an overflow it is NaN (0 * Inf), which no comparison accepts, so no order stops the sums.
//
// Syntax:
//           VerifyPowers P(A_rows, n);
//           auto F = priv_verify_correction_state(P, s, dt);
//
// Inputs:
//           A - row-major (n, n) system matrix
//           s - positive scales
//           dt - step size
//
// Outputs:
//           F - the order the sum stopped at and the bounds of the interval matrix, empty if none
//
// See also: priv_verify_correction.h, priv_verify_ra_support_function.cpp
//
// References: none (CORA cites only the dissertation of M. Althoff)

// Authors:       Claude Opus 5.5
// Written:       17-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_correctionMatrixState.m
// CORA: contDynamics/@linearSys/private/priv_correctionMatrixInput.m
// CORALean: ContDynamics/LinearSys/MatExp/Operations/VerifyCorrectionStateFloat.lean
// CORALean: ContDynamics/LinearSys/MatExp/Operations/VerifyCorrectionInputFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/threads.h"
#include "dynamics/linear_sys/private/priv_float_scalars.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kFirstOrder = 3;  // the search of CORALean starts here (the remainder's order >= 2)
constexpr int kLastOrder = 74;  // CORA's limit: at order 75 a step counts as not converged
constexpr int kSweeps = 5;      // Osborne sweeps of balanceScalesFloat
constexpr int kFactorFuel = 64; // doublings or halvings of one visit

/// The rows of nonzeros of a matrix A (n, n), and whether all of them are finite.
struct SparseRows {
    const std::vector<int64_t> &row_ptr, &col_idx;
    const std::vector<double> &val;
    bool finite;
};

/// The row x' A into out, each entry summed over k from n - 1 down to 0. A NaN in x reaches every
/// entry; where all is finite the zero terms are skipped (adding a zero leaves a sum that is not -0
/// as it is); else every term counts, also 0 * Inf.
void aux_row_times(const double *x, const std::vector<double> &A, const SparseRows &rows, int64_t n,
                   double *out) {
    if (std::any_of(x, x + n, [](double v) { return std::isnan(v); })) {
        std::fill(out, out + n, std::numeric_limits<double>::quiet_NaN());
        return;
    }
    const bool finite =
        rows.finite && std::all_of(x, x + n, [](double v) { return std::isfinite(v); });
    for (int64_t k = n - 1; k >= 0; --k) {
        if (finite && x[k] == 0) {
            continue;
        }
        if (finite) {
            for (int64_t q = rows.row_ptr[k]; q < rows.row_ptr[k + 1]; ++q) {
                out[rows.col_idx[q]] += x[k] * rows.val[q];
            }
        } else {
            for (int64_t j = 0; j < n; ++j) {
                out[j] += x[k] * A[std::size_t(k) * n + j];
            }
        }
    }
}

/// x A / d, the rows in parallel.
std::vector<double> aux_times_a(const std::vector<double> &x, const std::vector<double> &A,
                                const SparseRows &rows, int64_t n, double d) {
    std::vector<double> out(std::size_t(n) * n, 0.0);
    [[maybe_unused]] const int threads = threads_for(n, static_cast<long long>(n) * n);
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
    for (int64_t i = 0; i < n; ++i) {
        double *row = &out[std::size_t(i) * n];
        aux_row_times(&x[std::size_t(i) * n], A, rows, n, row);
        for (int64_t j = 0; j < n; ++j) {
            row[j] /= d;
        }
    }
    return out;
}

/// I A: A itself, with NaN in the columns that have an entry that is not finite (0 * Inf).
std::vector<double> aux_first_power(const std::vector<double> &A, const SparseRows &rows,
                                    int64_t n) {
    if (rows.finite) {
        return A;
    }
    std::vector<double> identity(A.size(), 0.0);
    for (std::size_t e = 0; e < identity.size(); e += std::size_t(n) + 1) {
        identity[e] = 1.0;
    }
    return aux_times_a(identity, A, rows, n, 1.0);
}

/// The power of two that brings row / f and col f within a factor of four (step_balanceFactor).
double aux_balance_factor(double row, double col) {
    double f = 1;
    for (int fuel = 0; fuel < kFactorFuel; ++fuel) {
        if (4.0 * col <= row) {
            row *= 0.5;
            col = col + col;
            f = f + f;
        } else if (4.0 * row <= col) {
            row = row + row;
            col *= 0.5;
            f *= 0.5;
        } else {
            break;
        }
    }
    return f;
}


// The Taylor sums ---------------------------------------------------------------------------------

/// The Taylor sums of F or G: term(eta) is the term of order eta; the sums stop at the first eta
/// whose term no longer changes them, and the remainder at order rem_order(eta), times scale,
/// widens them.
template <class Term>
std::optional<VerifyCorrection> aux_correction(VerifyPowers &P, const std::vector<double> &s,
                                               double dt, const Term &term, int rem_shift,
                                               double scale) {
    const int64_t n = P.n();
    const std::size_t nn = std::size_t(n) * n;
    const double eps = machine_eps(); // CORA's eps, 2^-52
    std::vector<double> lo(nn, 0.0), hi(nn, 0.0);
    for (int eta = 2; eta <= kLastOrder; ++eta) {
        // the term of order eta: [c a, 0] for every entry a of its power
        const auto [c, a] = term(eta);
        const std::vector<double> &pw = *a;
        bool converged = eta >= kFirstOrder;
        // CORA's stop: the term changes neither sum (its ends against eps times the sums)
        for (std::size_t e = 0; e < nn && converged; ++e) {
            const double p = c * pw[e], z = 0.0 * pw[e];
            converged = lean_maximum(p, z) <= eps * hi[e] && eps * lo[e] <= lean_minimum(p, z);
        }
        // stopped: the sums so far, widened by the remainder past their last order
        if (converged) {
            const std::optional<std::vector<double>> W =
                priv_verify_scaled_remainder(P.A(), s, n, dt, eta - rem_shift);
            if (!W) {
                return std::nullopt;
            }
            VerifyCorrection out{eta, std::vector<double>(nn), std::vector<double>(nn)};
            for (std::size_t e = 0; e < nn; ++e) {
                const double w = scale == 1.0 ? (*W)[e] : scale * (*W)[e];
                out.inf[e] = lo[e] - w;
                out.sup[e] = hi[e] + w;
            }
            return out;
        }
        // not yet: the term joins the sums, its negative part below and its positive part above
        for (std::size_t e = 0; e < nn; ++e) {
            const double p = c * pw[e], z = 0.0 * pw[e];
            lo[e] = lo[e] + lean_minimum(lean_minimum(p, z), 0.0);
            hi[e] = hi[e] + lean_maximum(lean_maximum(p, z), 0.0);
        }
    }
    return std::nullopt;
}

/// The order at which a tight search stops as an untight one (tuning).
constexpr int kTightCap = 60;

/// LinearSys.step_verifyInputRemainderOkFloat: max_l dt sum_k W_lk (|u0_k| + sum_c |M_kc|) / s_l
/// at most eps max_l S_l / s_l, W the scaled remainder past order i - 1 (false if not admissible).
bool aux_remainder_ok(VerifyPowers &P, const std::vector<double> &s, double dt,
                      const std::vector<double> &u0, const std::vector<double> &M, int64_t k, int i,
                      const std::vector<double> &S, double eps) {
    const int64_t n = P.n();
    const std::optional<std::vector<double>> W =
        priv_verify_scaled_remainder(P.A(), s, n, dt, i - 1);
    if (!W) {
        return false;
    }
    std::vector<double> x(n);
    for (int64_t j = 0; j < n; ++j) {
        double rs = 0;
        for (int64_t c = k - 1; c >= 0; --c) {
            rs = std::abs(M[std::size_t(j) * k + c]) + rs;
        }
        x[j] = std::abs(u0[j]) + rs;
    }
    // maximumOver, nested to the right from the last row
    double r = 0, q = 0;
    for (int64_t l = n - 1; l >= 0; --l) {
        const double *Wl = &(*W)[std::size_t(l) * n];
        double sum = 0;
        for (int64_t j = n - 1; j >= 0; --j) {
            sum = Wl[j] * x[j] + sum;
        }
        const double rl = (dt * sum) / s[l], ql = S[l] / s[l];
        r = l == n - 1 ? rl : lean_maximum(rl, r);
        q = l == n - 1 ? ql : lean_maximum(ql, q);
    }
    return r <= eps * q;
}


// The scales and the remainder --------------------------------------------------------------------

/// Balances the scale of the row i: the off-diagonal row and column sums of N = S^-1 |A| S, from
/// the last index down, and the scale s_i moved by the power of two that evens them.
void aux_balance_row(const std::vector<double> &A, std::vector<double> &s, int64_t i, int64_t n) {
    double r = 0, c = 0;
    for (int64_t k = n - 1; k >= 0; --k) {
        if (k == i) {
            continue;
        }
        r = std::abs(A[std::size_t(i) * n + k]) * s[k] + r;
        c = std::abs(A[std::size_t(k) * n + i]) / s[k] + c;
    }
    const double row = r / s[i], col = c * s[i];
    if (row <= 0 || col <= 0) {
        return;
    }
    s[i] = s[i] * aux_balance_factor(row, col);
}

/// The norm of dt N, N_jk = |a_jk| s_k / s_j: the largest row sum, each from the last index down;
/// NaN if one of them is.
double aux_scaled_norm(const std::vector<double> &A, const std::vector<double> &s, int64_t n,
                       double dt) {
    double nrm = 0;
    for (int64_t j = 0; j < n; ++j) {
        double sum = 0;
        for (int64_t k = n - 1; k >= 0; --k) {
            sum = ((std::abs(A[std::size_t(j) * n + k]) * s[k]) / s[j]) * dt + sum;
        }
        nrm = lean_maximum(nrm, sum);
    }
    return nrm;
}

/// The matrix W_jk = (s_j / s_k) tau.
std::vector<double> aux_scaled_matrix(const std::vector<double> &s, int64_t n, double tau) {
    std::vector<double> W(std::size_t(n) * n);
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t k = 0; k < n; ++k) {
            W[std::size_t(j) * n + k] = (s[j] / s[k]) * tau;
        }
    }
    return W;
}


// The input's solution ----------------------------------------------------------------------------

/// The nonzeros of u0 and of each column of M, from the last index down.
struct Nonzeros {
    std::vector<int64_t> u;
    std::vector<std::vector<int64_t>> m;
};

/// Every index, for the terms of an order that is not finite: 0 * Inf counts.
Nonzeros aux_all_indices(int64_t n, int64_t k) {
    Nonzeros nz;
    nz.u.reserve(std::size_t(n));
    for (int64_t j = n - 1; j >= 0; --j) {
        nz.u.push_back(j);
    }
    nz.m.assign(std::size_t(k), nz.u);
    return nz;
}

Nonzeros aux_nonzeros(const std::vector<double> &u0, const std::vector<double> &M, int64_t n,
                      int64_t k) {
    Nonzeros nz;
    for (int64_t j = n - 1; j >= 0; --j) {
        if (u0[j] != 0) {
            nz.u.push_back(j);
        }
    }
    nz.m.resize(k);
    for (int64_t j = n - 1; j >= 0; --j) {
        for (int64_t c = 0; c < k; ++c) {
            if (M[std::size_t(j) * k + c] != 0) {
                nz.m[c].push_back(j);
            }
        }
    }
    return nz;
}

/// The terms of one order i: [P_i] u0 (tw), [P_i] M (tv) and the row sums of both (a).
struct OrderTerm {
    std::vector<double> tw, tv, a;
};

/// The terms of the order i, with the coefficient dt^{i+1}/(i+1) and the power A^i/i! (the identity
/// at i = 0), each entry summed from the last index down.
OrderTerm aux_order_term(VerifyPowers &P, double dt, const std::vector<double> &u0,
                         const std::vector<double> &M, const Nonzeros &nonzeros, int64_t k, int i) {
    const int64_t n = P.n();
    const std::size_t nk = std::size_t(n) * k;
    const double coef = priv_float_power(i + 1, dt) / double(i + 1);
    const std::vector<double> *Pi = i == 0 ? nullptr : &P.power(i);
    auto entry = [&](int64_t l, int64_t j) {
        return coef * (Pi ? (*Pi)[std::size_t(l) * n + j] : (l == j ? 1.0 : 0.0));
    };
    // the zeros of u0 and M are skipped where the entries are finite
    const bool finite = std::isfinite(coef) &&
                        (!Pi || std::all_of(Pi->begin(), Pi->end(),
                                            [coef](double p) { return std::isfinite(coef * p); }));
    const Nonzeros all = finite ? Nonzeros{} : aux_all_indices(n, k);
    const Nonzeros &nz = finite ? nonzeros : all;
    OrderTerm t{std::vector<double>(n, 0.0), std::vector<double>(nk, 0.0), std::vector<double>(n)};
    for (int64_t l = 0; l < n; ++l) {
        double sum = 0;
        for (const int64_t j : nz.u) {
            sum = entry(l, j) * u0[j] + sum;
        }
        t.tw[l] = sum;
        double rs = 0; // sumUp over the columns of |[P_i M]_lc|, from the last
        for (int64_t c = k - 1; c >= 0; --c) {
            double v = 0;
            for (const int64_t j : nz.m[c]) {
                v = entry(l, j) * M[std::size_t(j) * k + c] + v;
            }
            t.tv[std::size_t(l) * k + c] = v;
            rs = std::abs(v) + rs;
        }
        t.a[l] = std::abs(t.tw[l]) + rs;
    }
    return t;
}

/// What the search over the orders found: the sums, the order it stopped at and the sums of tw.
struct InputSearch {
    VerifyInputSolution solution;
    std::vector<double> wsum;
    int eta;
};

/// The orders i = 0, 1, ... until the order's row sums are at most eps times those of the orders
/// before it (with tight, tuning: also the remainder past i - 1 is at the level of eps, or i >=
/// 60); empty if none of the first 75 stops.
std::optional<InputSearch> aux_order_search(VerifyPowers &P, const std::vector<double> &s,
                                            double dt, const std::vector<double> &u0,
                                            const std::vector<double> &M, int64_t k, bool tight) {
    const int64_t n = P.n();
    const std::size_t nk = std::size_t(n) * k;
    constexpr int kOrders = 75; // the search's fuel: orders 0 to 74
    const double eps = machine_eps();
    InputSearch out;
    VerifyInputSolution &b = out.solution;
    b.Vs.assign(nk, 0.0);
    b.rho.assign(n, 0.0);
    b.w_lo.assign(n, 0.0);
    b.w_hi.assign(n, 0.0);
    const Nonzeros nz = aux_nonzeros(u0, M, n, k);
    std::vector<double> S(n, 0.0);
    out.wsum.assign(n, 0.0);
    out.eta = -1;
    for (int i = 0; i < kOrders && out.eta < 0; ++i) {
        OrderTerm t = aux_order_term(P, dt, u0, M, nz, k, i);
        // the stop: the order's row sums at most eps times those of the orders before it
        bool stop = i >= 1;
        for (int64_t l = 0; l < n && stop; ++l) {
            stop = t.a[l] <= eps * S[l];
        }
        if (stop && tight && i < kTightCap) {
            stop = aux_remainder_ok(P, s, dt, u0, M, k, i, S, eps);
        }
        if (stop) {
            out.eta = i;
            break;
        }
        for (int64_t l = 0; l < n; ++l) {
            S[l] = S[l] + t.a[l];
            out.wsum[l] = out.wsum[l] + t.tw[l];
        }
        for (std::size_t e = 0; e < nk; ++e) {
            b.Vs[e] = b.Vs[e] + t.tv[e];
        }
        b.V.push_back(std::move(t.tv));
    }
    if (out.eta < 0) {
        return std::nullopt;
    }
    return out;
}

/// The remainder past the orders i < eta: rho = dt W sum_c |M_c| and the ends of wsum -+ dt W |u0|,
/// each sum from the last index down; false if the remainder is not admissible.
bool aux_remainder_terms(VerifyPowers &P, const std::vector<double> &s, double dt,
                         const std::vector<double> &u0, const std::vector<double> &M, int64_t k,
                         const InputSearch &found, VerifyInputSolution &b) {
    const int64_t n = P.n();
    const std::optional<std::vector<double>> W =
        priv_verify_scaled_remainder(P.A(), s, n, dt, found.eta - 1);
    if (!W) {
        return false;
    }
    std::vector<double> m_abs(n);
    for (int64_t j = 0; j < n; ++j) {
        double rs = 0;
        for (int64_t c = k - 1; c >= 0; --c) {
            rs = std::abs(M[std::size_t(j) * k + c]) + rs;
        }
        m_abs[j] = rs;
    }
    for (int64_t l = 0; l < n; ++l) {
        const double *Wl = &(*W)[std::size_t(l) * n];
        double ru = 0, rm = 0; // W |u0| and W sum_c |M_c|, from the last index down
        for (int64_t j = n - 1; j >= 0; --j) {
            ru = Wl[j] * std::abs(u0[j]) + ru;
            rm = Wl[j] * m_abs[j] + rm;
        }
        b.rho[l] = dt * rm;
        b.w_lo[l] = found.wsum[l] - dt * ru;
        b.w_hi[l] = found.wsum[l] + dt * ru;
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_verify_all_finite(const std::vector<double> &x) {
    // 1. no NaN and no infinity
    return std::all_of(x.begin(), x.end(), [](double v) { return std::isfinite(v); });
}


// The powers --------------------------------------------------------------------------------------

VerifyPowers::VerifyPowers(std::vector<double> A, int64_t n) : n_(n), A_(std::move(A)) {
    // 1. the rows of nonzeros start empty
    row_ptr_.assign(1, 0);
    // 2. the nonzeros of every row of A
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            if (A_[std::size_t(i) * n + j] != 0) {
                col_idx_.push_back(j);
                val_.push_back(A_[std::size_t(i) * n + j]);
            }
        }
        row_ptr_.push_back(static_cast<int64_t>(val_.size()));
    }
    // 3. the first power is A, as the product I A
    const SparseRows rows{row_ptr_, col_idx_, val_, priv_verify_all_finite(val_)};
    powers_.push_back(aux_first_power(A_, rows, n));
}

const std::vector<double> &VerifyPowers::power(int i) {
    // 1. the nonzeros of A
    const SparseRows rows{row_ptr_, col_idx_, val_, priv_verify_all_finite(val_)};
    // 2. the powers up to i, each from the one before, divided by its order
    while (static_cast<int>(powers_.size()) < i) {
        const int next = static_cast<int>(powers_.size()) + 1;
        powers_.push_back(aux_times_a(powers_.back(), A_, rows, n_, next));
    }
    // 3. the power i
    return powers_[i - 1];
}


// The scales and the remainder --------------------------------------------------------------------

std::vector<double> priv_verify_balance_scales(const std::vector<double> &A, int64_t n) {
    // 1. the scales start at 1
    std::vector<double> s(n, 1.0);
    // 2. each sweep balances every row in turn
    for (int sweep = 0; sweep < kSweeps; ++sweep) {
        for (int64_t i = 0; i < n; ++i) {
            aux_balance_row(A, s, i, n);
        }
    }
    // 3. the scales
    return s;
}

std::optional<std::vector<double>> priv_verify_scaled_remainder(const std::vector<double> &A,
                                                                const std::vector<double> &s,
                                                                int64_t n, double dt, int eta) {
    // 1. the norm of dt N
    const double nrm = aux_scaled_norm(A, s, n, dt);
    // 2. the order eta is admissible if the norm is at most (eta + 2) / 2
    if (!(nrm + nrm <= double(eta + 2))) {
        return std::nullopt;
    }
    // 3. the bound of the remainder past the order eta
    const double tau = priv_float_remainder_bound(nrm, eta);
    // 4. the remainder in every entry, scaled
    return aux_scaled_matrix(s, n, tau);
}


// The correction matrices -------------------------------------------------------------------------

std::optional<VerifyCorrection>
priv_verify_correction_state(VerifyPowers &P, const std::vector<double> &s, double dt) {
    // 1. order eta: [kappa dt^eta, 0] A^eta / eta!, the remainder at eta - 1
    return aux_correction(
        P, s, dt,
        [&](int eta) {
            const double c = priv_float_corr_coeff_low_tight(eta) * priv_float_power(eta, dt);
            return std::pair<double, const std::vector<double> *>(c, &P.power(eta));
        },
        1, 1.0);
}

std::optional<VerifyCorrection>
priv_verify_correction_input(VerifyPowers &P, const std::vector<double> &s, double dt) {
    // 1. order eta: [kappa dt^eta / eta, 0] A^(eta-1) / (eta-1)!, dt times the remainder at eta - 2
    return aux_correction(
        P, s, dt,
        [&](int eta) {
            const double c =
                (priv_float_corr_coeff_low_tight(eta) * priv_float_power(eta, dt)) / double(eta);
            return std::pair<double, const std::vector<double> *>(c, &P.power(eta - 1));
        },
        2, dt);
}

// The input's solution ----------------------------------------------------------------------------

std::optional<VerifyInputSolution>
priv_verify_input_solution(VerifyPowers &P, const std::vector<double> &s, double dt,
                           const std::vector<double> &u0, const std::vector<double> &M, int64_t k,
                           bool tight) {
    // 1. the sums over the orders up to the one where the terms stop mattering
    std::optional<InputSearch> found = aux_order_search(P, s, dt, u0, M, k, tight);
    // 2. none if no order stops
    if (!found) {
        return std::nullopt;
    }
    // 3. the sums
    VerifyInputSolution b = std::move(found->solution);
    // 4. the remainder past those orders, empty if it is not admissible
    if (!aux_remainder_terms(P, s, dt, u0, M, k, *found, b)) {
        return std::nullopt;
    }
    // 5. the input's solution
    return b;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
