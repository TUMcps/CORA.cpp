// priv_krylov_lyapunov - a checked Lyapunov weight of a matrix and the error of windows in it
//
// For a stable non-normal A the Gershgorin bound mu_A of the quadratic form can be large (551 on
// RND02) although e^{tA} decays. A weight P (A'P + PA = -I, solved by priv_lyapunov_solve and only
// checked here) gives ||e^{tA}|| <= sqrt(b / a') e^{rate t}, rate < 0, and the 2-norm error of
// restarted windows of local errors eps_j is carried in it, beta_{j+1} = e^{rate dt_j} beta_j +
// sqrt(b) eps_j, bound = beta_N / sqrt(a'). Where e^{tA} does not decay (undamped, an integrator)
// P belongs to A - growth I and rate < growth: a growth of 1 / T costs a factor e over [0, T]. The
// check and the carry are computed at nearest, bit for bit as the definitions: E = |P - aI - L'L|
// and W = |PA + (PA)' - 2 growth P + I| are bounded by Gershgorin (quadBoundUp), a' = a - rho_E,
// rate = growth - (1 - rho_W) / (2 b), and P is accepted if exactly symmetric with a', the gap and
// b positive. Every sum runs from its last term and no product is fused.
//
// Syntax:
//           LyapunovCertificate c = priv_lyapunov_certificate(A, P, L, a, growth);
//           RestartedBound r(c);
//           r.step(dt, eps);
//           double bound = r.bound();
//
// Inputs:
//           A - the sparse matrix
//           P - the weight, row-major n x n
//           L - a factor of P - aI (L'L = P - aI), row-major n x n
//           a - the shift
//           growth - the growth that P allows, 0 for a stable A
//           dt - the length of a window
//           eps - the local 2-norm error of a window
//
// Outputs:
//           c - the certificate: whether P is accepted, its lower bound a', upper bound b and rate
//           bound - the 2-norm error after the windows, rounded up
//
// See also: priv_lyapunov_solve, priv_krylov_windows

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       12-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the error of the restarted windows in a Lyapunov norm
// CORA.cpp: coracpp/linearSys/krylov_lyapunov
// CORALean: ContDynamics/LinearSys/Krylov/Operations/LyapunovCertificateFloat.lean
// CORALean: ContDynamics/LinearSys/Krylov/Operations/RestartedErrorBoundFloat.lean
// CORALean: ContDynamics/LinearSys/Krylov/Operations/WindowErrorBoundFloat.lean
// CORALean: ContDynamics/LinearSys/Krylov/Operations/WindowErrorOkFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/sparse_matrix.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The upper bound of the quadratic form of the dense row-major n x n matrix: the maximum, seeded
/// at the last row, of M_ii + half(sum over j != i from the last of |M_ij| + |M_ji|).
double aux_quad_bound(const std::vector<double> &M, int64_t n) {
    std::vector<double> rows(static_cast<size_t>(n));
#pragma omp parallel for schedule(static) if (n >= 256)
    for (int64_t i = 0; i < n; ++i) {
        const double other = lean_sum(n, [&](int64_t j) {
            return j == i
                       ? 0.0
                       : lean_absolute(M[size_t(i * n + j)]) + lean_absolute(M[size_t(j * n + i)]);
        });
        rows[size_t(i)] = M[size_t(i * n + i)] + lean_half_rounded(other);
    }
    double bound = 0.0;
    for (int64_t i = n; i-- > 0;) {
        bound = i == n - 1 ? rows[size_t(i)] : lean_maximum(rows[size_t(i)], bound);
    }
    return n == 0 ? 0.0 : bound;
}

/// C_E = |P - aI - L'L| entrywise (matMulDown/Up and the roundings of the difference are the
/// machine's at nearest), formed in place of L'L; L is upper triangular, so an entry sums over the
/// rows k of L from the last, up to min(i, j), and a block of rows of C shares each row of L.
std::vector<double> aux_error_bounds(const std::vector<double> &P, const std::vector<double> &L,
                                     double a, int64_t n) {
    constexpr int64_t rows = 4, chunk = 1024;
    std::vector<double> C(size_t(n * n), 0.0);
#pragma omp parallel for schedule(dynamic) if (n >= 64)
    for (int64_t first = 0; first < n; first += rows) {
        const int64_t last = std::min(first + rows, n);
        // (L'L)_ij = sum over k from the last of L_ki L_kj, zero for k > i or k > j
        for (int64_t k = last; k-- > 0;) {
            const double *Lk = &L[size_t(k * n)];
            // a chunk of the row of L stays in the cache for all rows of the block
            for (int64_t start = k; start < n; start += chunk) {
                const int64_t stop = std::min(start + chunk, n);
                for (int64_t i = first; i < last; ++i) {
                    const double factor = Lk[i];
                    if (factor == 0.0) {
                        continue;
                    }
                    double *row = &C[size_t(i * n)];
                    for (int64_t j = start; j < stop; ++j) {
                        const double product = factor * Lk[j];
                        row[j] = product + row[j];
                    }
                }
            }
        }
        // the difference to P - aI in absolute value
        for (int64_t i = first; i < last; ++i) {
            double *row = &C[size_t(i * n)];
            for (int64_t j = 0; j < n; ++j) {
                const double shifted = P[size_t(i * n + j)] - (i == j ? a : 0.0);
                const double e = shifted - row[j];
                row[j] = lean_maximum(lean_absolute(e), lean_absolute(e));
            }
        }
    }
    return C;
}

/// C_W = |PA + (PA)' + I - growth P - growth P| entrywise, PA by the rows of the sparse A (a zero
/// entry of A adds a zero).
std::vector<double> aux_flow_bounds(const std::vector<double> &P, const SparseMatrix &A, int64_t n,
                                    double growth) {
    const std::vector<int64_t> &start = A.row_start(), &cols = A.columns();
    const std::vector<double> &vals = A.values();
    std::vector<double> PA(size_t(n * n), 0.0);
#pragma omp parallel for schedule(static) if (n >= 64)
    for (int64_t i = 0; i < n; ++i) {
        double *row = &PA[size_t(i * n)];
        // (PA)_ij = sum over k from the last of P_ik A_kj
        for (int64_t k = n; k-- > 0;) {
            const double factor = P[size_t(i * n + k)];
            if (factor == 0.0) {
                continue;
            }
            for (int64_t e = start[size_t(k)]; e < start[size_t(k) + 1]; ++e) {
                const double product = factor * vals[size_t(e)];
                row[cols[size_t(e)]] = product + row[cols[size_t(e)]];
            }
        }
    }
    // |((sum - g P_ij) - g P_ij)|; the pairs (i, j), (j, i) have the same sum bit for bit
    const auto entry = [&](double sum, double p) {
        const double grown = growth * p;
        const double w = (sum - grown) - grown;
        return lean_maximum(lean_absolute(w), lean_absolute(w));
    };
#pragma omp parallel for schedule(static) if (n >= 256)
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = i; j < n; ++j) {
            const size_t ij = size_t(i * n + j), ji = size_t(j * n + i);
            const double both = PA[ij] + PA[ji];
            const double sum = both + (i == j ? 1.0 : 0.0);
            PA[ij] = entry(sum, P[ij]);
            PA[ji] = entry(sum, P[ji]);
        }
    }
    return PA;
}

/// The largest exponent of the exponential with kKrylovSquarings squarings.
constexpr double kExponentRange = double(int64_t(1) << (kKrylovSquarings - 1));

/// Whether P is exactly symmetric.
bool aux_symmetric(const std::vector<double> &P, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            if (!(P[size_t(i * n + j)] <= P[size_t(j * n + i)] &&
                  P[size_t(j * n + i)] <= P[size_t(i * n + j)])) {
                return false;
            }
        }
    }
    return true;
}

/// Solves for the weight by the method and checks it, the two timed apart. The weight is kept in
/// the slot; true if the check accepts it, which settles the method of the slot.
bool aux_try_method(LyapunovSlot &slot, const SparseMatrix &M, LyapunovMethod method,
                    double growth) {
    const auto t0 = std::chrono::steady_clock::now();
    const LyapunovWeight w = priv_lyapunov_solve(M, method, growth);
    const auto t1 = std::chrono::steady_clock::now();
    if (!w.P.empty()) {
        slot.certificate = priv_lyapunov_certificate(M, w.P, w.L, w.a, w.growth);
        slot.P = w.P;
        slot.L = w.L;
        slot.a = w.a;
        slot.growth = w.growth;
    }
    const auto t2 = std::chrono::steady_clock::now();
    slot.solve_seconds += std::chrono::duration<double>(t1 - t0).count();
    slot.check_seconds += std::chrono::duration<double>(t2 - t1).count();
    if (w.P.empty() || !slot.certificate.ok) {
        return false;
    }
    slot.method = method == LyapunovMethod::sign_single ? "sign_single"
                  : method == LyapunovMethod::sign      ? "sign"
                                                        : "schur";
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The certificate ---------------------------------------------------------------------------------

LyapunovCertificate priv_lyapunov_certificate(const SparseMatrix &A, const std::vector<double> &P,
                                              const std::vector<double> &L, double a,
                                              double growth) {
    // 1. the number of rows
    const int64_t n = A.rows();
    // 2. E = |P - aI - L'L| and its Gershgorin bound
    const double rho_E = aux_quad_bound(aux_error_bounds(P, L, a, n), n);
    // 3. lower = a - rho_E, upper = quadBoundUp P
    LyapunovCertificate c;
    c.lower = a - rho_E;
    c.upper = aux_quad_bound(P, n);
    // 4. W = |PA + (PA)' + I - 2 growth P| and gap = 1 - rho_W
    const double gap = 1.0 - aux_quad_bound(aux_flow_bounds(P, A, n, growth), n);
    // 5. rate = growth - gap / (upper + upper)
    c.rate = growth + -(gap / (c.upper + c.upper));
    // 6. P is accepted if exactly symmetric, and lower, gap and upper are positive
    c.ok = aux_symmetric(P, n) && 0.0 < c.lower && 0.0 < gap && 0.0 < c.upper;
    // 7. the certificate
    return c;
}


// The weight of a matrix --------------------------------------------------------------------------

const LyapunovCertificate &HostMatVec::lyapunov(double horizon) const {
    // 1. the slot that keeps the weight
    LyapunovSlot &slot = *lyapunov_slot;
    // 2. a weight formed before is kept
    if (slot.formed) {
        return slot.certificate;
    }
    // 3. the times of the solves and of the checks add up from zero
    slot.solve_seconds = slot.check_seconds = 0.0;
    // 4. the first proposal that the check accepts is the weight
    priv_lyapunov_propose(*M, horizon, [&](LyapunovMethod method, double growth) {
        return aux_try_method(slot, *M, method, growth);
    });
    // 5. the weight is formed
    slot.formed = true;
    // 6. its certificate
    return slot.certificate;
}


// The restarted error -----------------------------------------------------------------------------

RestartedBound::RestartedBound(const LyapunovCertificate &c)
    : c_(c), root_(std::sqrt(c.upper)), scale_(std::sqrt(1.0 / c.lower)) {}

void RestartedBound::step(double dt, double eps) {
    // 1. the length is in the range of the exponential
    ranges_ = ranges_ && 0.0 <= dt && c_.rate * dt <= kExponentRange;
    // 2. beta <- e^{rate dt} beta + sqrt(upper) eps, each rounded
    const double decay = std::exp(c_.rate * dt);
    const double kept = decay * beta_;
    const double added = root_ * eps;
    // 3. the carried error
    beta_ = kept + added;
}

double RestartedBound::bound() const {
    // 1. the 2-norm error: beta / sqrt(lower)
    return beta_ * scale_;
}

bool RestartedBound::windows_ok(double length) const {
    // 1. the growth of beta within the window is in the range of the exponential
    return c_.ok && ranges_ && 0.0 <= length &&
           lean_maximum(0.0, c_.rate) * length <= kExponentRange;
}

double RestartedBound::window_bound(double length, double eps) const {
    // 1. the growth of beta within the window, 1 where the rate is not positive
    const double growth = std::exp(lean_maximum(0.0, c_.rate) * length);
    // 2. the carried error at its end, and what the local error eps adds
    const double kept = growth * beta_;
    const double added = root_ * eps;
    // 3. the 2-norm error with it
    return (kept + added) * scale_;
}

double RestartedBound::carry_min(double g, double bound) {
    // 1. the smaller of the two, NaN if one of them is
    return g <= bound ? g : (bound < g ? bound : g + bound);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
