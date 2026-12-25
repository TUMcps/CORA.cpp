// priv_verify_exp_ball - e^{A dt} as a matrix and a balanced radius, and the growth of e^{tA}
//
// Every rounded operation runs at nearest and in a fixed order: a sum over an index from the last
// index down (nested to the right), the Taylor sum from the term of order 0 up, each new term
// added in front. The products with A are host loops over its nonzeros when it is sparse, the
// squarings host loops while D is sparse and dense products of the backend after; both sum over
// the inner index from the last down, as the lean backend's products do. The step's scaled norm
// and the logarithmic norm are rounded upward. After an overflow the radius is NaN, which bounds
// nothing: zero terms are skipped only for finite factors, and the width Inf - Inf joins the
// radius.
//
// Syntax:
//           auto ball = priv_verify_exp_ball(A, s, dt);
//
// Inputs:
//           A - (n, n) system matrix
//           s - positive scales
//           dt - step size
//
// Outputs:
//           ball - the matrix D and the radius r, empty if no halving count or order is found
//
// See also: priv_verify_exp_ball.h

// Authors:       Claude Opus 5.5
// Written:       17-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA.cpp only: the float computation of the exponential ball of the Krylov verification
// CORA.cpp: coracpp/linearSys/verify_exp_ball
// CORALean: ContDynamics/LinearSys/MatExp/Operations/ExpBallFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_verify_exp_ball.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/threads.h"
#include "dynamics/linear_sys/private/priv_float_scalars.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"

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

constexpr int kHalvings = 1100; // the halving counts tried
constexpr int kFirstOrder = 6;  // the Taylor orders tried: 6 (so nu / (K + 2) <= 1/2) to 60
constexpr int kOrders = 60;
constexpr double kTheta = 4.0; // the balanced norm of A dt / 2^sigma at most
constexpr int kTolExp = -80;   // the remainder bound sought, 2^-80
constexpr int64_t kTerms = 64; // the terms of a sum in one block of the dense product
constexpr int64_t kCols = 512; // the columns in one block of the dense product

// the blocks of the dense product also for AVX2, chosen at run time: the same operations per entry
// (AVX2 has no fused multiply-add), twice as many at once
#if defined(__x86_64__) && defined(__linux__) && !defined(__SANITIZE_ADDRESS__) &&                 \
    !defined(__SANITIZE_THREAD__)
#define CORA_CLONES __attribute__((target_clones("avx2", "default")))
#else
#define CORA_CLONES
#endif


// Sparse products ---------------------------------------------------------------------------------

/// A matrix by rows of nonzeros.
struct Rows {
    std::vector<int64_t> ptr, col;
    std::vector<double> val;
};

/// The nonzeros of the row-major (n, n) matrix m by rows.
Rows aux_rows(const std::vector<double> &m, int64_t n) {
    Rows r;
    r.ptr.assign(1, 0);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            if (m[std::size_t(i) * n + j] != 0) {
                r.col.push_back(j);
                r.val.push_back(m[std::size_t(i) * n + j]);
            }
        }
        r.ptr.push_back(static_cast<int64_t>(r.val.size()));
    }
    return r;
}

/// X P for X by rows of nonzeros and a dense P: each entry sums x_ik p_kj over k from the last
/// down, zero terms skipped (a sum from +0 is never -0, so the skips change no bit). Rows in
/// parallel from 2^24 flops: idle threads spin after a region, about a millisecond of CPU each.
std::vector<double> aux_rows_times(const Rows &X, const std::vector<double> &P, int64_t n) {
    constexpr long long kFlopsPerWork = 256; // threads_for's work units in flops of this product
    std::vector<double> out(std::size_t(n) * n, 0.0);
    [[maybe_unused]] const int threads =
        threads_for(n, static_cast<long long>(X.val.size()) * n / kFlopsPerWork);
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
    for (int64_t i = 0; i < n; ++i) {
        double *row = &out[std::size_t(i) * n];
        for (int64_t q = X.ptr[i + 1] - 1; q >= X.ptr[i]; --q) {
            const double x = X.val[q];
            const double *p = &P[std::size_t(X.col[q]) * n];
            for (int64_t j = 0; j < n; ++j) {
                row[j] = x * p[j] + row[j];
            }
        }
    }
    return out;
}

/// Whether the rows of nonzeros are fewer than a tenth of the entries.
bool aux_sparse(const Rows &r, int64_t n) {
    return double(r.val.size()) < 0.1 * double(n) * double(n);
}


// Dense products ----------------------------------------------------------------------------------

/// Two rows r, s of X P with the rows x, y of X: the terms k1 - 1 down to k0 of their columns
/// [j0, j1), four terms per pass over the columns.
CORA_CLONES
void aux_two_rows(const double *x, const double *y, const double *P, double *__restrict r,
                  double *__restrict s, int64_t n, int64_t k0, int64_t k1, int64_t j0, int64_t j1) {
    int64_t k = k1;
    for (; k - 4 >= k0; k -= 4) {
        const double a3 = x[k - 1], a2 = x[k - 2], a1 = x[k - 3], a0 = x[k - 4];
        const double b3 = y[k - 1], b2 = y[k - 2], b1 = y[k - 3], b0 = y[k - 4];
        const double *__restrict p3 = P + (k - 1) * n, *__restrict p2 = p3 - n,
                                 *__restrict p1 = p2 - n, *__restrict p0 = p1 - n;
        for (int64_t j = j0; j < j1; ++j) {
            r[j] = a0 * p0[j] + (a1 * p1[j] + (a2 * p2[j] + (a3 * p3[j] + r[j])));
            s[j] = b0 * p0[j] + (b1 * p1[j] + (b2 * p2[j] + (b3 * p3[j] + s[j])));
        }
    }
    for (; k > k0; --k) {
        const double a = x[k - 1], b = y[k - 1], *__restrict p = P + (k - 1) * n;
        for (int64_t j = j0; j < j1; ++j) {
            r[j] = a * p[j] + r[j];
            s[j] = b * p[j] + s[j];
        }
    }
}

/// The rows [i0, i1) of X P in blocks that stay in the cache: the blocks of terms from the last
/// down, so that each entry sums x_ik p_kj over k from the last down.
void aux_block_rows(const std::vector<double> &X, const std::vector<double> &P,
                    std::vector<double> &out, int64_t n, int64_t i0, int64_t i1) {
    // the second row of a last single one is computed into a row of its own and dropped
    std::vector<double> spare(std::size_t(n), 0.0);
    for (int64_t k1 = n; k1 > 0; k1 -= kTerms) {
        const int64_t k0 = std::max<int64_t>(0, k1 - kTerms);
        for (int64_t j0 = 0; j0 < n; j0 += kCols) {
            const int64_t j1 = std::min(n, j0 + kCols);
            for (int64_t i = i0; i < i1; i += 2) {
                const bool two = i + 1 < i1;
                aux_two_rows(&X[std::size_t(i * n)], &X[std::size_t((two ? i + 1 : i) * n)],
                             P.data(), &out[std::size_t(i * n)],
                             two ? &out[std::size_t((i + 1) * n)] : spare.data(), n, k0, k1, j0,
                             j1);
            }
        }
    }
}

/// X P for dense X, each entry summed as by aux_rows_times; the rows in pairs over the threads.
std::vector<double> aux_dense_times(const std::vector<double> &X, const std::vector<double> &P,
                                    int64_t n) {
    constexpr long long kFlopsPerWork = 256; // as in aux_rows_times
    std::vector<double> out(std::size_t(n) * n, 0.0);
    [[maybe_unused]] const int threads = threads_for(n, n * n * n / kFlopsPerWork);
    const int64_t pairs = (n + 1) / 2;
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
    for (int64_t t = 0; t < threads; ++t) {
        aux_block_rows(X, P, out, n, std::min(n, 2 * (t * pairs / threads)),
                       std::min(n, 2 * ((t + 1) * pairs / threads)));
    }
    return out;
}

/// X P with every sum from the last term down, sparse rows or blocks: the backend's dense product
/// sums in an order of its own, so it is taken only for a P that is not finite (a skipped zero
/// times Inf is NaN).
std::vector<double> aux_times(const Tensor &like, const std::vector<double> &X, const Rows &rows,
                              const std::vector<double> &P, int64_t n) {
    if (priv_verify_all_finite(P)) {
        return aux_sparse(rows, n) ? aux_rows_times(rows, P, n) : aux_dense_times(X, P, n);
    }
    return Tensor::like(like, X, {n, n}).matmul(Tensor::like(like, P, {n, n})).data();
}


// The scaling and the sums ------------------------------------------------------------------------

/// The halvings and the Taylor order of the exponential of A dt: nu / 2^sigma at most 4 for the
/// balanced norm nu, the first order from 6 whose remainder bound is at most 2^-80.
struct Scaling {
    int sigma;
    double h, nu_h;
    int order;
};

/// The scaling, empty if no halving count or order is found.
std::optional<Scaling> aux_scaling(double nu, double dt) {
    // halving is `half`, x * 0.5, one at a time (NaN below the normal range)
    int sigma = 0;
    double h = dt, nu_h = nu;
    while (sigma < kHalvings && !(nu_h <= kTheta)) {
        ++sigma;
        h = lean_half(h);
        nu_h = lean_half(nu_h);
    }
    if (sigma == kHalvings) {
        return std::nullopt;
    }
    int order = kFirstOrder;
    while (order <= kOrders &&
           !(priv_float_remainder_bound(nu_h, order) <= std::ldexp(1.0, kTolExp))) {
        ++order;
    }
    if (order > kOrders) {
        return std::nullopt;
    }
    return Scaling{sigma, h, nu_h, order};
}

/// The Taylor sum of X = A h: the powers X^i, each term (1/i!) X^i added in front.
std::vector<double> aux_taylor_sum(const Tensor &A, const std::vector<double> &a, double h,
                                   int order, int64_t n) {
    std::vector<double> X(a.size()), P(a.size(), 0.0);
    for (std::size_t e = 0; e < a.size(); ++e) {
        X[e] = h * a[e];
    }
    for (int64_t i = 0; i < n; ++i) {
        P[std::size_t(i) * n + i] = 1.0;
    }
    std::vector<double> S = P;
    const Rows Xrows = aux_rows(X, n);
    for (int i = 1; i <= order; ++i) {
        P = aux_times(A, X, Xrows, P, n);
        const double c = 1.0 / priv_float_factorial(i);
        for (std::size_t e = 0; e < S.size(); ++e) {
            S[e] = c * P[e] + S[e];
        }
    }
    return S;
}

/// The balanced norm of the width of the box [M, M]: 0, or NaN (Inf - Inf) if M is not finite.
double aux_width(const std::vector<double> &M) {
    return priv_verify_all_finite(M) ? 0.0 : std::numeric_limits<double>::quiet_NaN();
}

/// The squarings: D D, and the radius (2 ||D|| + r) r plus the width each time.
std::vector<double> aux_squarings(const Tensor &A, std::vector<double> S,
                                  const std::vector<double> &s, int sigma, int64_t n, double &r) {
    for (int j = 0; j < sigma; ++j) {
        const double p = priv_verify_scaled_norm_up(S, s, n);
        S = aux_times(A, S, aux_rows(S, n), S, n);
        r = ((p + p) + r) * r + aux_width(S);
    }
    return S;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Norms -------------------------------------------------------------------------------------------

double priv_verify_scaled_norm_up(const std::vector<double> &m, const std::vector<double> &s,
                                  int64_t n) {
    // 1. the largest row sum starts at 0
    double out = 0;
    // 2. the row sum of |m_jk| s_k / s_j, each sum from the last index down
    for (int64_t j = 0; j < n; ++j) {
        double sum = 0;
        for (int64_t k = n - 1; k >= 0; --k) {
            sum = (std::abs(m[std::size_t(j) * n + k]) * s[k]) / s[j] + sum;
        }
        out = lean_maximum(out, sum);
    }
    // 3. the largest one
    return out;
}

double priv_verify_log_norm_up(const std::vector<double> &a, const std::vector<double> &s,
                               int64_t n) {
    // 1. the largest row bound
    double out = 0;
    // 2. a_jj plus the row sum of |a_jk| s_k / s_j off the diagonal
    for (int64_t j = 0; j < n; ++j) {
        double sum = 0;
        for (int64_t k = n - 1; k >= 0; --k) {
            if (k != j) {
                sum = (std::abs(a[std::size_t(j) * n + k]) * s[k]) / s[j] + sum;
            }
        }
        const double row = a[std::size_t(j) * n + j] + sum;
        out = j == 0 ? row : lean_maximum(out, row);
    }
    // 3. the largest one
    return out;
}


// The exponential ---------------------------------------------------------------------------------

std::optional<VerifyExpBall> priv_verify_exp_ball(const Tensor &A, const std::vector<double> &s,
                                                  double dt) {
    // 1. the number of states and the matrix on the host
    const int64_t n = A.shape()[0];
    const std::vector<double> a = A.data();
    // 2. the balanced norm nu of A dt
    const double nu = priv_verify_scaled_norm_up(a, s, n) * dt;
    // 3. the halvings and the order of the Taylor sum
    const std::optional<Scaling> scaling = aux_scaling(nu, dt);
    // 4. none if no halving count or order is found
    if (!scaling) {
        return std::nullopt;
    }
    // 5. the Taylor sum of A h
    std::vector<double> S = aux_taylor_sum(A, a, scaling->h, scaling->order, n);
    // 6. the radius of the sum: the remainder and the width of its box
    double r = priv_float_remainder_bound(scaling->nu_h, scaling->order) + aux_width(S);
    // 7. the squarings of the sum, and the radius that grows with them
    S = aux_squarings(A, std::move(S), s, scaling->sigma, n, r);
    // 8. the matrix D and its radius
    return VerifyExpBall{Tensor::like(A, S, {n, n}), r};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
