// priv_krylov_float - the float Arnoldi iteration and the bound of its error
//
// The Arnoldi iteration at the dtype nearest: v(1) = c / |c|, each pass w = A v(k) swept against
// the earlier vectors by modified Gram-Schmidt, h_{k+1,k} = |w|, v(k+1) = w / h_{k+1,k} or 0 at a
// happy breakdown. The error
//   ||e^{tA}c - nu V_k e^{tT_k} e_1|| <= e^{t mu} (|nu| (|w| Prod_{j<=k} |h_{j+1,j}| t / j
//       + (Sum_{j<k} eps_j) t) + rho)
// needs no orthogonality and no nonexpansive A: mu = max(0, mu_A, mu_T) is Gershgorin's bound of
// the quadratic forms of A and T_k, eps_j the residual norm of column j, rho the distance of
// nu v(1) from c. The decay product runs by ratios, so no factorial overflows (a factorial is
// infinite from k = 171 on and the bound would read 0). Every sum runs from its last term and no
// product is fused.
//
// Syntax:
//           ArnoldiFloat s = priv_arnoldi_start(c);
//           priv_arnoldi_extend(s, A, passes, eps);
//           double b = priv_krylov_error_bound(s, A.quad_bound(), k, t, q);
//
// Inputs:
//           c - the start vector
//           A - the products with the matrix
//           passes - the number of Arnoldi passes
//           breakdown - the threshold of a happy breakdown
//           k - the order
//           t - the time of the bound
//           q - the squarings of the exponential (its range is t mu <= 2^(q-1))
//
// Outputs:
//           s - the Arnoldi data
//           b - the bound of the Krylov error over [0, t]
//
// See also: priv_krylov_subspace
//
// References:
//    [1] T. Jawecki, W. Auzinger, O. Koch. "Computable upper error bounds for Krylov
//        approximations to matrix exponentials and associated phi-functions", BIT Numerical
//        Mathematics, 2020.
//    [2] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.

// Authors:       Claude Sonnet 5.5
// Written:       12-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: global/functions/helper/dynamics/contDynamics/linearSys/arnoldi.m
// CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_individual_Jawecki.m
// CORALean: ContDynamics/LinearSys/Krylov/Operations/ArnoldiFloat.lean
// CORALean: ContDynamics/LinearSys/Krylov/Operations/ErrorBoundFloat.lean
// CORALean: ContDynamics/LinearSys/Krylov/Operations/StartNormFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether every entry is zero.
bool aux_is_zero(const std::vector<double> &x) {
    return std::all_of(x.begin(), x.end(), [](double v) { return v == 0.0; });
}

/// The entry (i, j) of the Hessenberg matrix: zero below the subdiagonal.
double aux_h(const ArnoldiFloat &s, int64_t i, int64_t j) {
    return i <= j + 1 ? s.H[size_t(j)][size_t(i)] : 0.0;
}

/// The column k + 1 of one pass: h, v(k+2) and the residual norm.
struct ArnoldiPass {
    std::vector<double> h, vnext;
    double epsilon;
};

/// w swept against v(1), ..., v(k+1) by modified Gram-Schmidt: each h from the w the earlier ones
/// left.
void aux_sweep(const ArnoldiFloat &s, std::vector<double> &w, std::vector<double> &h, size_t k) {
    const size_t n = w.size();
    for (size_t j = 0; j <= k; ++j) {
        const std::vector<double> &v = s.V[j];
        h[j] = lean_sum(int64_t(n), [&](int64_t r) { return w[size_t(r)] * v[size_t(r)]; });
        for (size_t r = 0; r < n; ++r) {
            const double product = h[j] * v[r];
            w[r] = w[r] - product;
        }
    }
}

/// The norm of the residual of the column, A v(k) - sum_i h_{i,k} v(i), each sum from its last
/// term.
double aux_residual(const ArnoldiFloat &s, const ArnoldiPass &pass, const std::vector<double> &w0,
                    size_t k) {
    const size_t n = w0.size();
    std::vector<double> column(n, 0.0);
    for (size_t i = k + 2; i-- > 0;) {
        const std::vector<double> &vi = i == k + 1 ? pass.vnext : s.V[i];
        for (size_t r = 0; r < n; ++r) {
            const double term = pass.h[i] * vi[r];
            column[r] = term + column[r];
        }
    }
    for (size_t r = 0; r < n; ++r) {
        column[r] = lean_absolute(w0[r] - column[r]);
    }
    return priv_krylov_norm_up(column);
}

/// One pass of the iteration from the vector v(k+1), with the work vectors w and w0.
ArnoldiPass aux_pass(const ArnoldiFloat &s, const HostMatVec &A, double breakdown,
                     std::vector<double> &w, std::vector<double> &w0) {
    const auto n = size_t(A.n);
    const auto k = size_t(s.passes());
    ArnoldiPass pass{std::vector<double>(k + 2, 0.0), std::vector<double>(n, 0.0), 0.0};
    // a zero vector gives w = 0, h = 0, |w| = 0 and v(k+2) = 0 exactly: no product needed
    if (aux_is_zero(s.V[k])) {
        return pass;
    }
    // 3. w <- A v(k)
    A.apply(s.V[k].data(), w.data());
    w0 = w;
    // 4.-7. w swept against v(1), ..., v(k+1)
    aux_sweep(s, w, pass.h, k);
    // 8. h_{k+1,k} = |w|, 9.-12. v(k+2) = w / h_{k+1,k} unless a happy breakdown
    pass.h[k + 1] = priv_krylov_norm_up(w);
    if (!(pass.h[k + 1] <= breakdown)) {
        for (size_t r = 0; r < n; ++r) {
            pass.vnext[r] = w[r] / pass.h[k + 1];
        }
    }
    pass.epsilon = aux_residual(s, pass, w0, k);
    return pass;
}

/// m |x / m| for the largest magnitude m of x, 1 for the vector 0.
double aux_scaled_norm(const std::vector<double> &x) {
    const double m =
        lean_max_over(int64_t(x.size()), [&](int64_t i) { return lean_absolute(x[size_t(i)]); });
    if (m <= 0.0) {
        return 1.0;
    }
    std::vector<double> scaled(x);
    for (double &v : scaled) {
        v = v / m;
    }
    return m * priv_krylov_norm_up(scaled);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The norm ----------------------------------------------------------------------------------------

double priv_krylov_norm_up(const std::vector<double> &x) {
    // 1. sqrtUp of the squares of the magnitudes, summed from the last entry
    return std::sqrt(lean_sum(int64_t(x.size()), [&](int64_t i) {
        const double m = lean_absolute(x[size_t(i)]);
        return m * m;
    }));
}

double priv_krylov_start_norm(const std::vector<double> &x) {
    // 1. the norm; a NaN stays one
    const double nu = priv_krylov_norm_up(x);
    // 2. where it is zero the norm without the squares of small entries, 1 for the vector 0
    return nu <= 0.0 ? aux_scaled_norm(x) : nu;
}


// The iteration -----------------------------------------------------------------------------------

ArnoldiFloat priv_arnoldi_start(const std::vector<double> &c) {
    // 1. the data of the start vector and its scale
    ArnoldiFloat s;
    s.c = c;
    s.nu = priv_krylov_start_norm(c);
    // 2. the vector v(1)
    std::vector<double> v(c.size());
    // 3. v(1) <- c / nu
    for (size_t r = 0; r < c.size(); ++r) {
        v[r] = c[r] / s.nu;
    }
    // 4. v(1) is the first vector of the basis
    s.V.push_back(std::move(v));
    // 5. the Arnoldi data before the first pass
    return s;
}

void priv_arnoldi_extend(ArnoldiFloat &s, const HostMatVec &A, int64_t passes, double breakdown) {
    // 1. the work vectors w and A v(k) of the passes
    std::vector<double> w(size_t(A.n)), w0;
    // 2. one pass per column, until there are enough
    while (s.passes() < passes) {
        // 2.a the column: h, v(k+2) and the residual norm
        ArnoldiPass pass = aux_pass(s, A, breakdown, w, w0);
        // 2.b the column is appended
        s.H.push_back(std::move(pass.h));
        s.V.push_back(std::move(pass.vnext));
        s.residual.push_back(pass.epsilon);
    }
}


// The bound ---------------------------------------------------------------------------------------

double priv_hessenberg_quad_bound(const ArnoldiFloat &s, int64_t k) {
    // 1. the empty matrix has the bound 0
    if (k == 0) {
        return 0.0;
    }
    // 2. the largest row bound, searched from the last row
    double bound = 0.0;
    // 3. the Gershgorin bound of every row i of the quadratic form
    for (int64_t i = k; i-- > 0;) {
        const double other = lean_sum(k, [&](int64_t j) {
            return j == i ? 0.0 : lean_absolute(aux_h(s, i, j)) + lean_absolute(aux_h(s, j, i));
        });
        const double row = aux_h(s, i, i) + lean_half_rounded(other);
        bound = i == k - 1 ? row : lean_maximum(row, bound);
    }
    // 4. the bound
    return bound;
}

KrylovBoundFn::KrylovBoundFn(const ArnoldiFloat &s, double mu_A, int64_t k) : s_(s), k_(k) {
    // 1. mu = max(0, mu_A, mu_T)
    mu_ = lean_maximum(0.0, lean_maximum(mu_A, priv_hessenberg_quad_bound(s, k)));
    // 2. the norm of the last vector
    wn_ = priv_krylov_norm_up(s.V[size_t(k)]);
    // 3. the residuals' share
    share_ = lean_sum(k, [&](int64_t j) { return s.residual[size_t(j)]; });
    // 4. the distance of nu v(1) from c
    std::vector<double> d(s.c.size());
    // 5. the magnitude of the difference in every entry
    for (size_t r = 0; r < d.size(); ++r) {
        const double product = s.nu * s.V[0][r];
        const double diff = s.c[r] - product;
        d[r] = lean_maximum(lean_absolute(diff), lean_absolute(diff));
    }
    // 6. rho, the start vector's error: its norm
    rho_ = priv_krylov_norm_up(d);
}

double KrylovBoundFn::at(double t) const {
    // 1. the decay product starts at |w|
    double decay = wn_;
    // 2. the factors |h_{j+1,j}| t / j, by ratios
    for (int64_t j = 0; j < k_; ++j) {
        const double scaled = decay * lean_absolute(aux_h(s_, j + 1, j));
        const double times = scaled * t;
        decay = times / lean_maximum(1.0, double(j + 1));
    }
    // 3. the growth e^{t mu}
    const double growth = std::exp(t * mu_);
    // 4. the part of the error of the iteration: the decay and the residuals
    const double inner = lean_absolute(s_.nu) * (decay + share_ * t);
    // 5. the bound with the error of the start vector
    return growth * (inner + rho_);
}

bool KrylovBoundFn::ok(double t, double tol, int q) const {
    // 1. an order below 1 is no approximation
    if (k_ < 1) {
        return false;
    }
    // 2. the range of the exponential with q squarings
    const double range = double(int64_t(1) << std::max(q - 1, 0));
    // 3. t mu is within that range and the bound within the tolerance
    return t * mu_ <= range && at(t) <= tol;
}

double priv_krylov_error_bound(const ArnoldiFloat &s, double mu_A, int64_t k, double t, int q) {
    // 1. the machine's exponential at nearest, whatever the squarings
    (void)q;
    // 2. the bound of the order k at time t
    return KrylovBoundFn(s, mu_A, k).at(t);
}

bool priv_krylov_order_ok(const ArnoldiFloat &s, double mu_A, int64_t k, double t, double tol,
                          int q) {
    // 1. whether the bound of the order k at time t is within the tolerance
    return KrylovBoundFn(s, mu_A, k).ok(t, tol, q);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
