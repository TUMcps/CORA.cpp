// krylov - lean::Krylov, the float Krylov subspaces of CORALean (the `krylov.*` ops of the oracle)
//
// Syntax:
//           auto r = lean::Krylov::subspace(A, c, k0, step, tf, tol, eps);
//
// Operations:
//           one function per op: arnoldi (Krylov.arnoldiFloat), error_bound (errorBoundFloat and
//           orderOkFloat), subspace (subspaceFloat), windows (windowsFloat), lyapunov_certificate
//           (lyapunovCertificateFloat) and restarted_bound (restartedErrorBoundFloat); p and q
//           are Newton steps per norm and squarings of the exponential, ignored at dtype nearest
//
// Outputs:
//           V (n, k + 1) and H (k + 1, k) as tensors of doubles, the scalars as doubles
//
// See also: lean/request.h, lean/linear_sys.h, contDynamics/linear_sys/private/priv_krylov.h

// Authors:       Claude Sonnet 5.5
// Written:       12-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/request.h"

#include <optional>
#include <vector>

namespace cora::lean {

/// The Arnoldi data of the passes made: nu = |c|, the vectors V (n, k + 1) and H (k + 1, k).
struct KrylovArnoldi {
    /// The norm of the starting vector.
    double nu = 0;
    /// The orthonormal basis of the Krylov subspace.
    cora::Tensor V;
    /// The Hessenberg matrix of the subspace.
    cora::Tensor H;
};

/// The bound of the error of `order` passes with its factors and the order test.
struct KrylovBound : KrylovArnoldi {
    /// The residuals of the iterations.
    std::vector<double> residuals;
    /// The logarithmic norm of A.
    double mu_A = 0;
    /// The logarithmic norm of the Hessenberg matrix.
    double mu_T = 0;
    /// The bound of the error.
    double bound = 0;
    /// Whether the bound could be computed.
    bool ok = false;
};


// Subspaces ---------------------------------------------------------------------------------------

/// The subspace the order search returned.
struct KrylovSubspace : KrylovArnoldi {
    /// The order of the subspace that the bound needs.
    int64_t order = 0;
    /// Whether the order was found.
    bool ok = false;
    /// The bound of the error at that order.
    double bound = 0;
};

/// The subspace and, if it was accepted, the windows of its small system y' = T y from e_1.
struct KrylovWindows : KrylovSubspace {
    /// The reachable sets over the steps.
    std::optional<std::vector<Zonotope>> time_interval;
    /// The reachable sets at the end of the steps.
    std::optional<std::vector<Zonotope>> time_point;
};

/// A checked Lyapunov weight: accepted, the bounds a' and b of P, the rate of e^{tA} in it.
struct KrylovCertificate {
    /// Whether the rate could be computed.
    bool ok = false;
    /// The lower bound of the rate.
    double lower = 0;
    /// The upper bound of the rate.
    double upper = 0;
    /// The rate of the decay.
    double rate = 0;
};


// Restarted windows -------------------------------------------------------------------------------

/// The certificate and the 2-norm error bound of restarted windows in its weight.
struct KrylovRestarted : KrylovCertificate {
    /// Whether the windows of the bound are valid.
    bool windows_ok = false;
    /// The bound of the error.
    double bound = 0;
};

/// The error bound at every time of the next window and the carry min(g, bound).
struct KrylovWindowBound : KrylovCertificate {
    /// Whether the windows of the bound are valid.
    bool windows_ok = false;
    /// The bound of the error.
    double bound = 0;
    /// The carry of the error to the next window.
    double carry = 0;
};

/// The float Krylov subspaces of CORALean.
class Krylov {
  public:
    /// `passes` passes of Arnoldi on A (n, n) from c (n, 1), breakdown threshold eps.
    static KrylovArnoldi arnoldi(const cora::Tensor &A, const cora::Tensor &c, int passes,
                                 double eps);

    /// The error bound and the order test of Arnoldi's `order` passes at the time tf.
    static KrylovBound error_bound(const cora::Tensor &A, const cora::Tensor &c, int order,
                                   double tf, double tol, double eps);

    /// The order search from k0 in steps of `step`, at most `fuel` growths (n + 1 if negative).
    static KrylovSubspace subspace(const cora::Tensor &A, const cora::Tensor &c, int k0, int step,
                                   double tf, double tol, double eps, int fuel = -1);

    /// The subspace as above and its windows over [0, tf] of step time_step.
    static KrylovWindows windows(const cora::Tensor &A, const cora::Tensor &c, int k0, int step,
                                 double tf, double tol, double eps, double time_step,
                                 int taylor_terms, int zonotope_order, int fuel = -1);

    /// The check of the weight P with the factor L of P - aI for A (all n x n).
    static KrylovCertificate lyapunov_certificate(const cora::Tensor &A, const cora::Tensor &P,
                                                  const cora::Tensor &L, double a);

    /// The error bound after the windows of lengths dt (N, 1) with local errors eps (N, 1).
    static KrylovRestarted restarted_bound(const cora::Tensor &A, const cora::Tensor &P,
                                           const cora::Tensor &L, double a, const cora::Tensor &dt,
                                           const cora::Tensor &eps);

    /// The bound of the next window after those of lengths dt (N, 1); eps (N + 1, 1) holds the
    /// local errors of those and the next; g is the Gershgorin carry of the next window.
    static KrylovWindowBound window_bound(const cora::Tensor &A, const cora::Tensor &P,
                                          const cora::Tensor &L, double a, const cora::Tensor &dt,
                                          const cora::Tensor &eps, double g);
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
