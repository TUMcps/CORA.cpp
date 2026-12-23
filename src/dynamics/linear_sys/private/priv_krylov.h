// priv_krylov - the Krylov subspaces and restart windows of linear_sys reach and verify
//
// A subspace of the vector v under A is the Arnoldi basis V and the Hessenberg matrix H with
// e^{A t} v ~ |v| V e^{H t} e_1; its order grows by krylov_step until the error bound
// Krylov.errorBoundFloat is at most krylov_error (it holds for every A, where CORA's Jawecki test
// is valid for a nonexpansive A only). Restart windows cut a trajectory where the bound would
// exceed it. Arnoldi runs on the host, through the products A x only.
//
// Syntax:
//           KrylovSearch s = priv_krylov_search(A, c, k0, step, tf, tol, fuel, q, breakdown);
//           KrylovWindows windows(A, v, dt, steps, tol, krylov_step, 15, like);
//
// See also: alg::Krylov, priv_krylov_reach.h, LinearSys::reach, LinearSys::verify
//
// References:
//    [1] T. Jawecki, W. Auzinger, O. Koch. "Computable upper error bounds for Krylov
//        approximations to matrix exponentials and associated phi-functions", BIT Numerical
//        Mathematics, 2020.
//    [2] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_individual_Jawecki.m
// CORA: contDynamics/@linearSys/private/priv_reach_krylov.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {
// The products with the matrix --------------------------------------------------------------------

/// What Krylov.lyapunovCertificateFloat accepts of a weight P of A: with `ok`, |e^{tA}| is at most
/// sqrt(upper / lower) e^{rate t}; the rate is negative for a weight without growth.
struct LyapunovCertificate {
    bool ok = false;
    double lower = 0, upper = 0, rate = 0;
};

/// What a matrix remembers of its weight: whether it was formed, the certificate, and how long the
/// solve and the check took (seconds), shared by the copies of the matrix.
struct LyapunovSlot {
    bool formed = false;
    LyapunovCertificate certificate;
    std::vector<double> P, L; ///< the weight that was checked (empty if none), its factor
    double a = 0, growth = 0; ///< the shift and the growth
    double solve_seconds = 0, check_seconds = 0;
    const char *method =
        "none"; ///< the weight that was accepted ("sign_single", "sign" or "schur")
};

/// The products y = M x of a square matrix with host vectors, summed in CORALean's order.
struct HostMatVec {
    int64_t n = 0;
    std::shared_ptr<const SparseMatrix> M;
    mutable std::optional<double> quad_;
    std::shared_ptr<LyapunovSlot> lyapunov_slot = std::make_shared<LyapunovSlot>();

    void apply(const double *x, double *y) const { M->matvec_down(x, y); }
    /// CORALean's Krylov.quadBoundUp of the matrix, formed on the first call.
    double quad_bound() const {
        if (!quad_) {
            quad_ = M->quad_bound_up();
        }
        return *quad_;
    }
    /// A certified Lyapunov weight of the matrix, solved and checked on the first call (see
    /// priv_krylov_lyapunov.cpp); `ok` is false if the check fails. Where e^{tA} does not decay
    /// the growth of the weight is for the horizon of the first call.
    const LyapunovCertificate &lyapunov(double horizon) const;
};

/// The products of the state matrix of the system: the sparse A, or the dense one on the host.
HostMatVec priv_state_matvec(const LinearSys &sys);

/// The squarings of the exponential in the bound of the order test (CORALean's default).
inline constexpr int kKrylovSquarings = 10;

/// The most passes of Arnoldi that one restart window of a trajectory may take.
inline constexpr int64_t kKrylovMaxOrder = 400;

/// The most passes of a window of the sound reach (tuning): entry (l, 1) of the Hessenberg matrix's
/// powers is 0 up to the power l - 2, so the correction series, whose stop looks at every entry,
/// does not stop before its last order for much larger windows (HEAT03: none at order 155).
inline constexpr int64_t kKrylovReachMaxOrder = 60;


// The float Arnoldi iteration and its error bound -------------------------------------------------

/// The Arnoldi data of the start vector c: v(1), ..., v(k+1) in V, column j of H, the residuals.
struct ArnoldiFloat {
    std::vector<double> c;
    double nu = 0;
    std::vector<std::vector<double>> V, H;
    std::vector<double> residual;
    int64_t passes() const { return int64_t(H.size()); }
};

/// The state before the first pass: nu = priv_krylov_start_norm(c) and v(1) = c / nu
/// (Krylov.step_arnoldiStart); the error bound holds for every nu.
ArnoldiFloat priv_arnoldi_start(const std::vector<double> &c);

/// Runs the passes until `passes` are made (Krylov.step_arnoldiPass), the residual of each column
/// on the way; a pass at a zero vector is exact and skips the product.
void priv_arnoldi_extend(ArnoldiFloat &state, const HostMatVec &A, int64_t passes,
                         double breakdown);

/// The Euclidean norm from above: the machine's root of the sum of squares (Float.normUp).
double priv_krylov_norm_up(const std::vector<double> &x);

/// The scale of a start vector (Krylov.startNormFloat): |x|, or m |x / m| with the largest
/// magnitude m where the squares underflow to 0, or 1 for x = 0.
double priv_krylov_start_norm(const std::vector<double> &x);

/// Krylov.quadBoundUp of the leading k x k block of the Hessenberg matrix of the state.
double priv_hessenberg_quad_bound(const ArnoldiFloat &state, int64_t k);

/// Krylov.errorBoundFloat of the first k passes as a function of the time: mu, the residuals' share
/// and the start error are formed once, the decay product per time.
class KrylovBoundFn {
  public:
    KrylovBoundFn(const ArnoldiFloat &state, double mu_A, int64_t k);
    /// The growth rate max(0, mu_A, mu_T).
    double mu() const { return mu_; }
    /// The bound of ||e^{tA}c - nu V_k e^{tT_k} e_1|| over [0, t].
    double at(double t) const;
    /// Krylov.orderOkFloat: 1 <= k, t mu within the range of the exponential, the bound <= tol.
    bool ok(double t, double tol, int q) const;

  private:
    const ArnoldiFloat &s_;
    int64_t k_;
    double mu_ = 0, wn_ = 0, share_ = 0, rho_ = 0;
};

/// Krylov.errorBoundFloat: the bound over [0, t] for the first k passes, q squarings of exp.
double priv_krylov_error_bound(const ArnoldiFloat &state, double mu_A, int64_t k, double t, int q);

/// Krylov.orderOkFloat: 1 <= k, t mu within the range of the exponential, the bound <= tol.
bool priv_krylov_order_ok(const ArnoldiFloat &state, double mu_A, int64_t k, double t, double tol,
                          int q);


// The order of a subspace -------------------------------------------------------------------------

/// What the order search of Krylov.subspaceFloat found: the Arnoldi data, the bound, whether ok.
struct KrylovSearch {
    ArnoldiFloat state;
    int64_t order = 0;
    bool ok = false;
    double bound = 0;
};

/// The order search of Krylov.subspaceFloat on c: from k0, up by `step` (to n) while the bound at
/// tf exceeds tol, at most `fuel` times; q squarings of exp, `breakdown` the happy-breakdown limit.
KrylovSearch priv_krylov_search(const HostMatVec &A, const std::vector<double> &c, int64_t k0,
                                int64_t step, double tf, double tol, int64_t fuel, int q,
                                double breakdown);

/// The first k vectors V (n, k) and columns H (k, k) of the iteration, row-major on the host.
std::pair<std::vector<double>, std::vector<double>> priv_krylov_basis(const ArnoldiFloat &s,
                                                                      int64_t n, int64_t k);


// The Lyapunov weight of the carried error --------------------------------------------------------

/// Krylov.lyapunovCertificateFloat of the square sparse A with the weight P of A - growth I and
/// the factor L of P - aI (row-major n x n, any origin: checked, not trusted), at nearest.
LyapunovCertificate priv_lyapunov_certificate(const SparseMatrix &A, const std::vector<double> &P,
                                              const std::vector<double> &L, double a,
                                              double growth = 0);

/// What the solve of the weight produced: P (row-major, symmetric), a factor L of P - aI, a, and
/// the growth of the matrix A - growth I that P belongs to.
struct LyapunovWeight {
    std::vector<double> P, L;
    double a = 0, growth = 0;
};

/// How the weight A'P + PA = -I is solved: by the matrix sign function iteration (matrix products,
/// all threads) in single or in double precision, or by Bartels-Stewart on the real Schur form (one
/// thread, slower, more robust).
enum class LyapunovMethod { sign_single, sign, schur };

/// The weight of the stable A - growth I by the method: for the Schur form P is symmetrized and
/// P - aI factored by Cholesky with a just below the smallest eigenvalue (empty if there is none).
LyapunovWeight priv_lyapunov_solve(const SparseMatrix &A, LyapunovMethod method, double growth = 0);

/// Calls accept(method, growth) with the proposals for a weight of A until one is accepted:
/// growth 0, and where that has none max(0, spectral abscissa) + 1 / horizon.
void priv_lyapunov_propose(const SparseMatrix &A, double horizon,
                           const std::function<bool(LyapunovMethod, double)> &accept);

/// Krylov.restartedErrorBoundFloat step by step: the 2-norm error of restarted windows in the
/// weight of an accepted certificate, beta_{j+1} = e^{rate dt_j} beta_j + sqrt(upper) eps_j, at
/// nearest.
class RestartedBound {
  public:
    explicit RestartedBound(const LyapunovCertificate &c);
    /// Whether the weight is accepted.
    bool accepted() const { return c_.ok; }
    /// Krylov.windowErrorOkFloat for the next window: the weight is accepted, and the lengths of
    /// the windows so far and of this one are in the range of the exponential; window_bound is a
    /// certificate only then.
    bool windows_ok(double length) const;
    /// beta after the window of length dt with the local 2-norm error eps.
    void step(double dt, double eps);
    /// The bound after the windows so far: beta / sqrt(lower), rounded up.
    double bound() const;
    /// The bound at every time of the next window of the length and the local error eps: the
    /// growth of beta within it counts, a decay does not.
    double window_bound(double length, double eps) const;
    /// Krylov.carryMinFloat: min(g, bound), both bound the same error (NaN: g + bound).
    static double carry_min(double g, double bound);

  private:
    LyapunovCertificate c_;
    double root_ = 0, scale_ = 0, beta_ = 0;
    bool ranges_ = true; ///< the windows so far are in the range of the exponential
};


// Restart windows ---------------------------------------------------------------------------------

/// One restart window of e^{tA} v: its subspace, the steps it is valid for, and the error bound
/// of |s| V e^{tT} e_1 against the true trajectory at every time of it (earlier windows included).
struct KrylovWindow {
    Tensor V, H;
    double norm = 0;
    int64_t order = 0, steps = 0;
    double error = 0;
    std::vector<double> V_host, H_host; ///< V (n, k) and H (k, k) row-major on the host
};

/// One window's carry in the weight: the window length, the local 2-norm error, the Gershgorin
/// carry g = e^{dt mu_A} E_prev + eps, the weighted bound and the smaller of the two.
struct KrylovCarry {
    double length = 0, local = 0, gershgorin = 0, bound = 0, carry = 0;
    double transition = 0; ///< the local error plus the start's: what the weight carries on
};

/// The windows of e^{tA} v over `steps` steps of `time_step`, one after the other (see
/// priv_krylov_windows.cpp): each restarts Arnoldi from the approximate state at its start.
class KrylovWindows {
  public:
    KrylovWindows(HostMatVec A, std::vector<double> v, double time_step, int64_t steps, double tol,
                  int krylov_step, int64_t first_order, const Tensor &like,
                  int64_t max_order = kKrylovMaxOrder);
    bool done() const { return done_ >= steps_; }
    /// The next window; fails with not_converged if not even one step meets the tolerance.
    KrylovWindow next();
    /// Whether the error is carried in a Lyapunov weight (also), and the certificate that was
    /// tried (none if the Gershgorin carry could not matter over the horizon).
    bool weighted() const { return weighted_.has_value(); }
    const std::optional<LyapunovCertificate> &certificate() const { return certificate_; }
    /// The carries of the windows so far (empty without the weight), for the oracle test.
    const std::vector<KrylovCarry> &carries() const { return carries_; }
    /// Whether every window so far passed LinearSys.step_verifyKrylovWindowFloat's range checks;
    /// a window that did not is still returned (tuning), but certifies nothing.
    bool sound() const { return sound_; }

  private:
    HostMatVec A_;
    std::vector<double> start_;
    double dt_, tol_, mu_A_, error_ = 0;
    std::optional<RestartedBound> weighted_;
    std::optional<LyapunovCertificate> certificate_;
    std::vector<KrylovCarry> carries_;
    bool sound_ = true;
    int64_t steps_, done_ = 0, first_order_;
    int step_;
    int64_t max_order_;
    Tensor like_;
};


// The exponential ---------------------------------------------------------------------------------

/// e^M of the projected Krylov exponentials (krylov_subspace): Tensor::expm.
Tensor priv_krylov_expm(const Tensor &M);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
