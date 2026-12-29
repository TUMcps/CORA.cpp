// linear_sys - the continuous-time linear system that a discrete-time one samples
//
//           x' = A x + B u + c + E w   with   e^{[A M; 0 0] dt} = [A_d M_d; 0 I],  M = [B c E]
//
// The inverse of LinearSys::linear_sys_dt: A, B, c and E are the first rows of the principal matrix
// logarithm of [A_d B_d c_d E_d; 0 I], divided by dt (Van Loan's block exponential read backwards),
// so the sampled system is this one up to rounding; C, D, k and F are kept. The logarithm is
// computed by inverse scaling and squaring [1]: Denman-Beavers square roots until the matrix is
// near the identity, then the series of log(I + X), multiplied back. It is real where A_d has no
// eigenvalue on the closed negative real axis. A single system. Raises Error::not_supported if A_d
// has no real logarithm (an eigenvalue on the closed negative real axis: the square roots do not
// converge).
//
// Syntax:
//           LinearSys sys = sys_dt.linear_sys();
//
// Inputs:
//           sys_dt - a linear discrete-time system, the matrices sampled with dt
//
// Outputs:
//           sys - the linear system whose sampling is sys_dt; without B_d, its B has no columns
//
// See also: LinearSys::linear_sys_dt
//
// References:
//    [1] S. H. Cheng, N. J. Higham, C. S. Kenney, A. J. Laub. "Approximating the logarithm of a
//        matrix to specified accuracy", SIAM J. Matrix Anal. Appl. 22(4), 2001, pp. 1112-1125.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSysDT/linearSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/dynamics/private/priv_linear_terms.h"
#include "dynamics/linear_sys/private/priv_sampled_distance.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The matrix logarithm ----------------------------------------------------------------------------

/// The 1-norm of M - I: the largest column sum of the absolute entries.
double aux_distance_to_identity(const Tensor &M) {
    return (M - M.eye_like(M.shape()[0])).abs().sum(0).max().item();
}

/// The principal square root by the Denman-Beavers iteration; none if it does not converge.
std::optional<Tensor> aux_sqrtm(const Tensor &M) {
    Tensor Y = M, Z = M.eye_like(M.shape()[0]);
    for (int i = 0; i < 100; ++i) {
        const Tensor Y_next = (Y + Z.inv()) * 0.5;
        Z = (Z + Y.inv()) * 0.5;
        const double change = (Y_next - Y).abs().sum(0).max().item();
        const double size = Y_next.abs().sum(0).max().item();
        Y = Y_next;
        if (!std::isfinite(change)) {
            return std::nullopt;
        }
        if (change <= 10 * machine_eps(M.dtype()) * size) {
            return Y;
        }
    }
    return std::nullopt;
}

/// The principal logarithm of M: square roots until ||M - I|| <= 1/4, the series of log(I + X)
/// up to the term below the rounding, times 2^s. None where it is not real.
std::optional<Tensor> aux_logm(const Tensor &M) {
    Tensor X = M;
    int s = 0;
    while (aux_distance_to_identity(X) > 0.25) {
        const std::optional<Tensor> root = aux_sqrtm(X);
        if (!root || ++s > 60) {
            return std::nullopt;
        }
        X = *root;
    }
    // log(I + E) = E - E^2/2 + E^3/3 - ..., ||E|| <= 1/4: 0.25^k / k < 1e-17 for k > 26
    const Tensor E = X - X.eye_like(X.shape()[0]);
    Tensor power = E, sum = E;
    for (int k = 2; k <= 30; ++k) {
        power = power.matmul(E);
        sum = sum + power * ((k % 2 == 0 ? -1.0 : 1.0) / k);
    }
    return sum * std::ldexp(1.0, s);
}

/// The first rows (n, n + q) of the principal logarithm of [A M; 0 I] for the matrix [A M]
/// (n, n + q), real only without eigenvalues on the closed negative real axis.
Tensor aux_log_rows(const Tensor &top) {
    const int64_t n = top.shape()[0], q = top.shape()[1] - n;
    const Tensor bottom = Tensor::concat({top.zeros_like(Shape{q, n}), top.eye_like(q)}, 1);
    const std::optional<Tensor> L = aux_logm(Tensor::concat({top, bottom}, 0));
    // none: no continuous-time system samples to this one
    if (!L) {
        CORA_FAIL(Error::not_supported,
                  std::string("A has no real matrix logarithm (an eigenvalue on the closed "
                              "negative real axis): no continuous-time system samples to it"));
    }
    return L->slice(0, 0, n);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSysDT::linear_sys are wrong.
void aux_check_inputs(const LinearSysDT &self) {
    if (!(self.A().ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("a single system, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearSys LinearSysDT::linear_sys() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the terms of the state [A_d M_d] ((n, 0) for B without inputs)
    const std::optional<Tensor> B = B_ ? B_ : std::optional(A_.zeros_like(Shape{dim(), 0}));
    const LinearTerms terms{B, c_, C_, D_, k_, E_, F_};
    // 2. the first rows of the principal logarithm of [A_d M_d; 0 I], over the sampling time
    const Tensor first = aux_log_rows(priv_state_matrix(A_, terms)) * (1.0 / time_step());
    // the sampled matrices of the result are proven within rounding errors of the given ones
    const Tensor sampled = priv_state_matrix(A_, terms);
    priv_check_sampled(first.slice(1, 0, dim()), first.slice(1, dim(), first.size(1)), time_step(),
                       sampled, "linear_sys");
    // 3. the terms A, B, c and E
    const StateTerms parts = priv_split_state_matrix(first, terms);
    // 4. the continuous-time system
    return LinearSys(parts.A, parts.B, parts.c, C_, D_, k_, parts.E, F_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
