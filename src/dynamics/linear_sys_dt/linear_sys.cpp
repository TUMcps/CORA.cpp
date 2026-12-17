// linear_sys - the continuous-time linear system that a discrete-time one samples
//
//           x' = A x + B u,   y = C x,   with   e^{[A B; 0 0] dt} = [A_d B_d; 0 I]
//
// The inverse of LinearSys::linear_sys_dt: A and B are the first rows of the principal matrix
// logarithm of [A_d B_d; 0 I], divided by dt (Van Loan's block exponential read backwards), so the
// sampled system is this one up to rounding; C is kept. The logarithm is computed by inverse
// scaling and squaring [1]: Denman-Beavers square roots until the matrix is near the identity, then
// the series of log(I + X), multiplied back. It is real where A_d has no eigenvalue on the closed
// negative real axis. LinearSys has no offsets, feedthrough, disturbance or noise. A single
// system. Raises Error::not_supported if c, D, k, E or F is present and not zero, or A_d has no
// real logarithm (an eigenvalue on the closed negative real axis: the square roots do not
// converge).
//
// Syntax:
//           LinearSys sys = sys_dt.linear_sys();
//
// Inputs:
//           sys_dt - a linear discrete-time system, the matrices A_d and B_d sampled with dt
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
// Last update:   ---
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


// Checks ------------------------------------------------------------------------------------------

/// Raises if a part that LinearSys lacks is present and not zero.
void aux_check_absent(const std::optional<Tensor> &part, const char *name) {
    if (part && part->abs().sum().item() != 0.0) {
        CORA_FAIL(Error::not_supported,
                  std::string("LinearSys has no ") + name + ": the system must have none");
    }
}

/// Raises if the inputs of LinearSysDT::linear_sys are wrong.
void aux_check_inputs(const LinearSysDT &self) {
    if (!(self.A().ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("a single system, not a batch"));
    }
    aux_check_absent(self.c(), "state offset c");
    aux_check_absent(self.D(), "feedthrough D");
    aux_check_absent(self.k(), "output offset k");
    aux_check_absent(self.E(), "disturbance matrix E");
    aux_check_absent(self.F(), "noise matrix F");
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearSys LinearSysDT::linear_sys() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }
    // 1. the numbers of states and inputs, and B_d ((n, 0) without inputs)
    const int64_t n = dim(), m = B_ ? B_->shape()[1] : 0;
    const Tensor B = B_ ? *B_ : A_.zeros_like(Shape{n, 0});
    // 2. the block matrix [A_d B_d; 0 I] of the sampling
    const Tensor top = Tensor::concat({A_, B}, 1);
    const Tensor bottom = Tensor::concat({A_.zeros_like(Shape{m, n}), A_.eye_like(m)}, 1);
    const Tensor M = Tensor::concat({top, bottom}, 0);
    // 3. its principal logarithm, real only without eigenvalues on the closed negative real axis
    const std::optional<Tensor> L = aux_logm(M);
    // 4. none: no continuous-time system samples to this one
    if (!L) {
        CORA_FAIL(Error::not_supported,
                  std::string("A has no real matrix logarithm (an eigenvalue on the closed "
                              "negative real axis): no continuous-time system samples to it"));
    }
    // 5. the first rows over dt: A and B
    const Tensor first = L->slice(0, 0, n) * (1.0 / time_step());
    return LinearSys(first.slice(1, 0, n), first.slice(1, n, n + m), C_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
