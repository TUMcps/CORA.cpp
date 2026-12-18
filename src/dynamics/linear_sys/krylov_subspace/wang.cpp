// wang - the Krylov subspace of a vector by the integral estimate of Wang and Ye
//
// The error of |v| V e^{H t} e_1 against e^{A t} v at the final time t_f is estimated, for the
// order k of the subspace, by |v| h(k+1, k) times the integral over [0, t_f] of |e_k' e^{H t} e_1|
// e^{mu (t_f - t)} dt [1], where mu = lambda_max((A + A')/2) bounds the growth of the system from
// above; the integral is the sum over the grid of the time step at its right end points, so the
// estimate is an estimate and not a bound. The order grows by krylov_step from first_order until
// the estimate is at most krylov_error. Raises Error::dimension_mismatch if v does not fit the
// system, Error::wrong_value if krylov_step < 1, krylov_error < 0, or time_step or t_final is not
// positive. The arithmetic is in double precision.
//
// Syntax:
//           KrylovBasis B = krylov_subspace::wang(sys, v, first_order, options);
//
// Inputs:
//           sys - the system, whose A is only multiplied
//           v - the vector (n)
//           first_order - the order where the search starts
//           options - the time grid and the growth:
//             time_step - the step of the grid, positive
//             t_final - the final time, positive
//             krylov_error - the tolerance of the estimate; default: numerics::kKrylovError
//             krylov_step - how much the order grows per try, at least 1; default: 20
//
// Outputs:
//           B - the basis, Hessenberg matrix, |v|, order, estimate, and whether it is within the
//             tolerance
//
// See also: saad, exponential, alg::Krylov
//
// References:
//    [1] H. Wang, Q. Ye. "Error bounds for the Krylov subspace methods for computations of matrix
//        exponentials", SIAM Journal on Matrix Analysis and Applications 38(1), 2017.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_individual_Wang.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/krylov_subspace.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/krylov_subspace/private/priv_search.h"
#include "dynamics/linear_sys/private/priv_krylov.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace cora::dynamics::krylov_subspace {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The estimate ------------------------------------------------------------------------------------

/// The estimate of Wang and Ye for the order k (see the file); infinite if e^{tH} overflows.
CORA_FROM_NUMBERS double aux_estimate(double nu, const std::vector<double> &H, double h_last,
                                      int64_t k, const HostMatVec &A, const Options &o) {
    // 1. the grid of the time step to the final time
    const auto steps = int64_t(std::ceil(o.t_final / o.time_step));
    const Tensor Hm = Tensor::from_data(H, Shape{k, k});
    const double mu = A.quad_bound();
    // 2. the sum of |e_k' e^{tH} e_1| e^{mu (t_f - t)} dt over the right end points
    double integral = 0;
    for (int64_t i = 1; i <= steps; ++i) {
        const double t = std::min(double(i) * o.time_step, o.t_final);
        const std::vector<double> E = priv_krylov_expm(Hm * t).data();
        const double h = E[size_t((k - 1) * k)];
        if (!std::isfinite(h)) {
            return std::numeric_limits<double>::infinity();
        }
        integral += std::abs(h) * std::exp(mu * (o.t_final - t)) * o.time_step;
    }
    // 3. the estimate
    return nu * h_last * integral;
}

} // namespace


// ===========================================  MAIN  =========================================== //

KrylovBasis wang(const LinearSys &sys, const Tensor &v, int64_t first_order,
                 const Options &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_options(options);
    }

    // 1. the vector on the host
    const std::vector<double> host = priv_host_vector(v, sys.dim());
    // 2. the estimate of Wang and Ye
    const Estimate estimate = [&](double nu, const std::vector<double> &H, double h_last, int64_t k,
                                  const HostMatVec &A) {
        return aux_estimate(nu, H, h_last, k, A, options);
    };
    // 3. its search
    return priv_search(priv_state_matvec(sys), host, first_order, options.krylov_step,
                       options.krylov_error, estimate, v);
}

} // namespace cora::dynamics::krylov_subspace

// ---------------------------------------  END OF CODE  ---------------------------------------- //
