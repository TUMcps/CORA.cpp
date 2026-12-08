// data_points - the pairs of successive states of trajectories, with their inputs and derivatives
//
// Every time point but the last of every trajectory gives one row: the state, its successor, the
// input at that point and, if asked, the derivative, by a forward difference at the first time
// point, a backward one at the last and central ones between (CORA's aux_derivative). The
// differences are one matrix of weights on the time axis, so they run on the device of the data.
//
// Syntax:
//           P = T.data_points();
//           P = T.data_points(false);
//
// Inputs:
//           T - trajectories with states x of one realization each
//           derivatives - whether to compute dx
//
// Outputs:
//           P - x, x_next, dx, u as rows (M (K - 1), .)
//
// See also: uniform_time_step

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Laura Luetzow
// CORA: global/classes/@trajectory/getDataPoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The weights (K, K) of the finite differences at the times t.
std::vector<double> aux_differences(const std::vector<double> &t) {
    const std::size_t K = t.size();
    std::vector<double> D(K * K, 0.0);
    for (std::size_t i = 0; i < K; ++i) {
        // forward at the first point, backward at the last, central between
        const std::size_t lo = i == 0 ? 0 : i - 1, hi = i + 1 == K ? i : i + 1;
        const double span = t[hi] - t[lo];
        D[i * K + hi] += 1.0 / span;
        D[i * K + lo] -= 1.0 / span;
    }
    return D;
}


/// The derivatives of the states x (M, K, n) at the points but the last, as (N, n): finite
/// differences over the time points t.
Tensor aux_derivatives(const Tensor &x, const std::vector<double> &t, int64_t N) {
    const int64_t K = x.shape()[1], n = x.shape()[2];
    const Tensor D = Tensor::like(x, aux_differences(t), {K, K});
    return D.matmul(x).slice(1, 0, K - 1).reshape(Shape{N, n});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Trajectory::data_points are wrong.
void aux_check_inputs(const std::optional<Tensor> &x, int64_t K, int64_t S, bool derivatives,
                      const std::vector<double> &t) {
    if (!(x && x->shape()[2] == K && K >= 2)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("data_points: needs the states at two or more time points"));
    }
    if (!(S == 1)) {
        CORA_FAIL(
            Error::not_supported,
            std::string("data_points: trajectories with more than one realization (n_s > 1)"));
    }
    if (!(!derivatives || int64_t(t.size()) == K)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("data_points: the derivatives need the time points"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

DataPoints Trajectory::data_points(bool derivatives) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x_, K_, S_, derivatives, t_);
    }

    // 1. state dimension and number of points
    const int64_t n = x_->shape()[3], N = M_ * (K_ - 1);
    // 2. the states as (M, K, n)
    const Tensor x = x_->reshape(Shape{M_, K_, n});
    // 3. the data points
    DataPoints P;
    // 4. the states but the last
    P.x = x.slice(1, 0, K_ - 1).reshape(Shape{N, n});
    // 5. their successors
    P.x_next = x.slice(1, 1, K_).reshape(Shape{N, n});
    // 6. derivatives by finite differences
    if (derivatives) {
        P.dx = aux_derivatives(x, t_, N);
    }
    // 7. the inputs but the last
    if (u_) {
        P.u = u_->slice(1, 0, K_ - 1).reshape(Shape{N, u_->shape()[2]});
    }
    // 8. the data points
    return P;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
