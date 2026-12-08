// trajectory_error - the error of the linearized trajectories of x' = A x + u over a time interval
//
// The trajectory x(t) = e^{A t} x0 + (integral_0^t e^{A s} ds) u for x0 in R0 is expanded around
// t_c. The terms i >= 2 of the Taylor series, with the time powers over the interval [t_min, t_max]
// enclosed by [t_min^i, t_max^i], the remainder of the series (expm_remainder at t_max, applied to
// R0 and to t_max u) and the gap f1 - f2 of the flow at the start and at the end of the interval,
// scaled by the time interval, add up to the zonotope E_err. For the halfspace with the normal n
// the terms contribute the interval c_tilde, the coefficient n' A_tilde, and d_tilde = -n' u_tilde.
// A single system.
//
// Syntax:
//           TrajectoryError e = sys.trajectory_error(f, u, R0, t_min, t_max, t_c, order, n);
//
// Inputs:
//           sys - a linear system, A a single matrix (dim, dim)
//           f - the flow at the start and at the end of the interval, a list of two vectors (dim);
//             a list of one vector counts for both
//           u - the constant input (dim)
//           R0 - the initial set, a zonotope of dimension dim
//           t_min - the start of the time interval
//           t_max - the end of the time interval, at least t_min
//           t_c - the expansion point
//           order - the number of terms of the series, at least 1
//           n - the normal vector of the halfspace (dim)
//
// Outputs:
//           e.error - the error set E_err, a zonotope of dimension dim
//           e.c_tilde - the interval of the coefficients c_tilde, of dimension dim
//           e.d_tilde - the interval of the offset d_tilde, of dimension 1
//
// Errors:
//           Error::wrong_value - a batch of matrices A, order < 1, t_min > t_max, or f has not one
//             or two entries
//           Error::dimension_mismatch - R0, f, u or n do not have the dimension dim
//
// See also: homogeneous_solution, expm_remainder

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSys/trajectoryError.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The scalar interval [mid - rad, mid + rad] times a zonotope: the center mid c, the generators
/// mid G, rad c and rad G.
Zonotope aux_scale(const Zonotope &Z, double mid, double rad) {
    const Tensor &c = Z.center(), &G = Z.generators();
    return {c * mid, Tensor::concat({G * mid, (c * rad).expand_dims(-2), G * rad}, -2)};
}


// Time powers -------------------------------------------------------------------------------------

/// The time powers t_min^i and t_max^i as midpoint and radius, for i = 1..order.
struct TimePowers {
    std::vector<double> mid, rad;
};

TimePowers aux_time_powers(double t_min, double t_max, int order) {
    TimePowers t;
    double low = t_min, high = t_max;
    for (int i = 1; i <= order; ++i) {
        t.mid.push_back(0.5 * (high + low));
        t.rad.push_back(0.5 * (high - low));
        low *= t_min;
        high *= t_max;
    }
    return t;
}


// The steps ---------------------------------------------------------------------------------------

/// The sets of the expansion: the start point, the centered set, the origin, the input as a point.
struct Sets {
    Zonotope x0, Y, origin, u_set;
};

/// The sets of the expansion of the initial set R0 and the input u.
Sets aux_sets(const Zonotope &R0, const Tensor &u, int64_t dim) {
    const Tensor &c0 = R0.center();
    return {Zonotope(c0, c0.zeros_like({0, dim})), Zonotope(c0.zeros_like(), R0.generators()),
            Zonotope(c0.zeros_like(), c0.zeros_like({0, dim})),
            Zonotope(u, u.zeros_like({0, dim}))};
}

/// The series past the linear term: for the set, the input and the offset.
struct Series {
    Zonotope E_err, E_err_u, u_tilde;
    Tensor c_center;
    std::vector<Tensor> c_generators;
};

/// The series of the expansion at t_c up to the order, over the time interval of t.
Series aux_series(const LinearSys &sys, const Sets &sets, const TimePowers &t, double t_c,
                  int order) {
    TaylorLinSys taylor(sys.A());
    // powers of the expansion point, t_c^i
    std::vector<double> tc(order + 1, 1.0);
    for (int i = 1; i <= order; ++i) {
        tc[i] = tc[i - 1] * t_c;
    }
    Series s{sets.origin, sets.origin, sets.origin, sys.A().zeros_like({sys.dim(), sys.dim()}), {}};
    double factorial = 1.0;
    for (int i = 1; i <= order; ++i) {
        factorial *= i;
        const Tensor Ai = taylor.Apower(i);
        // the terms of the linearization error start at the square of A
        if (i >= 2) {
            const Zonotope moved =
                aux_scale(sets.Y, t.mid[i - 2], t.rad[i - 2])
                    .plus(aux_scale(sets.x0, t.mid[i - 2] - tc[i - 1], t.rad[i - 2]));
            s.E_err = s.E_err.plus(moved.linear_map(Ai / factorial));
            s.u_tilde =
                s.u_tilde.plus(aux_scale(sets.x0, t.mid[0] * -tc[i - 1], t.rad[0] * -tc[i - 1])
                                   .linear_map(Ai / factorial));
            s.c_center = s.c_center + Ai * (t.mid[i - 1] / factorial);
            s.c_generators.push_back(Ai * (t.rad[i - 1] / factorial));
        }
        // the input enters from the first power on
        s.E_err_u = s.E_err_u.plus(aux_scale(sets.u_set, t.mid[i - 1] - tc[i], t.rad[i - 1])
                                       .linear_map(Ai / (factorial * (i + 1))));
    }
    s.E_err = aux_scale(s.E_err.plus(s.E_err_u), t.mid[0], t.rad[0]);
    s.u_tilde = s.u_tilde.plus(aux_scale(s.E_err_u, t.mid[0], t.rad[0]));
    return s;
}

/// The remainder of the series of e^{|A| t_max}, and the flow gap f1 - f2 scaled by the time
/// interval, enter the errors; returns the remainder.
Interval aux_remainders(const LinearSys &sys, Series &s, const Sets &sets, const Zonotope &R0,
                        const std::vector<Tensor> &f, const TimePowers &t, double t_max,
                        int order) {
    const Interval E = sys.expm_remainder(t_max, order);
    const Zonotope flow_gap((f[0] - f.back()), f[0].zeros_like({0, sys.dim()}));
    const Zonotope gap = aux_scale(flow_gap, t.mid[0], t.rad[0]);
    const Zonotope remainder_u = sets.u_set.linear_map(t_max * E);
    s.E_err = s.E_err.plus(R0.linear_map(E)).plus(remainder_u).plus(gap);
    s.u_tilde = s.u_tilde.plus(remainder_u).plus(gap);
    return E;
}

/// The errors with c_tilde = A_tilde' n (the center maps, each generator keeps its sign, the rest
/// adds up) and d_tilde, for the normal n as a column.
TrajectoryError aux_tilde(const Series &s, const Interval &E, const Tensor &n) {
    const Tensor n_col = n.expand_dims(-1);
    const Tensor center = s.c_center.matrix_transpose().matmul(n_col);
    Tensor radius = E.sup().matrix_transpose().matmul(n_col.abs());
    for (const Tensor &G : s.c_generators) {
        radius = radius + G.matrix_transpose().matmul(n_col).abs();
    }
    const Interval c_tilde{(center - radius).squeeze(-1), (center + radius).squeeze(-1)};
    const Interval d_tilde = (s.u_tilde.linear_map(n_col.matrix_transpose()) * -1.0).interval();
    return {s.E_err, c_tilde, d_tilde};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::trajectory_error are wrong.
void aux_check_inputs(const LinearSys &self, int order, double t_min, double t_max,
                      const std::vector<Tensor> &f, const Zonotope &R0, const Tensor &u,
                      const Tensor &n) {
    if (!(self.A().ndim() == 2 && order >= 1 && t_min <= t_max)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("trajectory_error: needs a single system, order >= 1 and "
                              "t_min <= t_max"));
    }
    if (!(f.size() == 1 || f.size() == 2)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("trajectory_error: f holds one or two flow values"));
    }
    const std::vector<int64_t> vec{self.dim()};
    if (!(R0.dim() == self.dim() && u.shape() == vec && n.shape() == vec && f[0].shape() == vec &&
          f.back().shape() == vec)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "trajectory_error: R0, f, u and n must match the " + std::to_string(self.dim()) +
                      " states, with u, n and f of shape (" + std::to_string(self.dim()) + ")");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Error of the trajectory -------------------------------------------------------------------------

TrajectoryError LinearSys::trajectory_error(const std::vector<Tensor> &f, const Tensor &u,
                                            const Zonotope &R0, double t_min, double t_max,
                                            double t_c, int order, const Tensor &n) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, order, t_min, t_max, f, R0, u, n);
    }

    // 1. the sets of the expansion: the centered set, the start point and the input as a point
    const Sets sets = aux_sets(R0, u, dim());
    // 2. the powers of the time interval
    const TimePowers t = aux_time_powers(t_min, t_max, order);
    // 3. the series past the linear term: for the set, the input and the offset
    Series series = aux_series(*this, sets, t, t_c, order);
    // 4. the remainder of the series, and the flow gap
    const Interval E = aux_remainders(*this, series, sets, R0, f, t, t_max, order);
    // 5. the errors for the normal as a column
    return aux_tilde(series, E, n);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
