// trajectory_error - the error of the linearized trajectories of x' = A x + u over a time interval
//
// The trajectory x(t) = e^{A t} x0 + (integral_0^t e^{A s} ds) u from x0 is compared with the
// constant flow y(t) = x0 + (A x0 + b) t, where b is the input that makes y exact at t_c for the
// center of R0. The error x(t) + t f1 - (y(t) + t f2), t in [t_min, t_max], is enclosed by the
// Taylor series, whose time powers range over [t_min^i, t_max^i], and by its remainder at t_max
// (expm_remainder). For x0 in R0 it lies in the zonotope E_err; along the normal n of a halfspace
// it is n' (x(t) + t f1 - y(t) - t f2) = c' x0 - d for every x0, with one c in c_tilde and one d
// in d_tilde.
//
// The terms of E_err share one time where they share it in the series, and the box of the
// remainders has one generator per axis. A single system.
//
// Raises Error::wrong_value if A is a batch of matrices, order < 1, t_min < 0, t_min > t_max, or f
// has not one or two entries; Error::dimension_mismatch if R0, f, u or n do not have the dimension
// dim.
//
// Syntax:
//           TrajectoryError e = sys.trajectory_error(f, u, R0, t_min, t_max, t_c, order, n);
//
// Inputs:
//           sys - a linear system, A a single matrix (dim, dim)
//           f - the flows f1 and f2 that x and y follow in addition, a list of two vectors (dim);
//             a list of one vector counts for both
//           u - the constant input (dim)
//           R0 - the initial set, a zonotope of dimension dim
//           t_min - the start of the time interval, at least 0
//           t_max - the end of the time interval, at least t_min
//           t_c - the expansion point
//           order - the number of terms of the series, at least 1
//           n - the normal vector of the halfspace (dim)
//
// Outputs:
//           e.error - the error set E_err, a zonotope of dimension dim
//           e.c_tilde - the box of the coefficient c, of dimension dim
//           e.d_tilde - the interval of the offset d, of dimension 1
//
// See also: homogeneous_solution, expm_remainder

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       06-November-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSys/trajectoryError.m
// CORALean: HybridDynamics/Operations/TrajectoryErrorFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Numbers in an interval --------------------------------------------------------------------------

/// The numbers in [low, high].
struct Span {
    double low, high;
};

/// Every s Z for one s in [t.low, t.high]: the middle m of t times Z, and [-1, 1] times the radius
/// r of t times Z, as the center m c and the generators m G, r c and r G.
Zonotope aux_scale(const Zonotope &Z, const Span &t) {
    const double m = 0.5 * (t.low + t.high), r = std::max(t.high - m, m - t.low);
    const Tensor &c = Z.center(), &G = Z.generators();
    return {c * m, Tensor::concat({G * m, (c * r).expand_dims(-2), G * r}, -2)};
}

/// The interval t times the values v, entry by entry: the lower and the upper ends.
std::pair<Tensor, Tensor> aux_ends(const Tensor &v, const Span &t) {
    const Tensor a = v * t.low, b = v * t.high;
    return {a.minimum(b), a.maximum(b)};
}


// The series --------------------------------------------------------------------------------------

/// The powers and the matrices of the series: t^(m+1) over the time interval and at t_c, and
/// A^(m+1) and A^(m+2) over (m + 2)!, for m = 0, 1, ...
struct Terms {
    std::vector<Span> time;     ///< t^(m+1), one more than the matrices
    std::vector<Span> moved;    ///< t^(m+1) - t_c^(m+1)
    std::vector<double> center; ///< t_c^(m+1)
    std::vector<Tensor> state;  ///< A^(m+2) / (m+2)!, for m = 0 .. order-2
    std::vector<Tensor> input;  ///< A^(m+1) / (m+2)!, for m = 0 .. order-1
};

Terms aux_terms(const Tensor &A, double t_min, double t_max, double t_c, int order) {
    Terms s;
    double low = t_min, high = t_max, mid = t_c, factorial = 1;
    Tensor power = A;
    for (int m = 0; m < order; ++m) {
        s.time.push_back({low, high});
        s.moved.push_back({low - mid, high - mid});
        s.center.push_back(mid);
        factorial *= m + 2;
        s.input.push_back(power * (1 / factorial));
        power = A.matmul(power);
        if (m + 1 < order) {
            s.state.push_back(power * (1 / factorial));
        }
        low *= t_min;
        high *= t_max;
        mid *= t_c;
    }
    return s;
}

/// What the bounds of the remainder of the series, |R(t)| <= W for t in [0, t_max], make of the
/// start and of the input.
struct Remainder {
    Tensor W;     ///< the bound of the entries
    Tensor input; ///< that of the solution of the input, W t_max |u|
};


// The three outputs -------------------------------------------------------------------------------

/// The error set: the series over the time interval, the gap f1 - f2 of the flow, and the box of
/// the remainders.
Zonotope aux_error(const Terms &s, const Remainder &r, const Zonotope &R0, const Tensor &u,
                   const Tensor &gap) {
    const int64_t n = u.size(0);
    const Tensor none = u.zeros_like({0, n});
    const Zonotope start(R0.center(), none), centered(u.zeros_like(), R0.generators());
    // 1. the terms of the start, from the square of A on, and those of the input
    Zonotope state(u.zeros_like(), none), input = state;
    for (std::size_t m = 0; m < s.state.size(); ++m) {
        const Zonotope moved = aux_scale(centered, s.time[m]).plus(aux_scale(start, s.moved[m]));
        state = state.plus(moved.linear_map(s.state[m]));
    }
    for (std::size_t m = 0; m < s.input.size(); ++m) {
        input = input.plus(aux_scale(Zonotope(u, none), s.moved[m]).linear_map(s.input[m]));
    }
    // 2. all of it times one time of the interval
    const Zonotope series = aux_scale(state.plus(input).plus(Zonotope(gap, none)), s.time[0]);
    // 3. the box of the remainders
    const Interval box = R0.interval();
    const Tensor reach = box.inf().abs().maximum(box.sup().abs()).expand_dims(-1);
    const Tensor radius = r.W.matmul(reach) + r.input;
    return series.plus(Zonotope(u.zeros_like(), u.eye_like(n).multiply(radius)));
}

/// The bounds of n' (e^{A t} - I - A t): the error along n is this times the start, less the
/// offset.
Interval aux_coefficient(const Terms &s, const Remainder &r, const Tensor &n_row) {
    Tensor low = n_row.zeros_like(), high = low;
    for (std::size_t m = 0; m < s.state.size(); ++m) {
        const auto [a, b] = aux_ends(n_row.matmul(s.state[m]), s.time[m + 1]);
        low = low + a;
        high = high + b;
    }
    const Tensor rest = n_row.abs().matmul(r.W);
    return {(low - rest).squeeze(-2), (high + rest).squeeze(-2)};
}

/// The bounds of the offset: -n' times the error from the start 0.
Interval aux_offset(const Terms &s, const Remainder &r, const Tensor &n_row, const Tensor &c0,
                    const Tensor &u, const Tensor &gap) {
    // 1. the terms of the expansion point c0, those of the input and the gap of the flow
    const Tensor zero = n_row.zeros_like({1, 1});
    Tensor of_start = zero, low = zero, high = zero;
    for (std::size_t m = 0; m < s.state.size(); ++m) {
        of_start = of_start + n_row.matmul(s.state[m]).matmul(c0.expand_dims(-1)) * -s.center[m];
    }
    for (std::size_t m = 0; m < s.input.size(); ++m) {
        const auto [a, b] =
            aux_ends(n_row.matmul(s.input[m]).matmul(u.expand_dims(-1)), s.moved[m]);
        low = low + a;
        high = high + b;
    }
    const Tensor flow = n_row.matmul(gap.expand_dims(-1));
    // 2. all of it times one time of the interval, and the remainder of the input
    const Tensor lower = aux_ends(of_start + low + flow, s.time[0]).first;
    const Tensor upper = aux_ends(of_start + high + flow, s.time[0]).second;
    const Tensor rest = n_row.abs().matmul(r.input);
    return {((upper + rest) * -1.0).squeeze(-1), ((lower - rest) * -1.0).squeeze(-1)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::trajectory_error are wrong.
void aux_check_inputs(const LinearSys &self, int order, double t_min, double t_max,
                      const std::vector<Tensor> &f, const Zonotope &R0, const Tensor &u,
                      const Tensor &n) {
    if (!(self.A().ndim() == 2 && order >= 1 && t_min >= 0 && t_min <= t_max)) {
        CORA_FAIL(Error::wrong_value, std::string("needs a single system, order >= 1 and "
                                                  "0 <= t_min <= t_max"));
    }
    if (!(f.size() == 1 || f.size() == 2)) {
        CORA_FAIL(Error::wrong_value, std::string("f holds one or two flow values"));
    }
    const std::vector<int64_t> vec{self.dim()};
    if (!(R0.dim() == self.dim() && u.shape() == vec && n.shape() == vec && f[0].shape() == vec &&
          f.back().shape() == vec)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "R0, f, u and n must match the " + std::to_string(self.dim()) +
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

    // 1. the powers of the time and of A
    const Terms terms = aux_terms(A(), t_min, t_max, t_c, order);
    // 2. the bounds of the remainder of the series up to t_max
    const Tensor W = expm_remainder(t_max, order).sup();
    const Remainder remainder{W, (W * t_max).matmul(u.abs().expand_dims(-1))};
    // 3. the error set, and the error along the normal
    const Tensor gap = f[0] - f.back(), n_row = n.expand_dims(-2);
    return {aux_error(terms, remainder, R0, u, gap), aux_coefficient(terms, remainder, n_row),
            aux_offset(terms, remainder, n_row, R0.center(), u, gap)};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
