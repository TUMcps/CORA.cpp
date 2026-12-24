// priv_batch_series - the series of a step of linear systems on tensors, one per member of a batch
//
// The search of an order goes over the orders once for all members: the mask `open` holds those
// that still search, a member that stops keeps its sums. Sums over an index are the backend's: on
// lean nested to the right. A comparison is false for a NaN, so such a member never
// stops and is reported as failed.
//
// Syntax:
//           BatchBall ball = priv_batch_exp_ball(A, s, dt);
//
// Inputs:
//           A - (..., n, n) system matrices
//           s - (..., n, 1) positive scales
//           dt - step size
//
// Outputs:
//           ball - the matrix D and the radius r of every member
//
// See also: priv_batch_series.h

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the float series of the sound steps for a batch
// CORA.cpp: coracpp/linearSys/reach_standard_sound
// CORALean: ContDynamics/LinearSys/MatExp/Operations/ExpBallFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_batch_series.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/linear_sys/private/priv_float_scalars.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The orders and the limits of priv_verify_exp_ball and priv_verify_correction.
constexpr int kHalvings = 1100; // the halving counts tried
constexpr int kFirstTaylor = 6; // the Taylor orders tried, from and to
constexpr int kLastTaylor = 60; //
constexpr double kTheta = 4.0;  // the balanced norm of A dt / 2^sigma at most
constexpr int kTolExp = -80;    // the remainder bound sought, 2^-80
constexpr int kFirstStop = 3;   // the first order at which a correction may stop
constexpr int kLastOrder = 74;  // the last order of a correction and of the input's solution
constexpr int kTightCap = 60;   // the order from which the input's stop asks for no remainder


// Masks and numbers -------------------------------------------------------------------------------

/// The members (..., 1, 1) where every entry of the mask is 1.
Tensor aux_all(const Tensor &mask) { return mask.min(-1, true).min(-2, true); }

/// a <= b, 0 where one of them is NaN.
Tensor aux_at_most(const Tensor &a, double b) { return a.scalar_op(Tensor::Binary::less_equal, b); }

/// 1 - mask.
Tensor aux_not(const Tensor &mask) { return 1.0 - mask; }

/// x / 2, NaN where the half is not a normal number or zero.
Tensor aux_half(const Tensor &x) {
    const Tensor r = x * 0.5;
    const Tensor normal =
        r.abs().scalar_op(Tensor::Binary::greater_equal, std::numeric_limits<double>::min());
    const Tensor zero = x.scalar_op(Tensor::Binary::equal, 0.0);
    const Tensor good = normal.multiply(r.isfinite()).maximum(zero);
    return Tensor::where(good, r, r.full_like(r.shape(), std::numeric_limits<double>::quiet_NaN()));
}

/// 0 per member, or NaN where an entry of M is not finite.
Tensor aux_width(const Tensor &M) {
    return priv_batch_exact((M.detach() * 0.0).sum(-1, true).sum(-2, true));
}

/// `next` where the mask (of the choices) is 1, else `last`.
Tensor aux_choose(const Tensor &mask, const Tensor &next, const Tensor &last) {
    return Tensor::where(priv_batch_like(mask, next), next, last);
}

/// The largest entry as an integer.
int aux_largest(const Tensor &orders) { return static_cast<int>(orders.max().item()); }


// The remainders ----------------------------------------------------------------------------------

/// The remainder of the series past an order for the norms nu (..., 1, 1): the bound nu^(k+1) /
/// (k+1)! * 2, the powers as a * (a * ...), each from the one before.
class Remainders {
  public:
    explicit Remainders(Tensor nu) : nu_(std::move(nu)), power_(nu_) {}

    /// The bound past the order k >= 0; the orders are asked for in increasing order.
    Tensor bound(int k) {
        for (; at_ < k + 1; ++at_) {
            power_ = nu_.multiply(power_);
        }
        return power_ / priv_float_factorial(k + 1) * 2.0;
    }

    /// 1 where the bound past the order k holds: the norm is at most (k + 2) / 2.
    Tensor admissible(int k) const { return aux_at_most(nu_ + nu_, double(k + 2)); }

  private:
    Tensor nu_, power_;
    int at_ = 1; // power_ = nu^at_
};

/// The remainder that every member met at its stop.
struct Stopped {
    Tensor tau, failed;

    explicit Stopped(const Tensor &open) : tau(open.zeros_like()), failed(open.zeros_like()) {}

    /// The members of the mask `now` stop with the remainder past the order k.
    void stop(const Tensor &now, Remainders &R, int k) {
        tau = Tensor::where(now, R.bound(k), tau);
        failed = failed.maximum(now.multiply(aux_not(R.admissible(k))));
    }
};

/// The norm of dt |A| in the scales, dt in every term.
Tensor aux_step_norm(const Tensor &A, const Tensor &s, double dt) {
    const Tensor N = A.abs().multiply(s.matrix_transpose()).divide(s) * dt;
    return N.sum(-1, true).max(-2, true).maximum(0.0);
}

/// The matrix (s_j / s_k) tau.
Tensor aux_scaled(const Tensor &s, const Tensor &tau) {
    return s.divide(s.matrix_transpose()).multiply(tau);
}


// The exponential ---------------------------------------------------------------------------------

/// The halvings and the Taylor order per member.
struct Scaling {
    Tensor sigma, h, order, tau, failed;
};

/// The halvings of the norm nu of A dt until it is at most 4.
Scaling aux_halvings(Tensor nu, double dt, Tensor &nu_h) {
    Scaling S{nu.zeros_like(), nu.full_like(nu.shape(), dt), nu.zeros_like(), nu.zeros_like(),
              nu.zeros_like()};
    nu_h = std::move(nu);
    Tensor open = aux_not(aux_at_most(nu_h, kTheta));
    for (int k = 0; k < kHalvings && priv_batch_any(open); ++k) {
        S.h = Tensor::where(open, aux_half(S.h), S.h);
        nu_h = Tensor::where(open, aux_half(nu_h), nu_h);
        S.sigma = S.sigma + open;
        // a NaN stays one: this member has no count
        const Tensor lost = open.multiply(nu_h.isnan());
        S.failed = S.failed + lost;
        open = open.multiply(aux_not(aux_at_most(nu_h, kTheta))).multiply(aux_not(lost));
    }
    S.failed = S.failed + open;
    return S;
}

/// The scaling of every member: the first order from 6 whose remainder is at most 2^-80.
Scaling aux_scaling(const Tensor &nu, double dt) {
    Tensor nu_h;
    Scaling S = aux_halvings(nu, dt, nu_h);
    Remainders R(nu_h);
    Tensor open = aux_not(S.failed);
    for (int k = kFirstTaylor; k <= kLastTaylor && priv_batch_any(open); ++k) {
        const Tensor tau = R.bound(k);
        const Tensor now = open.multiply(aux_at_most(tau, std::ldexp(1.0, kTolExp)));
        S.order = S.order + now * double(k);
        S.tau = Tensor::where(now, tau, S.tau);
        open = open - now;
    }
    S.failed = S.failed + open;
    return S;
}

/// The Taylor sum of X = A h per member: each term (1/i!) X^i is added in front.
Tensor aux_taylor_sum(const Tensor &A, const Scaling &scaling) {
    const Tensor X = A.multiply(priv_batch_like(scaling.h, A));
    const int last = aux_largest(scaling.order), all = -aux_largest(-scaling.order);
    Tensor P = X, S = X + X.eye_like();
    for (int i = 2; i <= last; ++i) {
        P = X.matmul(P);
        Tensor next = P * (1.0 / priv_float_factorial(i)) + S;
        // a member whose order is below i keeps its sum
        S = i <= all ? std::move(next)
                     : aux_choose(scaling.order.scalar_op(Tensor::Binary::greater_equal, double(i)),
                                  next, S);
    }
    return S;
}

/// The squarings D D of every member, and its radius (2 ||D|| + r) r plus the width each time.
void aux_squarings(const Tensor &sigma, const Tensor &s, Tensor &S, Tensor &r) {
    const int last = aux_largest(sigma), all = -aux_largest(-sigma);
    for (int j = 0; j < last; ++j) {
        const Tensor p = priv_batch_scaled_norm(priv_batch_exact(S), s);
        Tensor square = S.matmul(S);
        Tensor radius = (p + p + r).multiply(r) + aux_width(square);
        // a member without a further halving keeps its matrix
        if (j >= all) {
            const Tensor open = sigma.scalar_op(Tensor::Binary::greater, double(j));
            square = aux_choose(open, square, S);
            radius = Tensor::where(open, radius, r);
        }
        S = std::move(square);
        r = std::move(radius);
    }
}


// The correction matrices -------------------------------------------------------------------------

/// The Taylor sums of F or G per member: the term of the order eta is [c, 0] times the power
/// eta - shift + 1 of A, c = coefficient(eta); a sum stops at the first order whose term does not
/// change it, and `scale` times the remainder past the order eta - shift widens it.
template <class Coefficient>
BatchCorrection aux_correction(BatchPowers &P, const Tensor &s, double dt,
                               const Coefficient &coefficient, int shift, double scale) {
    const Tensor &A = P.A();
    const double eps = machine_eps(A.dtype());
    Tensor lo = A.zeros_like(), hi = lo;
    Remainders R(aux_step_norm(priv_batch_exact(A), s, dt));
    Tensor open = R.admissible(0).zeros_like() + 1.0;
    Stopped at(open);
    const int64_t members = open.numel();
    int64_t left = members; // those that have not stopped, counted by one read per order
    for (int eta = 2; eta <= kLastOrder && left > 0; ++eta) {
        const Tensor &power = P.power(eta - shift + 1);
        // NaN where the power is not finite, as the product with the interval [c, 0]
        const Tensor term = power * coefficient(eta) + power.detach() * 0.0;
        // the stop: the term changes neither sum
        if (eta >= kFirstStop) {
            const Tensor t = term.detach();
            const Tensor same =
                t.less_equal(hi.detach() * eps).multiply((lo.detach() * eps).less_equal(t));
            const Tensor now = open.multiply(priv_batch_exact(aux_all(same)));
            const auto stopped = static_cast<int64_t>(now.sum().item());
            if (stopped > 0) {
                at.stop(now, R, eta - shift);
                open = open - now;
                left -= stopped;
            }
        }
        if (left == 0) {
            break;
        }
        // the negative part of the term joins the lower sum, the positive part the upper one
        Tensor lower = lo + term.minimum(0.0), upper = hi + term.maximum(0.0);
        lo = left < members ? aux_choose(open, lower, lo) : std::move(lower);
        hi = left < members ? aux_choose(open, upper, hi) : std::move(upper);
    }
    // the remainder of every member past its own order
    Tensor W = aux_scaled(s, at.tau);
    W = priv_batch_like(scale == 1.0 ? W : W * scale, A);
    return {lo - W, hi + W, at.failed.maximum(open)};
}


// The input's solution ----------------------------------------------------------------------------

/// What the stop of the input's solution compares, in double precision: the row sums S of the
/// orders so far, those |u| of the input, the scales and the remainders.
struct InputStop {
    Tensor s, S, u;
    Remainders R;
    double dt, eps;

    /// 1 where the remainder past the order i - 1 is at most eps times the sums, in the scales.
    Tensor remainder_small(int i) {
        const Tensor W = aux_scaled(s, R.bound(i - 1));
        const Tensor r = (W.matmul(u) * dt).divide(s).max(-2, true);
        const Tensor q = S.divide(s).max(-2, true);
        return r.less_equal(q * eps).multiply(R.admissible(i - 1));
    }

    /// 1 where the row sums a of the order i do not change S and the remainder past it is small.
    Tensor at(int i, const Tensor &a) {
        Tensor stop = aux_all(a.less_equal(S * eps));
        return i < kTightCap && priv_batch_any(stop) ? stop.multiply(remainder_small(i)) : stop;
    }
};

/// The row sums of |M|, (..., n, 1).
Tensor aux_row_sums(const Tensor &M) { return M.abs().sum(-1, true); }

/// The orders dt^{i+1} / (i+1) [A^i / i!] [u0, M] of the members, each up to its own stop.
struct InputSum {
    InputStop stop;
    Tensor open; // the members that still search; one without an input has stopped at once
    Stopped at;
    Tensor w;              // the sum of the first column
    std::vector<Tensor> V; // the others per order

    InputSum(BatchPowers &P, const Tensor &s, double dt, const Tensor &u)
        : stop{s,
               Tensor(),
               aux_row_sums(priv_batch_exact(u)),
               Remainders(aux_step_norm(priv_batch_exact(P.A()), s, dt)),
               dt,
               machine_eps(u.dtype())},
          open(stop.u), at(open) {
        stop.S = priv_batch_exact(P.A()).sum(-1, true).zeros_like() + stop.u.zeros_like();
        open = aux_not(aux_all(stop.u.scalar_op(Tensor::Binary::equal, 0.0)))
                   .add(stop.S.min(-2, true));
        at = Stopped(open);
        w = priv_batch_like(stop.S, u);
    }

    /// The members whose sums the order i does not change stop before it.
    void stop_before(int i, const Tensor &a) {
        const Tensor now = i == 0 ? open.zeros_like() : open.multiply(stop.at(i, a));
        if (priv_batch_any(now)) {
            at.stop(now, stop.R, i - 1);
            open = open - now;
        }
    }

    /// The order T with the row sums a joins the sums of the members that go on; it is zero for the
    /// others.
    void add(const Tensor &T, const Tensor &a) {
        const Tensor own = aux_choose(open, T, T.zeros_like());
        stop.S = Tensor::where(open, stop.S + a, stop.S);
        w = w + own.slice(-1, 0, 1);
        if (T.size(-1) > 1) {
            V.push_back(own.slice(-1, 1, T.size(-1)));
        }
    }
};

/// The orders of every member until all have stopped.
InputSum aux_input_orders(BatchPowers &P, const Tensor &s, double dt, const Tensor &u) {
    InputSum sum(P, s, dt, u);
    for (int i = 0; i <= kLastOrder && priv_batch_any(sum.open); ++i) {
        const double c = priv_float_power(i + 1, dt) / double(i + 1);
        const Tensor T = i == 0 ? u * c : (P.power(i) * c).matmul(u);
        const Tensor a = aux_row_sums(priv_batch_exact(T));
        sum.stop_before(i, a);
        if (priv_batch_any(sum.open)) {
            sum.add(T, a);
        }
    }
    return sum;
}

/// The remainder dt W sum_c |U_c| over the columns of U, for the member's W; 0 without a column.
Tensor aux_input_remainder(const Tensor &W, const Tensor &U, double dt) {
    return priv_batch_like(W.matmul(aux_row_sums(priv_batch_exact(U))) * dt, U);
}


// Interval matrices -------------------------------------------------------------------------------

/// Tuning: the terms of a product of interval matrices that are in memory at once.
constexpr int64_t kBoxTerms = 4194304;

/// The terms `from` to `to` of the sums of the product, on top of the sums of the later ones.
BatchBox aux_box_terms(const BatchBox &X, const BatchBox &Y, int64_t from, int64_t to,
                       const BatchBox &later) {
    auto left = [&](const Tensor &t) { return t.slice(-1, from, to).expand_dims(-1); };
    auto right = [&](const Tensor &t) { return t.slice(-2, from, to).expand_dims(-3); };
    const BatchBox terms =
        priv_batch_box_times({left(X.lo), left(X.hi)}, {right(Y.lo), right(Y.hi)});
    auto sum = [](const Tensor &t, const Tensor &rest) {
        return (rest.defined() ? Tensor::concat({t, rest.expand_dims(-2)}, -2) : t).sum(-2);
    };
    return {sum(terms.lo, later.lo), sum(terms.hi, later.hi)};
}


// The scales --------------------------------------------------------------------------------------

/// The scales of the row-major (n, n) matrices, one after the other.
std::vector<double> aux_host_scales(const std::vector<double> &A, int64_t n) {
    std::vector<double> s;
    for (auto at = A.begin(); at != A.end(); at += n * n) {
        const std::vector<double> one = priv_verify_balance_scales({at, at + n * n}, n);
        s.insert(s.end(), one.begin(), one.end());
    }
    return s;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The powers --------------------------------------------------------------------------------------

const Tensor &BatchPowers::power(int i) {
    // 1. the powers up to i, each from the one before, divided by its order
    while (static_cast<int>(powers_.size()) < i) {
        const auto next = static_cast<double>(powers_.size() + 1);
        powers_.push_back(powers_.back().matmul(A()) / next);
    }
    // 2. the power i
    return powers_[std::size_t(i - 1)];
}


// The choices -------------------------------------------------------------------------------------

Tensor priv_batch_exact(const Tensor &t) {
    // 1. the device, or the CPU for one that may have no float64
    const Device::Type type = t.device_id().type;
    const bool own = type == Device::Type::cpu || type == Device::Type::cuda;
    const Tensor values = own ? t.detach() : t.detach().to("cpu");
    // 2. in float64
    return values.to(DType::float64); // NOLINT(backend): the choices are made in float64
}

Tensor priv_batch_like(const Tensor &t, const Tensor &like) {
    // 1. the type first, as the device may have no float64
    const Tensor values = t.to(like.dtype());
    // 2. the device
    return t.device_id() == like.device_id() ? values : Tensor(values.impl().to(like.device_id()));
}


// Interval matrices -------------------------------------------------------------------------------

BatchBox priv_batch_box_times(const BatchBox &X, const BatchBox &Y) {
    // 1. the four corners
    const Tensor ac = X.lo.multiply(Y.lo), ad = X.lo.multiply(Y.hi);
    const Tensor bc = X.hi.multiply(Y.lo), bd = X.hi.multiply(Y.hi);
    // 2. the least and the greatest of them
    return {ac.minimum(ad).minimum(bc.minimum(bd)), ac.maximum(ad).maximum(bc.maximum(bd))};
}

BatchBox priv_batch_box_matmul(const BatchBox &X, const BatchBox &Y) {
    // 1. the terms of the sums that go together, so that they stay small in memory
    const int64_t m = X.lo.size(-1), rows = X.lo.size(-2), cols = Y.lo.size(-1);
    const int64_t entries = std::max(X.lo.numel() / m * cols, Y.lo.numel() / m * rows);
    // 2. the length of a block, at least one term
    const int64_t block = std::max(kBoxTerms / std::max(entries, int64_t(1)), int64_t(1));
    // 3. from no sum on
    BatchBox sum;
    // 4. the blocks from the last one on, each on top of the sums before
    for (int64_t end = m; end > 0; end -= block) {
        sum = aux_box_terms(X, Y, std::max(end - block, int64_t(0)), end, sum);
    }
    // 5. the sums of all terms
    return sum;
}


// The scales and the norm -------------------------------------------------------------------------

Tensor priv_batch_scales(const Tensor &A) {
    // 1. as columns, in double precision
    Shape shape = A.shape();
    shape.back() = 1;
    return Tensor::like(priv_batch_exact(A), aux_host_scales(A.data(), A.size(-1)), shape);
}

Tensor priv_batch_scaled_norm(const Tensor &M, const Tensor &s) {
    // 1. the row sums of |m_jk| s_k / s_j, the largest of them and 0
    return M.abs()
        .multiply(s.matrix_transpose())
        .divide(s)
        .sum(-1, true)
        .max(-2, true)
        .maximum(0.0);
}

bool priv_batch_any(const Tensor &mask) {
    // 1. the largest entry
    return mask.numel() > 0 && mask.max().item() != 0.0;
}


// The series --------------------------------------------------------------------------------------

BatchBall priv_batch_exp_ball(const Tensor &A, const Tensor &s, double dt) {
    // 1. the balanced norm of A dt, and from it the halvings and the order of the Taylor sum
    const Scaling scaling = aux_scaling(priv_batch_scaled_norm(priv_batch_exact(A), s) * dt, dt);
    // 2. the Taylor sum and its radius: the remainder and the width of its box
    Tensor S = aux_taylor_sum(A, scaling);
    Tensor r = scaling.tau + aux_width(S);
    // 3. the squarings of the sum, and the radius that grows with them
    aux_squarings(scaling.sigma, s, S, r);
    // 4. the matrix D, with the backward pass of the matrix exponential, and its radius
    return {Tensor((A * dt).impl().expm_value(S.ptr())), priv_batch_like(r, A), scaling.failed};
}

BatchCorrection priv_batch_correction_state(BatchPowers &P, const Tensor &s, double dt) {
    // 1. order eta: [kappa dt^eta, 0] A^eta / eta!, the remainder at eta - 1
    return aux_correction(
        P, s, dt,
        [dt](int eta) { return priv_float_corr_coeff_low_tight(eta) * priv_float_power(eta, dt); },
        1, 1.0);
}

BatchCorrection priv_batch_correction_input(BatchPowers &P, const Tensor &s, double dt) {
    // 1. order eta: [kappa dt^eta / eta, 0] A^(eta-1) / (eta-1)!, dt times the remainder at eta - 2
    return aux_correction(
        P, s, dt,
        [dt](int eta) {
            return priv_float_corr_coeff_low_tight(eta) * priv_float_power(eta, dt) / double(eta);
        },
        2, dt);
}

BatchInput priv_batch_input_solution(BatchPowers &P, const Tensor &s, double dt, const Tensor &u) {
    // 1. the orders up to the stop of each member
    InputSum sum = aux_input_orders(P, s, dt, u);
    // 2. the remainder past them, of the constant input and of the varying one
    const Tensor W = aux_scaled(s, sum.at.tau);
    const Tensor ru = aux_input_remainder(W, u.slice(-1, 0, 1), dt);
    const Tensor rho = aux_input_remainder(W, u.slice(-1, 1, u.size(-1)), dt);
    // 3. the solution
    return {sum.w - ru, sum.w + ru, std::move(sum.V), rho, sum.at.failed.maximum(sum.open), {}};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
