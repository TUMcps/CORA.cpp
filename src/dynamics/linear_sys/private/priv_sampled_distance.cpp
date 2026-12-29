// priv_sampled_distance - see priv_sampled_distance.h
//
// Syntax:
//           std::optional<double> d = priv_sampled_distance(A, M, dt, S);
//
// Inputs:
//           A - (n, n) continuous state matrix
//           M - (n, q) continuous terms
//           dt - the time step, at least 0
//           S - (n, n + q) computed rows of the exponential of a step
//
// Outputs:
//           d - the bound, empty if the enclosure fails

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA takes the computed matrices as they are
// CORALean: ContDynamics/LinearSys/Operations/SampledDistanceFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_sampled_distance.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/directed_rounding.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using cora::detail::add_down;
using cora::detail::add_up;
using cora::detail::div_down;
using cora::detail::mul_down;
using cora::detail::mul_up;
using cora::detail::sub_up;


// Matrices and their products ---------------------------------------------------------------------

/// A row-major square matrix.
using Mat = std::vector<double>;

/// The least double at least a / b for b > 0.
double aux_div_up(double a, double b) { return -div_down(-a, b); }

/// b if a <= b, else a.
double aux_max(double a, double b) { return a <= b ? b : a; }

/// a if a <= b, else b.
double aux_min(double a, double b) { return a <= b ? a : b; }

/// An interval matrix.
struct Box {
    Mat lo, hi;
};

/// The ends of the product of the intervals [a, b] and [c, d].
std::pair<double, double> aux_mul(double a, double b, double c, double d) {
    return {
        aux_min(aux_min(mul_down(a, c), mul_down(a, d)), aux_min(mul_down(b, c), mul_down(b, d))),
        aux_max(aux_max(mul_up(a, c), mul_up(a, d)), aux_max(mul_up(b, c), mul_up(b, d)))};
}

/// aux_mul by the signs of [a, b]: the products that can be the ends.
std::pair<double, double> aux_mul_signed(double a, double b, double c, double d) {
    if (a >= 0) {
        return {mul_down(c >= 0 ? a : b, c), mul_up(d >= 0 ? b : a, d)};
    }
    if (b <= 0) {
        return {mul_down(d >= 0 ? a : b, d), mul_up(c >= 0 ? b : a, c)};
    }
    return aux_mul(a, b, c, d);
}

/// Interval.matMul: each entry sums its products from the last index down.
Box aux_mat_mul(const Box &A, const Box &B, std::size_t n) {
    Box out{Mat(n * n, 0.0), Mat(n * n, 0.0)};
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = n; k-- > 0;) {
            const double al = A.lo[i * n + k], ah = A.hi[i * n + k];
            // a zero entry adds zero to every sum
            if (al == 0 && ah == 0) {
                continue;
            }
            for (std::size_t j = 0; j < n; ++j) {
                const auto p = aux_mul_signed(al, ah, B.lo[k * n + j], B.hi[k * n + j]);
                out.lo[i * n + j] = add_down(p.first, out.lo[i * n + j]);
                out.hi[i * n + j] = add_up(p.second, out.hi[i * n + j]);
            }
        }
    }
    return out;
}


// The norm and the balancing ----------------------------------------------------------------------

/// MatExp.scaledNormUpFloat: max(0, max_j sum_k |m_jk| s_k / s_j), rounded up.
double aux_scaled_norm(const Mat &m, const Mat &s) {
    const std::size_t n = s.size();
    double out = 0;
    for (std::size_t j = 0; j < n; ++j) {
        double sum = 0;
        for (std::size_t k = n; k-- > 0;) {
            const double a = std::abs(m[j * n + k]);
            sum = add_up(aux_div_up(mul_up(a, s[k]), s[j]), sum);
        }
        out = aux_max(out, sum);
    }
    return out;
}

/// MatExp.step_balanceFactorFloat: the power of two that brings row and col within a factor four.
double aux_factor(double row, double col) {
    double f = 1;
    for (int fuel = 0; fuel < 64; ++fuel) {
        if (mul_up(4, col) <= row) {
            row = row * 0.5;
            col = add_up(col, col);
            f = add_up(f, f);
        } else if (mul_up(4, row) <= col) {
            row = add_up(row, row);
            col = col * 0.5;
            f = f * 0.5;
        } else {
            break;
        }
    }
    return f;
}

/// |A| with every entry at least 1 / (m dt^2) for the largest entry m, but not above m: the
/// balanced matrix times dt is then about 1, and is left alone where it already is.
Mat aux_filled(const Mat &A, double dt) {
    double most = 0;
    for (const double a : A) {
        most = aux_max(most, std::abs(a));
    }
    const double p = mul_up(mul_up(most, dt), dt);
    double least = most;
    if (0 < p) {
        const double q = aux_div_up(1.0, p);
        least = q <= most ? q : most;
    }
    Mat F(A.size());
    for (std::size_t e = 0; e < A.size(); ++e) {
        F[e] = aux_max(std::abs(A[e]), least);
    }
    return F;
}

/// MatExp.balanceScalesFloat: five sweeps of Osborne's balancing from unit scales.
Mat aux_balance(const Mat &A, std::size_t n) {
    Mat s(n, 1.0);
    for (int sweep = 0; sweep < 5; ++sweep) {
        for (std::size_t i = 0; i < n; ++i) {
            double r = 0, c = 0;
            for (std::size_t k = n; k-- > 0;) {
                r = add_up(k == i ? 0.0 : mul_up(std::abs(A[i * n + k]), s[k]), r);
                c = add_up(k == i ? 0.0 : aux_div_up(std::abs(A[k * n + i]), s[k]), c);
            }
            const double row = aux_div_up(r, s[i]), col = mul_up(c, s[i]);
            if (!(row <= 0) && !(col <= 0)) {
                s[i] = mul_up(s[i], aux_factor(row, col));
            }
        }
    }
    return s;
}


// The ball of the exponential ---------------------------------------------------------------------

/// MatExp.expRemainderBound: 2 nrm^(K+1) / (K+1)!, rounded up.
double aux_remainder(double nrm, int order) {
    double power = 1, factorial = 1;
    for (int k = 1; k <= order + 1; ++k) {
        power = mul_up(nrm, power);
        factorial = aux_max(1.0, mul_down(aux_max(0.0, double(k)), factorial));
    }
    return mul_up(aux_div_up(power, factorial), 2.0);
}

/// MatExp.expIntervalTaylor: the sum of the interval powers of X over the factorials.
Box aux_taylor(const Box &X, int order, std::size_t n) {
    Box P{Mat(n * n, 0.0), Mat(n * n, 0.0)};
    for (std::size_t i = 0; i < n; ++i) {
        P.lo[i * n + i] = 1.0;
        P.hi[i * n + i] = 1.0;
    }
    // k!, rounded up and down, and the term of order 0
    double up = 1, down = 1;
    Box S = P;
    for (int k = 0; k <= order; ++k) {
        if (k > 0) {
            P = aux_mat_mul(X, P, n);
            up = mul_up(double(k), up);
            down = aux_max(1.0, mul_down(double(k), down));
        }
        const double cl = div_down(1.0, up), ch = aux_div_up(1.0, down);
        for (std::size_t e = 0; e < n * n; ++e) {
            const auto t = aux_mul(cl, ch, P.lo[e], P.hi[e]);
            S.lo[e] = k == 0 ? t.first : add_down(t.first, S.lo[e]);
            S.hi[e] = k == 0 ? t.second : add_up(t.second, S.hi[e]);
        }
    }
    return S;
}

/// The balanced norm of the width of a box, rounded up.
double aux_width(const Box &T, const Mat &s) {
    Mat w(T.lo.size());
    for (std::size_t e = 0; e < w.size(); ++e) {
        w[e] = sub_up(T.hi[e], T.lo[e]);
    }
    return aux_scaled_norm(w, s);
}

/// MatExp.expBallFloat: D and r with ||S^-1 (e^{A dt} - D) S|| <= r.
std::optional<std::pair<Mat, double>> aux_ball(const Mat &A, const Mat &s, double dt) {
    const std::size_t n = s.size();
    // 1. the halvings: the balanced norm of A dt / 2^sigma at most 4
    double nu = mul_up(aux_scaled_norm(A, s), dt), h = dt;
    int sigma = 0;
    while (sigma < 1100 && !(nu <= 4.0)) {
        ++sigma;
        nu = nu * 0.5;
        h = h * 0.5;
    }
    // 2. the order: the first from 6 whose remainder is at most 2^-80
    int order = 6;
    while (order <= 60 && !(aux_remainder(nu, order) <= 0x1p-80)) {
        ++order;
    }
    if (sigma == 1100 || order > 60) {
        return std::nullopt;
    }
    // 3. the Taylor sum of A h over intervals, and its radius
    Box X{Mat(n * n), Mat(n * n)};
    for (std::size_t e = 0; e < n * n; ++e) {
        const auto t = aux_mul(h, h, A[e], A[e]);
        X.lo[e] = t.first;
        X.hi[e] = t.second;
    }
    const Box T = aux_taylor(X, order, n);
    double r = add_up(aux_remainder(nu, order), aux_width(T, s));
    // 4. the squarings of its upper end, the radius (2 ||D|| + r) r plus the width
    Mat D = T.hi;
    for (int j = 0; j < sigma; ++j) {
        const Box Q = aux_mat_mul({D, D}, {D, D}, n);
        const double p = aux_scaled_norm(D, s);
        r = add_up(mul_up(add_up(add_up(p, p), r), r), aux_width(Q, s));
        D = Q.hi;
    }
    return std::make_pair(std::move(D), r);
}

/// Whether every value is finite.
bool aux_finite(const Mat &m) {
    return std::all_of(m.begin(), m.end(), [](double v) { return std::isfinite(v); });
}


// The distance ------------------------------------------------------------------------------------

/// aux_ball for scales that are positive; empty unless it is finite.
std::optional<std::pair<Mat, double>> aux_scaled_ball(const Mat &B, const Mat &s, double dt) {
    if (!std::all_of(s.begin(), s.end(), [](double v) { return v > 0 && std::isfinite(v); })) {
        return std::nullopt;
    }
    auto ball = aux_ball(B, s, dt);
    if (!ball || !aux_finite(ball->first) || !std::isfinite(ball->second)) {
        return std::nullopt;
    }
    return ball;
}

/// [A M; 0 0] on the host, row-major.
Mat aux_augmented(const Tensor &A, const Tensor &M) {
    const std::size_t n = std::size_t(A.size(0)), q = std::size_t(M.size(1)), size = n + q;
    const Mat a = A.data(), m = M.data();
    Mat B(size * size, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            B[i * size + j] = a[i * n + j];
        }
        for (std::size_t j = 0; j < q; ++j) {
            B[i * size + n + j] = m[i * q + j];
        }
    }
    return B;
}

/// The farthest entry of the computed rows S from the ball: |S - D| plus r s_i / s_k.
double aux_farthest(const Mat &S, const std::pair<Mat, double> &ball, const Mat &s, std::size_t n) {
    const std::size_t size = s.size();
    double d = 0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = 0; k < size; ++k) {
            const double D = ball.first[i * size + k], v = S[i * size + k];
            const double gap = aux_max(sub_up(v, D), sub_up(D, v));
            d = aux_max(d, add_up(gap, aux_div_up(mul_up(ball.second, s[i]), s[k])));
        }
    }
    return d;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<double> priv_sampled_distance(const Tensor &A, const Tensor &M, double dt,
                                            const Tensor &S) {
    // 1. the matrices on the host, and [A M; 0 0]
    const Mat B = aux_augmented(A, M), sampled = S.data();
    // 2. nothing is proven of values that are not finite
    if (!(dt >= 0) || !aux_finite(B) || !aux_finite(sampled)) {
        return std::nullopt;
    }
    // 3. the ball of its exponential in the balanced norm
    const Mat s = aux_balance(aux_filled(B, dt), std::size_t(A.size(0) + M.size(1)));
    const auto ball = aux_scaled_ball(B, s, dt);
    // 4. none without a finite ball
    if (!ball) {
        return std::nullopt;
    }
    // 5. the farthest entry from it
    const double d = aux_farthest(sampled, *ball, s, std::size_t(A.size(0)));
    return std::isfinite(d) ? std::optional<double>(d) : std::nullopt;
}

void priv_check_sampled(const Tensor &A, const Tensor &M, double dt, const Tensor &S,
                        const char *what) {
    // 1. only while answers are checked: there a certificate holds
    if (!linprog_checked() || A.size(0) == 0) {
        return;
    }
    // 2. the proven distance, of rounding size
    const std::optional<double> d = priv_sampled_distance(A, M, dt, S);
    const double size = S.numel() == 0 ? 0.0 : S.abs().max().item();
    // 3. refused if it is missing or too large
    if (!d || !(*d <= 8 * std::sqrt(machine_eps(S.dtype())) * (1 + size))) {
        CORA_FAIL(Error::not_supported,
                  std::string(what) +
                      ": the computed matrices of the step are not proven within rounding errors "
                      "of the exact ones (distance " +
                      (d ? std::to_string(*d) : std::string("unbounded")) + ")");
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
