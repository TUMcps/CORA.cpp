// priv_dae_reach - one step of a differential-algebraic system that holds every given solution
//
// On a solution g = 0, so x' = f - M g for any matrix M. With y = y* - S (x - x*) + w the system is
// an ordinary one in x with the inputs (w, u), which the proven step of the nonlinear reach takes
// (the closed-form step with the error loop, linReachLoopAtFloat). w is bounded by Krawczyk's
// operator w = w - N g(x, y, u), the box [-a, a] of w being guessed and accepted once that bound
// over the states found lies strictly inside it. The points x*, y* and the matrices M ~ C F^-1,
// N ~ F^-1, S ~ F^-1 D (F = dg/dy, C = df/dy, D = dg/dx) are plain doubles that need no
// certificate. The order of every operation is fixed (the sums run from the last index, the
// products are those of the interval corners), which is why the model is on the host and not in
// Tensor operations.
//
// Syntax:
//           DaePoint P = priv_dae_point(sys, R, y0, U, u_trans, dt);
//           DaeRelation rel = priv_dae_start(sys, P, R, U, u_trans);
//           DaeStep s = priv_dae_step(sys, P, R, rel, error_x, error_y, U, u_trans, alg);
//
// Inputs:
//           sys - the system
//           R - the set at the start
//           y0 - a guess of y at the center of R
//           U - the input set (optional)
//           u_trans - the constant input
//           P - the point and the matrices of the linearization
//           rel - the relation of y at the start
//           error_x - the bound of the abstraction error of the step before
//           error_y - the bound of |w| of the step before
//           alg - the algorithm
//
// Outputs:
//           s - the sets over the step and at its end (reduced), y over the step, the relation and
//               the bounds of this step
//
// See also: NonlinDASys::linearize, priv_lin_loop.h
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Reachability analysis of nonlinear differential-algebraic
//        systems", IEEE Transactions on Automatic Control 59(2), 2014, pp. 371-383.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@nonlinDASys/linReach.m
// CORA: contDynamics/@nonlinDASys/private/priv_linError_mixed_noInt.m
// CORA: contDynamics/@nonlinDASys/private/priv_linError_thirdOrder.m
// CORA: contDynamics/@nonlinDASys/private/priv_linError_mixed_noInt_comp.m
// CORA.cpp: coracpp/nonlinDASys/reach
// CORALean: ContDynamics/NonlinDASys/Operations/LinReachLoopFloat.lean
// CORALean: ContDynamics/NonlinDASys/Operations/AlgBoundFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_closed_form_step.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "dynamics/nonlin_das_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;
using cora::tensor::Expr;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Interval matrices on the host -------------------------------------------------------------------

/// A row-major matrix of doubles with its columns.
struct Mat {
    std::size_t rows = 0, cols = 0;
    Vec a;
    double operator()(std::size_t i, std::size_t j) const { return a[i * cols + j]; }
    double &at(std::size_t i, std::size_t j) { return a[i * cols + j]; }
};

/// The bounds of an interval matrix.
struct IMat {
    Mat lo, hi;
};

Mat aux_zero(std::size_t rows, std::size_t cols) { return {rows, cols, Vec(rows * cols, 0.0)}; }

/// The interval product A B: per entry the sum from the last term of the corner products' bounds.
IMat aux_mul(const IMat &A, const IMat &B) {
    IMat C{aux_zero(A.lo.rows, B.lo.cols), aux_zero(A.lo.rows, B.lo.cols)};
    for (std::size_t i = 0; i < C.lo.rows; ++i) {
        for (std::size_t k = A.lo.cols; k-- > 0;) {
            const double al = A.lo(i, k), ah = A.hi(i, k);
            // a zero entry adds +-0, which does not change a sum
            if (al == 0.0 && ah == 0.0) {
                continue;
            }
            for (std::size_t j = 0; j < C.lo.cols; ++j) {
                C.lo.at(i, j) = lean_mul_lo(al, ah, B.lo(k, j), B.hi(k, j)) + C.lo(i, j);
                C.hi.at(i, j) = lean_mul_hi(al, ah, B.lo(k, j), B.hi(k, j)) + C.hi(i, j);
            }
        }
    }
    return C;
}

IMat aux_point_matrix(const Mat &M) { return {M, M}; }

/// The interval vector as a column.
IMat aux_column_of(const Box &b) { return {{b.lo.size(), 1, b.lo}, {b.hi.size(), 1, b.hi}}; }

Box aux_box_of(const IMat &M) { return {M.lo.a, M.hi.a}; }

/// a + b.
Box aux_plus(const Box &a, const Box &b) {
    Box out = a;
    for (std::size_t i = 0; i < a.lo.size(); ++i) {
        out.lo[i] = a.lo[i] + b.lo[i];
        out.hi[i] = a.hi[i] + b.hi[i];
    }
    return out;
}

/// The point box v.
Box aux_point(const Vec &v) { return {v, v}; }

/// -v.
Vec aux_negated(const Vec &v) {
    Vec out = v;
    for (double &x : out) {
        x = -x;
    }
    return out;
}

Vec aux_concat(const Vec &a, const Vec &b) {
    Vec out = a;
    out.insert(out.end(), b.begin(), b.end());
    return out;
}


// The pulled model --------------------------------------------------------------------------------

/// The model of (f - M g, -N g) over z = (x, w) and u, y = y* - S (x - x*) + w, the model of (f, g)
/// over (x, y) in new coordinates.
struct Pulled {
    const NonlinearSys *sys; ///< (f, g) over (x, y) and u
    Tensor like;             ///< the backend
    std::size_t n = 0, p = 0, m = 0;
    Mat L, T;   ///< [I, -M; 0, -N] and [I, 0; -S, I], (n + p, n + p)
    Vec zs, vs; ///< (x*, y*) and (x*, 0)
    Vec us;     ///< u*

    /// Whether the box holds no other point than vs.
    bool at_point(const Box &V) const {
        for (std::size_t i = 0; i < vs.size(); ++i) {
            if (!(vs[i] <= V.lo[i] && V.hi[i] <= vs[i])) {
                return false;
            }
        }
        return true;
    }

    /// The box of z* + T (v - v*), v in V: z* itself at v*.
    Box pulled(const Box &V) const {
        if (at_point(V)) {
            return aux_point(zs);
        }
        const IMat d =
            aux_mul(aux_point_matrix(T), aux_column_of(aux_plus(V, aux_point(aux_negated(vs)))));
        return aux_plus(aux_point(zs), aux_box_of(d));
    }

    /// Raises unless the model holds on the box V and U.
    void check(const Box &V, const std::optional<Box> &U) const {
        bool wide = at_point(V);
        for (std::size_t i = 0; i < V.lo.size() && !wide; ++i) {
            wide = V.lo[i] < V.hi[i];
        }
        if (!wide) {
            CORA_FAIL(Error::reach_set_explosion,
                      "a box of the states of the step has no interior");
        }
        priv_check_domain(*sys, like, pulled(V), U);
    }

    /// L (f, g) over the box V and U.
    Box value(const Box &V, const std::optional<Box> &U) const {
        return aux_box_of(
            aux_mul(aux_point_matrix(L), aux_column_of(priv_enclosure(*sys, like, pulled(V), U))));
    }

    /// The Jacobians (L J) T and L J_u at the point v*, u.
    std::pair<Mat, Mat> jacobians(const Vec &u) const {
        const Jacobians J = priv_jacobians(
            *sys, priv_column(like, zs).squeeze(-1),
            m > 0 ? std::optional<Tensor>(priv_column(like, u).squeeze(-1)) : std::nullopt);
        const std::size_t d = n + p;
        const Mat Jx{d, d, J.x.data()};
        const IMat LJ = aux_mul(aux_point_matrix(L), aux_point_matrix(Jx));
        const Mat A = aux_mul(LJ, aux_point_matrix(T)).lo;
        Mat B = aux_zero(d, m);
        if (m > 0) {
            B = aux_mul(aux_point_matrix(L), aux_point_matrix({d, m, J.u.data()})).lo;
        }
        return {A, B};
    }

    /// The Hessians (T^' sum_k L_ik H_k) T^ of the rows i over the box V and U, T^ = diag(T, I).
    Hessian hessian(const Box &V, const std::optional<Box> &U) const {
        const std::size_t rows = n + p, d = rows + m;
        const Hessian H = priv_hessian(*sys, like, pulled(V), U);
        Mat That = aux_zero(d, d);
        for (std::size_t a = 0; a < rows; ++a) {
            for (std::size_t b = 0; b < rows; ++b) {
                That.at(a, b) = T(a, b);
            }
        }
        for (std::size_t a = rows; a < d; ++a) {
            That.at(a, a) = 1.0;
        }
        Mat ThatT = aux_zero(d, d);
        for (std::size_t a = 0; a < d; ++a) {
            for (std::size_t b = 0; b < d; ++b) {
                ThatT.at(a, b) = That(b, a);
            }
        }
        Hessian out{Vec(rows * d * d, 0.0), Vec(rows * d * d, 0.0)};
        IMat S{aux_zero(d, d), aux_zero(d, d)};
        for (std::size_t i = 0; i < rows; ++i) {
            std::fill(S.lo.a.begin(), S.lo.a.end(), 0.0);
            std::fill(S.hi.a.begin(), S.hi.a.end(), 0.0);
            // the sum over the rows k from the last one, those of a zero weight skipped
            for (std::size_t k = rows; k-- > 0;) {
                const double l = L(i, k);
                if (l == 0.0) {
                    continue;
                }
                for (std::size_t e = 0; e < d * d; ++e) {
                    const double lo = H.lo[k * d * d + e], hi = H.hi[k * d * d + e];
                    if (lo != 0.0 || hi != 0.0) {
                        S.lo.a[e] = lean_mul_lo(l, l, lo, hi) + S.lo.a[e];
                        S.hi.a[e] = lean_mul_hi(l, l, lo, hi) + S.hi.a[e];
                    }
                }
            }
            const IMat P = aux_mul(aux_mul(aux_point_matrix(ThatT), S), aux_point_matrix(That));
            std::copy(P.lo.a.begin(), P.lo.a.end(), out.lo.begin() + std::ptrdiff_t(i * d * d));
            std::copy(P.hi.a.begin(), P.hi.a.end(), out.hi.begin() + std::ptrdiff_t(i * d * d));
        }
        return out;
    }
};


// The model of a step -----------------------------------------------------------------------------

/// The pulled model of the point.
Pulled aux_model(const NonlinDASys &sys, const DaePoint &P, const Tensor &like) {
    const auto n = static_cast<std::size_t>(sys.dim()),
               p = static_cast<std::size_t>(sys.constraint_dim()),
               m = static_cast<std::size_t>(sys.input_dim());
    Mat L = aux_zero(n + p, n + p), T = aux_zero(n + p, n + p);
    // the unit rows of x with -M, then the rows -N of w and -S of y
    for (std::size_t i = 0; i < n; ++i) {
        L.at(i, i) = 1.0;
        T.at(i, i) = 1.0;
        for (std::size_t j = 0; j < p; ++j) {
            L.at(i, n + j) = -P.M[i * p + j];
        }
    }
    for (std::size_t i = 0; i < p; ++i) {
        for (std::size_t j = 0; j < p; ++j) {
            L.at(n + i, n + j) = -P.N[i * p + j];
        }
        for (std::size_t j = 0; j < n; ++j) {
            T.at(n + i, j) = -P.S[i * n + j];
        }
        T.at(n + i, n + i) = 1.0;
    }
    // the system with the points (x*, y*) and (x*, 0)
    return {&priv_dae_stacked(sys),
            like,
            n,
            p,
            m,
            std::move(L),
            std::move(T),
            aux_concat(P.xs, P.ys),
            aux_concat(P.xs, Vec(p, 0.0)),
            P.us};
}

/// The box joined with a point.
Box aux_join(const Box &X, const Vec &c) {
    Box out = X;
    for (std::size_t i = 0; i < c.size(); ++i) {
        out.lo[i] = lean_minimum(X.lo[i], c[i]);
        out.hi[i] = lean_maximum(X.hi[i], c[i]);
    }
    return out;
}

/// The linear term (J_x - A)(X - x*) + (J_u - B)(U - u*) of the rows [first, last).
Box aux_slope(const Mat &Jx, const Mat &Ju, const Mat &A, const Mat &B, const Box &X, const Box &U,
              const Vec &xs, const Vec &us, std::size_t first, std::size_t last) {
    const auto part = [&](const Mat &J, const Mat &M, const Box &Z, const Vec &zs) {
        IMat D{aux_zero(last - first, J.cols), aux_zero(last - first, J.cols)};
        for (std::size_t i = first; i < last; ++i) {
            for (std::size_t j = 0; j < J.cols; ++j) {
                D.lo.at(i - first, j) = J(i, j) + -M(i - first, j);
                D.hi.at(i - first, j) = J(i, j) + -M(i - first, j);
            }
        }
        return aux_box_of(aux_mul(D, aux_column_of(aux_plus(Z, aux_point(aux_negated(zs))))));
    };
    const Box x = part(Jx, A, X, xs);
    return us.empty() ? x : aux_plus(x, part(Ju, B, U, us));
}


// Krawczyk's operator -----------------------------------------------------------------------------

/// Krawczyk's box of w over X x W x U, each joined with the expansion point.
Box aux_alg_bound(const Pulled &f, const Box &X, const Box &W, const std::optional<Box> &U) {
    const std::size_t d = f.n + f.p;
    const Box V = aux_join(Box{aux_concat(X.lo, W.lo), aux_concat(X.hi, W.hi)}, f.vs);
    const std::optional<Box> Uh = U ? std::optional<Box>(aux_join(*U, f.us)) : std::nullopt;
    const std::optional<Box> us = U ? std::optional<Box>(aux_point(f.us)) : std::nullopt;
    f.check(aux_point(f.vs), us);
    f.check(V, Uh);
    const Box F = f.value(aux_point(f.vs), us);
    // the slope -I in w, zero elsewhere
    const auto [Jx, Ju] = f.jacobians(f.us);
    Mat A = aux_zero(d, d);
    for (std::size_t i = 0; i < f.p; ++i) {
        A.at(f.n + i, f.n + i) = -1.0;
    }
    const Mat B = aux_zero(d, f.m);
    const Box slope = aux_slope(Jx, Ju, A, B, V, Uh ? *Uh : Box{}, f.vs, f.us, 0, d);
    const Box R = priv_hessian_remainder(f.hessian(V, Uh), {}, V, Uh, f.vs, f.us,
                                         static_cast<int64_t>(d), slope);
    const Box K = aux_plus(F, R);
    const auto first = std::ptrdiff_t(f.n);
    return {Vec(K.lo.begin() + first, K.lo.end()), Vec(K.hi.begin() + first, K.hi.end())};
}

/// The bound of |v| over the box, max(|lo|, |hi|) per coordinate.
Vec aux_magnitude(const Box &b) { return priv_norm_mag(b); }

/// The radius applied for the bound e: 1.1 e, and 2^-40 more.
Vec aux_applied(const Vec &e) {
    Vec a(e.size());
    for (std::size_t i = 0; i < e.size(); ++i) {
        a[i] = 1.1 * e[i] + 0x1p-40;
    }
    return a;
}

bool aux_below(const Vec &a, const Vec &b) {
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!(a[i] < b[i])) {
            return false;
        }
    }
    return true;
}


// The bounds and the inputs -----------------------------------------------------------------------

/// The input set in the state space of the model: U moved by u_trans, or u_trans alone; none
/// without inputs.
std::optional<Zonotope> aux_inputs(const NonlinDASys &sys, const std::optional<Zonotope> &U,
                                   const Tensor &u_trans) {
    if (sys.input_dim() == 0) {
        return std::nullopt;
    }
    const Zonotope Z =
        U ? *U : Zonotope(u_trans.zeros_like(), u_trans.zeros_like({0, sys.input_dim()}));
    return Z + u_trans;
}


/// Raises for a bound beyond the largest allowed (the set would have to be split there).
void aux_check_limit(const Tensor &bound, const std::vector<double> &limit) {
    const Vec b = bound.data();
    for (std::size_t i = 0; i < limit.size() && i < b.size(); ++i) {
        if (limit[i] < b[i]) {
            CORA_FAIL(Error::not_supported,
                      "the linearization error exceeds max_error_x or max_error_y; splitting "
                      "the set there is not supported");
        }
    }
}


// The step ----------------------------------------------------------------------------------------

/// The system x' = f(x, y, u) - M g(x, y, u), y = y* - S (x - x*) + w, with the inputs (w, u): the
/// states of the pulled model as a nonlinear system, which has the third derivatives.
NonlinearSys aux_states_system(const Pulled &f) {
    const std::size_t n = f.n, p = f.p, m = f.m;
    const std::vector<Expr> &F = f.sys->expressions();
    // the field of the states from x and (w, u)
    const auto field = [&](const std::vector<Expr> &x, const std::vector<Expr> &v) {
        std::vector<Expr> values = x;
        for (std::size_t i = 0; i < p; ++i) {
            Expr y = Expr(f.zs[n + i]) + v[i];
            for (std::size_t j = 0; j < n; ++j) {
                // T holds -S below the states
                y = y + Expr(f.T(n + i, j)) * (x[j] - Expr(f.zs[j]));
            }
            values.push_back(y);
        }
        values.insert(values.end(), v.begin() + std::ptrdiff_t(p), v.end());
        const std::vector<Expr> full = tensor::substitute(F, values);
        std::vector<Expr> out;
        for (std::size_t i = 0; i < n; ++i) {
            Expr row = full[i];
            for (std::size_t j = 0; j < p; ++j) {
                // L holds -M beside the unit rows of x
                row = row + Expr(f.L(i, n + j)) * full[n + j];
            }
            out.push_back(row);
        }
        return out;
    };
    return {field, int64_t(n), int64_t(p + m)};
}

/// The sets of the step of the states alone and the accepted bound of their abstraction error.
struct StateStep {
    Zonotope Rti, Rtp;
    Vec error;
};

StateStep aux_states(const Pulled &f, const Vec &a, const std::optional<Zonotope> &U,
                     const Zonotope &R, const Vec &error, const alg::DaeLinearization &alg) {
    const std::size_t n = f.n, p = f.p;
    const Tensor &like = f.like;
    const Tensor xs = priv_column(like, Vec(f.vs.begin(), f.vs.begin() + std::ptrdiff_t(n)));
    // the inputs (w, u) of the model
    const Box Wb{aux_negated(a), a};
    Zonotope Wz = priv_box_zonotope(like, Wb);
    const Zonotope V = U ? Wz.cart_prod(*U) : Wz;
    // tensor_order 3: the step of the nonlinear system of the states, by its third derivatives
    if (alg.tensor_order == 3) {
        const alg::Linearization lin{.time_step = alg.time_step,
                                     .taylor_terms = std::max(2, alg.taylor_terms),
                                     .zonotope_order = alg.zonotope_order,
                                     .tensor_order = 3,
                                     .error_order = alg.error_order,
                                     .intermediate_order = alg.intermediate_order};
        const NonlinearStep s = priv_lin_reach(aux_states_system(f), R,
                                               priv_column(like, error), V, lin);
        return {s.time_interval, s.time_point, s.error.data()};
    }
    const Vec uc = V.center().data();
    // the linearization at (x*, (0, u_c))
    const auto [Jx, Ju] = f.jacobians(Vec(uc.begin() + std::ptrdiff_t(p), uc.end()));
    Mat A = aux_zero(n, n), B = aux_zero(n, p + f.m);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            A.at(i, j) = Jx(i, j);
        }
        for (std::size_t j = 0; j < p; ++j) {
            B.at(i, j) = Jx(i, n + j);
        }
        for (std::size_t j = 0; j < f.m; ++j) {
            B.at(i, p + j) = Ju(i, j);
        }
    }
    // the value of the states' rows at the expansion point (x*, w = 0)
    const std::optional<Box> us =
        f.m > 0 ? std::optional<Box>(aux_point(Vec(uc.begin() + std::ptrdiff_t(p), uc.end())))
                : std::nullopt;
    f.check(aux_point(f.vs), us);
    const Box F = f.value(aux_point(f.vs), us);
    const Box f0{Vec(F.lo.begin(), F.lo.begin() + std::ptrdiff_t(n)),
                 Vec(F.hi.begin(), F.hi.begin() + std::ptrdiff_t(n))};
    const Tensor A_t = Tensor::like(like, A.a, {int64_t(n), int64_t(n)});
    const Tensor B_t = Tensor::like(like, B.a, {int64_t(n), int64_t(p + f.m)});
    const Zonotope Vbase = priv_box_zonotope(like, f0) + (V - V.center()).linear_map(B_t);
    // the closed-form step from R - x* with the input V of the linear system
    const int terms = std::max(2, alg.taylor_terms);
    const ClosedFormStepper stepper(A_t, alg.time_step,
                                    priv_dae_step_order(A_t, alg.time_step, terms).value_or(terms));
    if (!stepper.admissible()) {
        CORA_FAIL(Error::not_converged, "no admissible Taylor order for the linearized system (the "
                                        "time_step may be too large)");
    }
    const Zonotope Rrel = R - xs.squeeze(-1);
    const auto step = [&](const Zonotope &in) {
        const ClosedFormStep S = stepper.step(Rrel, in - in.center(), in.center().expand_dims(-1));
        return std::pair<Zonotope, Zonotope>{S.time_interval + xs.squeeze(-1),
                                             S.time_point + xs.squeeze(-1)};
    };
    const Vec xs_v(f.vs.begin(), f.vs.begin() + std::ptrdiff_t(n));
    // the error loop
    Vec abstrerr = error;
    for (int pass = 0; pass < 100; ++pass) {
        Vec applied(n);
        for (std::size_t i = 0; i < n; ++i) {
            applied[i] = 1.1 * abstrerr[i];
        }
        const Zonotope Rmax =
            step(Vbase + priv_box_zonotope(like, Box{aux_negated(applied), applied})).first;
        const Box Omega = priv_zonotope_box(Rmax);
        const Box X = aux_join(Omega, xs_v);
        const Box Ub = priv_zonotope_box(V);
        const Box Uh = aux_join(Ub, uc);
        // the model of the states alone, at (x, w) and u
        const Box Vz{aux_concat(X.lo, Vec(Uh.lo.begin(), Uh.lo.begin() + std::ptrdiff_t(p))),
                     aux_concat(X.hi, Vec(Uh.hi.begin(), Uh.hi.begin() + std::ptrdiff_t(p)))};
        const std::optional<Box> Uu =
            f.m > 0 ? std::optional<Box>(Box{Vec(Uh.lo.begin() + std::ptrdiff_t(p), Uh.lo.end()),
                                             Vec(Uh.hi.begin() + std::ptrdiff_t(p), Uh.hi.end())})
                    : std::nullopt;
        f.check(Vz, Uu);
        // the slope of the model at the point is A and B themselves, so the remainder alone
        const Hessian H = f.hessian(Vz, Uu);
        const Box L = priv_hessian_remainder(H, {}, X, Uh, xs_v, uc, static_cast<int64_t>(n));
        const Zonotope Verror = priv_box_zonotope(like, L);
        const Vec true_error = priv_norm_mag(priv_zonotope_box(Verror));
        priv_check_exploded(priv_column(like, true_error));
        bool holds = true;
        for (std::size_t i = 0; i < n; ++i) {
            holds = holds && true_error[i] <= applied[i];
        }
        if (holds) {
            auto S = step(Vbase + Verror);
            return {std::move(S.first), std::move(S.second), true_error};
        }
        abstrerr = true_error;
    }
    CORA_FAIL(Error::not_converged, "the error loop of the step did not converge");
}


// The algebraic variables -------------------------------------------------------------------------

/// A box of the algebraic variables about their linearization as the relation of the point.
DaeRelation aux_relation(const Tensor &like, const DaePoint &P, const Box &w) {
    const auto n = static_cast<int64_t>(P.xs.size()), p = static_cast<int64_t>(P.ys.size());
    return {priv_column(like, P.xs).squeeze(-1), priv_column(like, P.ys).squeeze(-1),
            Tensor::like(like, P.S, {p, n}),
            Interval(priv_column(like, w.lo).squeeze(-1), priv_column(like, w.hi).squeeze(-1))};
}

/// The box [-a, a] of w, enlarged until Krawczyk's bound over X lies strictly inside it: then
/// every x in X has one y in the relation. Raises if none is found or the bound is not finite.
Vec aux_start_radius(const Pulled &f, const Box &X, const std::optional<Box> &U) {
    Vec e(f.p, 0.0);
    for (int pass = 0; pass < 100; ++pass) {
        const Vec a = aux_applied(e);
        const Vec k = aux_magnitude(aux_alg_bound(f, X, Box{aux_negated(a), a}, U));
        for (const double v : k) {
            if (!std::isfinite(v)) {
                CORA_FAIL(Error::reach_set_explosion,
                          "the algebraic variables over the start set are not finite; reduce "
                          "the initial set or lower the time_step");
            }
        }
        if (aux_below(k, a)) {
            return a;
        }
        e = k;
    }
    CORA_FAIL(Error::not_converged,
              "no box of the algebraic variables about their linearization holds the start set; "
              "reduce the initial set or give a closer y0_guess");
}

/// The box of w at the start of a step about the point P, from the relation (x', y', S', W) of the
/// step before: W + (y' - y*) + S (x' - x*) + (S - S') (X - x').
Box aux_start_box(const DaePoint &P, const DaeRelation &rel, const Box &X) {
    const std::size_t n = P.xs.size(), p = P.ys.size();
    const Vec xr = rel.x.data(), yr = rel.y.data(), old = rel.S.data();
    const Mat S{p, n, P.S};
    Mat change = aux_zero(p, n);
    for (std::size_t k = 0; k < p * n; ++k) {
        change.a[k] = P.S[k] + -old[k];
    }
    // the two points and the two slopes moved
    const Box dy = aux_plus(aux_point(yr), aux_point(aux_negated(P.ys)));
    const Box dx = aux_plus(aux_point(xr), aux_point(aux_negated(P.xs)));
    const Box moved = aux_plus(X, aux_point(aux_negated(xr)));
    const Box W = {rel.w.inf().data(), rel.w.sup().data()};
    return aux_plus(aux_plus(W, dy),
                    aux_plus(aux_box_of(aux_mul(aux_point_matrix(S), aux_column_of(dx))),
                             aux_box_of(aux_mul(aux_point_matrix(change), aux_column_of(moved)))));
}

/// The accepted pass of a step: the sets of the states and the box of w over them.
struct Accepted {
    StateStep step;
    Box K;
    Vec k;
};

/// The passes of a step: the step of the states with w in [-a, a], then the bound of w over them,
/// accepted once the bounds at the start and over the step lie strictly inside.
Accepted aux_passes(const Pulled &f, const Vec &s, const Vec &last,
                    const std::optional<Zonotope> &U, const Zonotope &R, const Vec &error,
                    const alg::DaeLinearization &alg) {
    const std::optional<Box> Ub = U ? std::optional<Box>(priv_zonotope_box(*U)) : std::nullopt;
    Vec e(f.p);
    for (std::size_t i = 0; i < f.p; ++i) {
        e[i] = lean_maximum(last[i], s[i]);
    }
    for (int pass = 0; pass < 100; ++pass) {
        const Vec a = aux_applied(e);
        StateStep step = aux_states(f, a, U, R, error, alg);
        Box K = aux_alg_bound(f, priv_zonotope_box(step.Rti), Box{aux_negated(a), a}, Ub);
        const Vec k = aux_magnitude(K);
        if (aux_below(s, a) && aux_below(k, a)) {
            return {std::move(step), std::move(K), k};
        }
        for (std::size_t i = 0; i < f.p; ++i) {
            e[i] = lean_maximum(k[i], s[i]);
        }
    }
    CORA_FAIL(Error::not_converged, "no bound of the algebraic variables was confirmed over the "
                                    "step; shorten the time step");
}


// The parts of the step ---------------------------------------------------------------------------

/// The box of the set, none without one.
std::optional<Box> aux_box_of_set(const std::optional<Zonotope> &Z) {
    return Z ? std::optional<Box>(priv_zonotope_box(*Z)) : std::nullopt;
}

/// The bound of |w| at the start of a step: that of the box from the relation of the step before,
/// tightened by Krawczyk's operator if it did not shrink below the last bound.
Vec aux_start_bound(const Pulled &f, const DaePoint &P, const DaeRelation &rel, const Box &X,
                    const std::optional<Zonotope> &U, const Vec &last) {
    const Box W0 = aux_start_box(P, rel, X);
    Vec s = aux_magnitude(W0);
    if (!aux_below(s, aux_applied(last))) {
        s = aux_magnitude(aux_alg_bound(f, X, W0, aux_box_of_set(U)));
    }
    return s;
}

/// The step of the accepted pass: both sets reduced to the order, the relation of y over the step,
/// y itself and the two bounds the next step starts from.
DaeStep aux_result(const Tensor &like, const DaePoint &P, const Accepted &found,
                   const alg::DaeLinearization &alg) {
    Zonotope Rti = found.step.Rti.reduce(alg.zonotope_order);
    Zonotope Rtp = found.step.Rtp.reduce(alg.zonotope_order);
    DaeRelation next = aux_relation(like, P, found.K);
    Zonotope Y = priv_dae_algebraic(next, Rti);
    return {std::move(Rti),
            std::move(Rtp),
            std::move(Y),
            priv_column(like, found.step.error),
            priv_column(like, found.k),
            std::move(next)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

DaePoint priv_dae_point(const NonlinDASys &sys, const Zonotope &R, const Tensor &y0,
                        const std::optional<Zonotope> &U, const Tensor &u_trans, double time_step) {
    // 1. the expansion point and the Jacobians of the linearization there
    const DaeLinearized lin = sys.linearize(R.center(), y0.squeeze(-1), U, u_trans, time_step);
    // 2. the matrices M ~ C F^-1, N ~ F^-1 and S ~ F^-1 D
    const Tensor S = lin.F_inv.matmul(lin.D);
    // 3. as doubles, with the point of the input
    return {lin.x_star.data(), lin.y_star.data(), lin.CF_inv.data(),
            lin.F_inv.data(),  S.data(),          sys.input_dim() > 0 ? lin.u_star.data() : Vec{}};
}

DaeRelation priv_dae_start(const NonlinDASys &sys, const DaePoint &P, const Zonotope &R,
                           const std::optional<Zonotope> &U, const Tensor &u_trans) {
    // 1. the model of the point
    const Tensor like = R.center().expand_dims(-1);
    const Pulled f = aux_model(sys, P, like);
    // 2. the boxes of the states and the inputs
    const Box X = priv_zonotope_box(R);
    const std::optional<Box> Ub = aux_box_of_set(aux_inputs(sys, U, u_trans));
    // 3. a box [-a, a] of w that holds one y for every x in the box of R
    const Vec a = aux_start_radius(f, X, Ub);
    // 4. the relation
    return aux_relation(like, P, Box{aux_negated(a), a});
}

DaeStep priv_dae_step(const NonlinDASys &sys, const DaePoint &P, const Zonotope &R,
                      const DaeRelation &rel, const Tensor &error_x, const Tensor &error_y,
                      const std::optional<Zonotope> &U, const Tensor &u_trans,
                      const alg::DaeLinearization &alg) {
    // 1. the model of the point
    const Tensor like = R.center().expand_dims(-1);
    const Pulled f = aux_model(sys, P, like);
    // 2. the box of the states and the input set
    const Box X = priv_zonotope_box(R);
    const std::optional<Zonotope> V = aux_inputs(sys, U, u_trans);
    // 3. the bound of |w| at the start, from the relation of the step before
    const Vec last = error_y.data();
    const Vec s = aux_start_bound(f, P, rel, X, V, last);
    // 4. the passes until the bound of w holds over the step
    const Accepted found = aux_passes(f, s, last, V, R, error_x.data(), alg);
    // 5. the sets reduced to the order, y over the step and the bounds
    return aux_result(like, P, found, alg);
}

std::vector<DaePassRecord> *&priv_dae_pass_record() {
    // 1. nothing is recorded unless a test asks for it
    thread_local std::vector<DaePassRecord> *record = nullptr;
    return record;
}

DaeStep priv_dae_reach_step(const NonlinDASys &sys, const Zonotope &R, const Tensor &y0,
                            const DaeRelation *relation, const Tensor &error_x,
                            const Tensor &error_y, const std::optional<Zonotope> &U,
                            const Tensor &u_trans, const alg::DaeLinearization &alg) {
    // 1. the point of the linearization and the relation of y at the start
    const DaePoint P = priv_dae_point(sys, R, y0, U, u_trans, alg.time_step);
    const DaeRelation rel = relation != nullptr ? *relation : priv_dae_start(sys, P, R, U, u_trans);
    // 2. the step
    DaeStep out = priv_dae_step(sys, P, R, rel, error_x, error_y, U, u_trans, alg);
    // 3. an error beyond the largest allowed would split the set
    aux_check_limit(out.error_x, alg.max_error_x);
    aux_check_limit(out.error_y, alg.max_error_y);
    // 4. the sets of x and of y must be finite
    priv_check_finite(out.time_interval);
    priv_check_finite(out.time_point);
    priv_check_finite(out.algebraic);
    // 5. the step
    return out;
}

Zonotope priv_dae_algebraic(const DaeRelation &rel, const Zonotope &R) {
    // 1. every point as a zonotope with one zero generator per axis: they count toward the order
    const Tensor x0 = rel.x * -1.0, y0 = rel.y;
    const Zonotope Rrel = R + Zonotope(x0, x0.zeros_like({x0.size(0), x0.size(0)}));
    const Zonotope Y(y0, y0.zeros_like({y0.size(0), y0.size(0)}));
    // 2. the box of w with one generator per axis
    const Tensor c = rel.w.center();
    const Tensor r = (rel.w.sup() - c).maximum(c - rel.w.inf());
    // 3. y* - S (R - x*) + W
    return (Y + Rrel.linear_map(rel.S * -1.0)) + Zonotope(c, r.expand_dims(-1).diag());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
