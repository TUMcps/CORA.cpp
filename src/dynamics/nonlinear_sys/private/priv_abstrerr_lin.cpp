// priv_abstrerr_lin - the linearization error of a step of a nonlinear system
//
// R is the reachable set of the step relative to x*, z = (x, u) its states and the inputs, dz the
// box of z - z*. At tensorOrder 2 the error of component i is the Lagrange remainder
//     l_i = 1/2 |dz|' max|H_i(Z)| |dz|,
// with H_i the Hessian over the box Z of z, and the error set is the box [-l, l]. At tensorOrder 3
// the second-order term is kept as the set 1/2 quadMap(R x U, H(z*)) (R reduced to error_order),
// and the third-order remainder 1/6 sum_j dz_j (dz' T_ij(Z) dz) is added as a box; the sum is
// reduced to intermediate_order and l is the bound of its box. The boxes of x and u are joined with
// the linearization point, so that the Hessian region holds it (see docs/cora-differences.md).
//
// Syntax:
//           AbstractionError e = priv_abstrerr_lin(sys, R, lin, U0, alg);
//
// Inputs:
//           sys - the system
//           R - the set relative to lin.x_star
//           lin - the linearization
//           U0 - the centered input set (none without inputs)
//           alg - tensor_order, error_order and intermediate_order
//
// Outputs:
//           e - the bound l (n, 1) and the error set
//
// See also: priv_lin_reach, NonlinearSys::hessian_enclosure, third_order_enclosure
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008.

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@contDynamics/private/priv_abstrerr_lin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;
using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The boxes ---------------------------------------------------------------------------------------

/// A box's bound (n) as the column (n, 1) the ranges and the remainder are written on.
Tensor aux_col(const Tensor &bound) { return bound.expand_dims(-1); }

/// The column of the entries.
Tensor aux_column(const std::vector<Tensor> &entries) { return Tensor::concat(entries, -2); }

/// max(|inf|, |sup|) of a box.
Tensor aux_abs_max(const Tensor &lo, const Tensor &hi) { return lo.abs().maximum(hi.abs()); }

/// The bounds of z - z* as ranges (1, 1): the box of R, then that of U0.
std::vector<Range> aux_dz(const Interval &IHx, const std::optional<Interval> &IHu) {
    std::vector<Range> dz;
    for (const Interval *I : {&IHx, IHu ? &*IHu : nullptr}) {
        if (!I) {
            continue;
        }
        const std::vector<Tensor> lo = priv_column_entries(I->inf().expand_dims(-1)),
                                  hi = priv_column_entries(I->sup().expand_dims(-1));
        for (std::size_t j = 0; j < lo.size(); ++j) {
            dz.emplace_back(lo[j], hi[j]);
        }
    }
    return dz;
}

/// A NaN or infinite remainder fails with reach_set_explosion.
void aux_check_finite(const Tensor &l) {
    for (const double v : l.data()) {
        if (!std::isfinite(v)) {
            CORA_FAIL(Error::reach_set_explosion,
                      "the Lagrange remainder exploded (the time_step may be too large)");
        }
    }
}

/// tensorOrder 3: the box 1/6 sum_j dz_j (dz' T_ij dz) per component, over the j with an entry
/// of T_ij that is not identically 0; none if there is no such entry at all.
std::optional<Interval> aux_third_order(const std::vector<std::optional<Range>> &T,
                                        const std::vector<Range> &dz, int64_t n) {
    const auto d = int64_t(dz.size());
    const Range zero(dz[0].lo.zeros_like());
    std::vector<Tensor> lo, hi;
    bool any = false;
    for (int64_t i = 0; i < n; ++i) {
        Range sum = zero;
        for (int64_t j = 0; j < d; ++j) {
            const std::size_t base = std::size_t((i * d + j) * d * d);
            bool nonzero = false;
            for (int64_t kl = 0; kl < d * d && !nonzero; ++kl) {
                nonzero = T[base + kl].has_value();
            }
            if (!nonzero) {
                continue;
            }
            any = true;
            // (dz' T_ij) dz, the row first
            Range quad = zero;
            for (int64_t l = 0; l < d; ++l) {
                Range r = zero;
                for (int64_t k = 0; k < d; ++k) {
                    if (const auto &t = T[base + std::size_t(k * d + l)]) {
                        r = r + dz[k] * *t;
                    }
                }
                quad = quad + r * dz[std::size_t(l)];
            }
            sum = sum + quad * dz[std::size_t(j)];
        }
        sum = sum * (1.0 / 6);
        lo.push_back(sum.lo);
        hi.push_back(sum.hi);
    }
    if (!any) {
        return std::nullopt;
    }
    return Interval(aux_column(lo).squeeze(-1), aux_column(hi).squeeze(-1));
}


// The error of the step ---------------------------------------------------------------------------

/// The Ranges (columns) of the box around the point: the box joined with the point's origin.
Range aux_range(const Interval &box, const Tensor &point) {
    const Tensor col = point.expand_dims(-1);
    return Range(aux_col(box.inf()) + col, aux_col(box.sup()) + col);
}

/// tensorOrder 2: the error as the box of the Lagrange remainder.
AbstractionError aux_second_order(const NonlinearSys &sys, const Interval &IHx,
                                  const std::optional<Interval> &IHu, const Range &x_box,
                                  const std::optional<Range> &u_box) {
    // the box of the states and inputs of the remainder is regular
    priv_check_domain(sys, x_box, u_box);
    // the largest |z - z*| per coordinate
    std::vector<Tensor> dz = priv_column_entries(aux_col(aux_abs_max(IHx.inf(), IHx.sup())));
    if (IHu) {
        for (Tensor &e : priv_column_entries(aux_col(aux_abs_max(IHu->inf(), IHu->sup())))) {
            dz.push_back(std::move(e));
        }
    }
    // the Hessian over the box
    const Tensor l =
        priv_second_order_remainder(sys.hessian_enclosure(x_box, u_box), dz, sys.dim());
    aux_check_finite(l);
    return {l, Zonotope(l.zeros_like().squeeze(-1), l.diag())};
}

/// tensorOrder 3: the quadratic term as a set, the cubic remainder as a box.
AbstractionError aux_third_order_error(const NonlinearSys &sys, const Zonotope &R,
                                       const Linearized &lin, const std::optional<Zonotope> &U0,
                                       const alg::Linearization &alg, const Interval &IHx,
                                       const std::optional<Interval> &IHu, const Range &x_box,
                                       const std::optional<Range> &u_box) {
    // the box of the states and inputs of the remainder is regular
    priv_check_domain(sys, x_box, u_box);
    const Zonotope R_red = R.reduce(alg.error_order);
    const Zonotope Z = U0 ? R_red.cart_prod(*U0) : R_red;
    const std::optional<Tensor> u_star = U0 ? std::optional<Tensor>(lin.u_star) : std::nullopt;
    const Zonotope second = Z.quad_map(sys.hessian(lin.x_star, u_star)) * 0.5;
    const std::optional<Interval> third =
        aux_third_order(sys.third_order_enclosure(x_box, u_box), aux_dz(IHx, IHu), sys.dim());
    const Zonotope V = (third ? second + third->zonotope() : second).reduce(alg.intermediate_order);
    const Interval box = V.interval();
    return {aux_col(aux_abs_max(box.inf(), box.sup())), V};
}

/// The quadratic form 1/2 dz' max|H_i| dz of one component: (dz' H) dz, the row dz' H first, as
/// MATLAB multiplies from the left.
Tensor aux_quadratic_form(const std::vector<std::optional<Range>> &H, const std::vector<Tensor> &dz,
                          int64_t i) {
    const auto d = int64_t(dz.size());
    Tensor sum = dz[0].zeros_like();
    for (int64_t k = 0; k < d; ++k) {
        Tensor row = dz[0].zeros_like();
        for (int64_t j = 0; j < d; ++j) {
            if (const auto &h = H[std::size_t((i * d + j) * d + k)]) {
                row = row + dz[std::size_t(j)].multiply(aux_abs_max(h->lo, h->hi));
            }
        }
        sum = sum + row.multiply(dz[std::size_t(k)]);
    }
    return sum * 0.5;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The entries of a column (n, 1) as n tensors of shape (1, 1).
std::vector<Tensor> priv_column_entries(const Tensor &column) {
    // 1. the entries are the slices of the transposed row
    const Tensor row = column.matrix_transpose();
    // 2. the entries
    std::vector<Tensor> out;
    out.reserve(std::size_t(column.shape()[0]));
    // 3. one slice per entry
    for (int64_t i = 0; i < column.shape()[0]; ++i) {
        out.push_back(row.slice(-1, i, i + 1));
    }
    // 4. the entries
    return out;
}


// The remainders ----------------------------------------------------------------------------------

/// tensorOrder 2: 1/2 dz' max|H_i| dz per component over the nonzero entries of the Hessian.
Tensor priv_second_order_remainder(const std::vector<std::optional<Range>> &H,
                                   const std::vector<Tensor> &dz, int64_t n) {
    // 1. one remainder per component
    std::vector<Tensor> l;
    l.reserve(std::size_t(n));
    // 2. the quadratic form of each component
    for (int64_t i = 0; i < n; ++i) {
        l.push_back(aux_quadratic_form(H, dz, i));
    }
    // 3. the column of the remainders
    return aux_column(l);
}


Interval priv_with_origin(const Interval &I) {
    // 1. the point 0 (the linearization point in relative coordinates)
    const Tensor zero = I.inf().zeros_like();
    // 2. the box and the point
    return I.enclose(Interval(zero, zero));
}

std::optional<Interval> priv_third_order_box(const NonlinearSys &sys, const Interval &IHx0,
                                             const std::optional<Interval> &IHu0,
                                             const Linearized &lin) {
    // 1. the box with the point of the linearization
    return priv_third_order_box(sys, IHx0, IHu0, lin.x_star, lin.u_star);
}

std::optional<Interval> priv_third_order_box(const NonlinearSys &sys, const Interval &IHx0,
                                             const std::optional<Interval> &IHu0,
                                             const Tensor &x_star, const Tensor &u_star) {
    // 1. the boxes joined with the linearization point
    const Interval IHx = priv_with_origin(IHx0);
    std::optional<Interval> IHu;
    // 2. the box of the inputs, if there are any
    if (IHu0) {
        IHu = priv_with_origin(*IHu0);
    }
    // 3. the Hessian region as ranges
    const Range x_box = aux_range(IHx, x_star);
    std::optional<Range> u_box;
    // 4. of the inputs too
    if (IHu) {
        u_box = aux_range(*IHu, u_star);
    }
    // 5. the box of the third-order remainder
    return aux_third_order(sys.third_order_enclosure(x_box, u_box), aux_dz(IHx, IHu),
                           sys.output_dim());
}

AbstractionError priv_abstrerr_lin(const NonlinearSys &sys, const Zonotope &R,
                                   const Linearized &lin, const std::optional<Zonotope> &U0,
                                   const alg::Linearization &alg) {
    // 1. the box of x - x* and the Hessian region of x
    const Interval IHx = priv_with_origin(R.interval());
    const Range x_box = aux_range(IHx, lin.x_star);
    // 2. the same for the inputs
    std::optional<Interval> IHu;
    std::optional<Range> u_box;
    // 3. if there are any
    if (U0) {
        IHu = priv_with_origin(U0->interval());
        u_box = aux_range(*IHu, lin.u_star);
    }
    // 4. the Lagrange remainder as the box of the error
    if (alg.tensor_order == 2) {
        return aux_second_order(sys, IHx, IHu, x_box, u_box);
    }
    // 5. the quadratic term as a set, the cubic remainder as a box
    return aux_third_order_error(sys, R, lin, U0, alg, IHx, IHu, x_box, u_box);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
