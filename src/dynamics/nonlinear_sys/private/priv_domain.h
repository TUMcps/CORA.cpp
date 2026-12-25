// priv_domain - the check that the dynamics are defined and smooth on a box
//
// f, its Jacobian and its Hessian are read over boxes by the steps of reach; an enclosure there
// only holds where every operation is defined and smooth on the whole box: a divisor and the base
// of a negative power exclude 0, the argument of log and sqrt is above 0 and tan has no pole, for
// f and for its first and second derivatives. The partial operations of f are collected once per
// system; a system without one is regular on every box, so its check is skipped. The derivative
// trees divide by the divisors and arguments of f alone (and by powers of the base of a negative
// power), so they are decided from the boxes of the arguments of f.
// A check returns nothing and raises Error::out_of_domain where a box leaves the domain, and
// Error::reach_set_explosion where a range over it is not finite.
//
// Syntax:
//           model = priv_make_model(f, jacobian, hessian, r, d);
//           priv_check_domain(sys, like, x, u);
//           priv_check_domain(sys, x, u);
//           priv_check_twice_derivable(sys, x, u);
//           priv_check_twice_derivable(f, z);
//
// Inputs:
//           f - the components of the dynamics
//           jacobian - the Jacobian of the system
//           hessian - the Hessians of the system
//           r - the number of components
//           d - the number of variables
//           sys - the system
//           z - the ranges of the variables of f
//           like - a tensor that gives the backend
//           x - the box of the states, as bounds or as a range of columns (n, 1)
//           u - the box of the inputs, bounds or columns (m, 1); none without inputs
//
// Outputs:
//           model - the partial operations and the derivative trees
//
// See also: priv_abstrerr_lin.cpp, priv_lin_loop.h, expr.h

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: the declarations of the domain check of the dynamics.
// CORA.cpp: coracpp/expr/enclose

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace cora::dynamics {

/// An operation of f that is only defined on part of the reals, and the argument that decides it.
struct PartialOperation {
    tensor::ExprOp op;     ///< the operation: div, pow (a negative power), rpow, log, tan, ...
    tensor::Expr argument; ///< the divisor of a division, else the argument of the operation
    int exponent;          ///< the exponent of a negative power
    bool variable;         ///< whether the argument depends on a state or an input
    bool smooth = false;   ///< a real power above 2: it has two derivatives also at 0
};

/// What the steps of reach evaluate: the operations with a domain and the derivatives. For an f
/// without such an operation and without a division the derivatives are those of the system.
struct ProvenModel {
    std::vector<PartialOperation> partial; ///< the inner operations before the outer ones
    std::vector<tensor::Expr> jacobian;    ///< row-major (i, j) over z = (x, u)
    std::vector<tensor::Expr> hessian;     ///< row-major (i, j, k)
    bool rounded = false; ///< a square root or a power from 4 on: enclosed by priv_enclose
    bool slope = false;   ///< a square root: a Jacobian at a point is no point
    bool divides = false; ///< a division: its derivative is priv_diff's, not Expr::diff's
};

/// The model of f with the derivatives of the system: where f has partial operations or a
/// division, its trees are derived by priv_diff instead. The Hessian entries (j, k) and (k, j) are
/// one tree.
std::shared_ptr<const ProvenModel> priv_make_model(const std::vector<tensor::Expr> &f,
                                                   const std::vector<tensor::Expr> &jacobian,
                                                   const std::vector<tensor::Expr> &hessian,
                                                   int64_t r, int64_t d);

/// The model of the system, made by its constructor.
const ProvenModel &priv_model(const NonlinearSys &sys);

/// The derivative of e by variable i with the rules of the proven derivatives (DynExpr.diff).
tensor::Expr priv_diff(const tensor::Expr &e, int i);

/// The ranges of the expressions over the variables z, rounded as the proven enclosures: the lower
/// end of a square root is a / sqrt(a), a power of a bound is multiplied out factor by factor.
std::vector<tensor::Range> priv_enclose(const std::vector<tensor::Expr> &exprs,
                                        const std::vector<tensor::Range> &z);

/// The variables as ranges of single entries: those of the columns x (n, 1), then of u (m, 1).
std::vector<tensor::Range> priv_range_variables(const tensor::Range &x,
                                                const std::optional<tensor::Range> &u);

/// The Jacobians at the point x (n) and u (m): the midpoints of the enclosures of the derivatives
/// over the point.
Jacobians priv_jacobians(const NonlinearSys &sys, const Tensor &x, const std::optional<Tensor> &u);

/// The term ([J(z*)] - A)(X - x*) + ([J(z*)] - B)(U - u*) of the remainder, A and B the midpoints
/// of the enclosed Jacobians: empty for a total f, whose Jacobians at a point are points.
Box priv_slope(const NonlinearSys &sys, const Tensor &like, const Box &X,
               const std::optional<Box> &U, const Vec &x_star, const Vec &u_star);

/// sys.enclosure and sys.hessian_enclosure as the steps of reach take them: by the trees of the
/// model, rounded as priv_enclose.
tensor::Range priv_field_enclosure(const NonlinearSys &sys, const tensor::Range &x,
                                   const std::optional<tensor::Range> &u);
Hessians priv_hessian_enclosure(const NonlinearSys &sys, const tensor::Range &x,
                                const std::optional<tensor::Range> &u);

/// Raises Error::out_of_domain where the box x (n) and u (m) leaves the domain of f or of its
/// derivatives.
void priv_check_domain(const NonlinearSys &sys, const Tensor &like, const Box &x,
                       const std::optional<Box> &u);

/// The same for the box of the window Rmax joined with x*, and that of U joined with its center.
void priv_check_window(const NonlinearSys &sys, const Tensor &like, const sets::Zonotope &Rmax,
                       const std::optional<sets::Zonotope> &U, const Vec &x_star);

/// The same for the box as ranges of columns (n, 1) and (m, 1).
void priv_check_domain(const NonlinearSys &sys, const tensor::Range &x,
                       const std::optional<tensor::Range> &u);

/// The same at the expansion point of a linearization, x (n) and u (m).
void priv_check_domain_point(const NonlinearSys &sys, const Tensor &x_star, const Tensor &u_star);

/// Raises Error::reach_set_explosion where a range of f or of a derivative has a NaN or infinite
/// end: it bounds nothing.
void priv_check_finite(const std::vector<tensor::Range> &ranges);
void priv_check_finite(const Hessians &ranges);

/// Raises Error::out_of_domain unless f is twice differentiable at every point of the box x (n) and
/// u (m), as ranges of columns: a real power above 2 may reach 0, the other operations as above.
void priv_check_twice_derivable(const NonlinearSys &sys, const tensor::Range &x,
                                const std::optional<tensor::Range> &u);

/// The same for the expressions f over the variables z, which the message numbers x1, x2, ...
void priv_check_twice_derivable(const std::vector<tensor::Expr> &f,
                                const std::vector<tensor::Range> &z);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
