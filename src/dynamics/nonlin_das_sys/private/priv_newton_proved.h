// priv_newton_proved - whether a zero of a system is proved near a point
//
// See also: steady_state, consistent_initial_state

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"

#include <vector>

namespace cora::dynamics {

/// g as a system with the states y and the inputs (x, u).
NonlinearSys priv_algebraic_system(const NonlinDASys &sys);

/// The approximate inverse of the Jacobian of f(., u) at c, row by row: the hint of the test.
std::vector<double> priv_newton_inverse(const NonlinearSys &sys, const Tensor &like,
                                        const std::vector<double> &c, const std::vector<double> &u);

/// Whether f(z, u) = 0 is proved to have exactly one solution z at most r from c in every
/// coordinate: Krawczyk's operator with the approximate inverse R maps the box into itself.
bool priv_newton_test(const NonlinearSys &sys, const Tensor &like, const std::vector<double> &c,
                      const std::vector<double> &u, double r, const std::vector<double> &R);

/// How far from the point z the solution may lie: 1e-8, or that share of its largest entry.
double priv_newton_radius(const std::vector<double> &z);

/// While results are checked (linprog_checked), fails unless a zero of f(., u) is proved within
/// priv_newton_radius of c.
void priv_require_zero(const NonlinearSys &sys, const Tensor &like, const std::vector<double> &c,
                       const std::vector<double> &u);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
