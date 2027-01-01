// priv_inner_sets - what the inner approximations of a nonlinear system share
//
// For inner_scaling, inner_projection and inner_parallelotope.
//
// Syntax:
//           Parallelotope X = priv_parallelotope(P, n);
//           NonlinearSys aug = priv_sensitivity_system(sys, zero_input);
//           std::optional<MidRad> B = priv_miranda_box(f0, J, distinct);
//
// See also: inner_scaling.h, inner_projection.h, inner_parallelotope.h

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: shared helpers of the inner approximations of nonlinearSys.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <Eigen/Dense>
#include <cstdint>
#include <optional>

namespace cora::dynamics {

/// The parallelotope {c + G a | a in [-1, 1]^n}, G (n, n) with one generator per column.
struct Parallelotope {
    Eigen::VectorXd c; ///< the center (n)
    Eigen::MatrixXd G; ///< the generators (n, n)

    /// The same set as a zonotope, made like `like`.
    sets::Zonotope zonotope(const Tensor &like) const;
};

/// The parallelotope that the polytope is; Error::not_supported if it is none of full dimension.
Parallelotope priv_parallelotope(const sets::Polytope &P, int64_t n);

/// The system of z = (x, vec J): x' = f(x, u), J' = df/dx(x, u) J, J row by row. With zero_input
/// the inputs are the constant 0.
NonlinearSys priv_sensitivity_system(const NonlinearSys &sys, bool zero_input);

/// The range of each entry of a matrix: a midpoint and a radius.
struct MidRad {
    Eigen::MatrixXd mid; ///< the midpoints
    Eigen::MatrixXd rad; ///< the radii
};

/// The box of values v such that f(a) = v has a solution a in [-1, 1]^n for every f with
/// f(0) in f0 (n, 1) and df/da in J (n, n), each component with one factor of its own. With
/// `distinct` false each side holds for its component alone. None: empty.
std::optional<MidRad> priv_miranda_box(const MidRad &f0, const MidRad &J, bool distinct);

/// The reach of the outer approximation by the algorithm options.outer_alg ("linearization" or
/// "polynomialization") with the options of that name; polynomialization is for polynomial sets.
template <class Options>
ReachSet<sets::PolyZonotope> priv_outer_reach(const NonlinearSys &sys,
                                              const ReachProblem<sets::PolyZonotope> &problem,
                                              const Options &options) {
    if (options.outer_alg == "polynomialization") {
        return sys.reach(problem, alg::Polynomialization{.time_step = options.time_step,
                                                         .taylor_terms = options.taylor_terms,
                                                         .zonotope_order = options.zonotope_order});
    }
    return sys.reach(problem, alg::Linearization{.time_step = options.time_step,
                                                 .taylor_terms = options.taylor_terms,
                                                 .zonotope_order = options.zonotope_order,
                                                 .tensor_order = options.tensor_order,
                                                 .error_order = options.error_order,
                                                 .intermediate_order = options.intermediate_order});
}

/// An Eigen matrix as a tensor made like `like`, shape (rows, cols).
Tensor priv_tensor_of(const Tensor &like, const Eigen::MatrixXd &M);

/// A tensor (rows, cols), or (rows) as a column, as an Eigen matrix.
Eigen::MatrixXd priv_matrix_of(const Tensor &t);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
