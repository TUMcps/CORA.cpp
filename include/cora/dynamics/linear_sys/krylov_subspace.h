// krylov_subspace - the subspaces of the Krylov methods of linear systems and their error tests
//
// The vector v of a state set is propagated as e^{A t} v ~ |v| V e^{H t} e_1 in the Arnoldi basis V
// and Hessenberg matrix H of order k. Reachability with alg::Krylov grows k by the bound of
// Jawecki et al. [2]; the two tests of this file are the others: the estimate of Saad [1], which
// bounds the Taylor series of e^{H tau} over the whole interval of a time step by an interval
// matrix [3], and the integral estimate of Wang and Ye [4]. A is only multiplied, so it may be
// sparse. The systems are x' = A x.
//
// Syntax:
//           KrylovBasis B = krylov_subspace::saad(sys, v, first_order, options);
//           KrylovBasis B = krylov_subspace::wang(sys, v, first_order, options);
//           KrylovSubspaces S = krylov_subspace::saad_set(sys, Z, options);
//           KrylovExponential E = krylov_subspace::exponential(sys, Z, time_step, order);
//
// See also: algorithms/krylov.h, linear_sys.h
//
// References:
//    [1] Y. Saad. "Analysis of some Krylov subspace approximations to the matrix exponential
//        operator", SIAM Journal on Numerical Analysis 29(1), 1992, pp. 209-228.
//    [2] T. Jawecki, W. Auzinger, O. Koch. "Computable upper error bounds for Krylov
//        approximations to matrix exponentials and associated phi-functions", BIT Numerical
//        Mathematics, 2020.
//    [3] M. Althoff, B. Krogh. "Avoiding geometric intersection operations in reachability
//        analysis of hybrid systems", HSCC 2012.
//    [4] H. Wang, Q. Ye. "Error bounds for the Krylov subspace methods for computations of matrix
//        exponentials", SIAM Journal on Matrix Analysis and Applications 38(1), 2017.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declarations of the Krylov subspace functions; each file tags its CORA file

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics::krylov_subspace {

/// What the order tests need: the time of the test and the growth of the order.
struct Options {
    /// The step of the time grid of the integral of the test (Saad: 100 times it, at most t_final).
    double time_step = 0;
    /// The final time of the reachability problem.
    double t_final = 0;
    /// The tolerance of the error estimate, relative to |v|.
    double krylov_error = numerics::kKrylovError;
    /// How much the order grows per try.
    int64_t krylov_step = 20;
};

/// A Krylov subspace of v: the basis V (n, k), the Hessenberg matrix H (k, k), the scale |v|, the
/// order k, the error estimate (absolute) and whether it meets the tolerance (else n was reached).
struct KrylovBasis {
    /// The orthonormal basis.
    Tensor V;
    /// The Hessenberg matrix.
    Tensor H;
    /// The norm of the start vector.
    double norm = 0;
    /// The order of the subspace.
    int64_t order = 0;
    /// The estimate of the error of |v| V e^{H t_final} e_1.
    double bound = 0;
    /// Whether the estimate is within the tolerance times |v|.
    bool ok = false;
};

/// The subspaces of the center and the generators of a zonotope; none for a zero vector.
struct KrylovSubspaces {
    /// The subspace of the center.
    std::optional<KrylovBasis> center;
    /// The subspaces of the generators, one per generator.
    std::vector<std::optional<KrylovBasis>> generators;
};

/// The set propagated over one time step in fixed Krylov subspaces, and the box of its error.
struct KrylovExponential {
    /// The set e^{A dt} Z in the subspaces, with the error box as generators.
    sets::Zonotope set;
    /// The box of the error of the subspaces alone.
    sets::Zonotope error;
};

/// The subspace of v in which Saad's estimate of the error at t_final is at most krylov_error |v|.
KrylovBasis saad(const LinearSys &sys, const Tensor &v, int64_t first_order,
                 const Options &options);

/// The subspace of v in which the integral estimate of Wang and Ye is at most krylov_error |v|.
KrylovBasis wang(const LinearSys &sys, const Tensor &v, int64_t first_order,
                 const Options &options);

/// The subspaces of Z by Saad's estimate; the order found for one vector starts the next.
KrylovSubspaces saad_set(const LinearSys &sys, const sets::Zonotope &Z, const Options &options);

/// The center and generators of Z propagated over time_step in subspaces of the fixed order.
KrylovExponential exponential(const LinearSys &sys, const sets::Zonotope &Z, double time_step,
                              int64_t order);

} // namespace cora::dynamics::krylov_subspace

// ---------------------------------------  END OF CODE  ---------------------------------------- //
