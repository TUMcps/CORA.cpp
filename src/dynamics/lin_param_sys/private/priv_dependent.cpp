// priv_dependent - a step whose constant input shares the parameters of the matrix
//
//           z = (x, 1), z' = [A(p) u(p); 0 0] z + (v(t), 0), p in [-1, 1]^h
//
// The extended matrix is a matrix zonotope of the parameters p; its generator i is [G_i g_i; 0 0].
// The step is that of a linear parametric system: the exponential M of the extended matrix, the
// segments from z to M z with the curvature F z, and the input solution of (v, 0). The last
// coordinate, which is 1, is dropped.
//
// Syntax:
//           DependentStepper step(A, u, type, r, eta, terms);
//           auto [R_ti, R_tp] = step.homogeneous(R);
//           Zonotope S = step.input(V);
//
// Inputs:
//           A - the matrix zonotope of the system matrices (n, n), h generators
//           u - the constant input, a zonotope (n) whose generator i has the parameter p_i
//           type - whether the parameters are constant or vary in time
//           r - the step size
//           eta - the order of the Taylor series
//           terms - the orders of the series kept as a matrix zonotope
//           R - the set at the start of the step, a zonotope (n)
//           V - the set of v(t), a zonotope (n)
//
// Outputs:
//           R_ti - the states over the step without v
//           R_tp - the states at its end without v
//           S - what v adds, over the step and at its end
//
// See also: init_reach_input_dependence, priv_mapping_matrix

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/private/priv_dependentHomSol.m
// CORA: contDynamics/@linParamSys/private/priv_highOrderMappingMatrix.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/lin_param_sys/private/priv_dependent.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv.h"

#include <cstdint>
#include <optional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The matrix or the matrices M (..., n, n) with the columns u (..., n) and a row of zeros.
Tensor aux_extended_matrix(const Tensor &M, const Tensor &u) {
    const Tensor top = Tensor::concat({M, u.expand_dims(-1)}, -1);
    return Tensor::concat({top, top.slice(-2, 0, 1).zeros_like()}, -2);
}

/// The system z' = [A u; 0 0] z.
LinParamSys aux_extended_system(const Zonotope &A, const Zonotope &u, ParamType type) {
    return LinParamSys(Zonotope::matrix(aux_extended_matrix(A.center(), u.center()),
                                        aux_extended_matrix(A.generators(), u.generators())),
                       std::nullopt, std::nullopt, type);
}

/// The set {(x, last) | x in R}.
Zonotope aux_extended_set(const Zonotope &R, double last) {
    const Tensor &c = R.center(), &G = R.generators();
    return Zonotope(Tensor::concat({c, c.full_like({1}, last)}, 0),
                    Tensor::concat({G, G.zeros_like({G.size(0), 1})}, 1));
}

/// The first n coordinates of Z.
Zonotope aux_states(const Zonotope &Z, int64_t n) {
    return Zonotope(Z.center().slice(0, 0, n), Z.generators().slice(1, 0, n));
}

} // namespace


// ===========================================  MAIN  =========================================== //

DependentStepper::DependentStepper(const Zonotope &A, const Zonotope &u, ParamType type, double r,
                                   int eta, int terms)
    : n_(u.dim()), r_(r),
      series_(priv_mapping_matrix(aux_extended_system(A, u, type), r, eta, terms)),
      F_(priv_tie(series_, eta)) {}

std::pair<Zonotope, Zonotope> DependentStepper::homogeneous(const Zonotope &R) const {
    // 1. the extended set z = (x, 1)
    const Zonotope Z = aux_extended_set(R, 1.0);
    // 2. its map by the series, the interval part around its center
    const Tensor mid = series_.rest.center();
    const Zonotope end = (series_.zono + mid) * Z + (series_.rest + mid * (-1.0)) * Z;
    // 3. the segments and their curvature
    const Zonotope over = Z.enclose(end) + F_ * Z;
    // 4. the states
    return {aux_states(over, n_), aux_states(end, n_)};
}

Zonotope DependentStepper::input(const Zonotope &V) const {
    // 1. the input solution of the extended input (v, 0)
    return aux_states(priv_error_solution(series_, aux_extended_set(V, 0.0), r_), n_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
