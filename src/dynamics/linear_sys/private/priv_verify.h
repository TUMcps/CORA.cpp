// priv_verify - the private functions behind linear_sys verify, as CORA's @linearSys/private
//
// Not for callers of the class: verify uses them.
//
// Syntax:
//           priv_verify_ra_support_function(sys, params, specs, options);
//           priv_verify_ra_zonotope(sys, ...);
//
// See also: linear_sys.h, verify.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/reach_avoid_krylov.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace cora::dynamics {

struct VerifyZonotopeTrace; // the grids and witnesses of a run, priv_verify_zonotope_pass.h
struct VerifyKrylovTrace;   // the directions and windows of a run, priv_verify_krylov.h

/// The input in canonical form x' = A x + u, u in u_trans + GU [-1, 1]^k: u_trans = B center(U)
/// and GU = B generators(U), without zero generators (GU (n, 0) if there are none); n states
/// and p outputs.
struct CanonicalInput {
    Tensor u_trans, GU;
    int64_t n = 0, p = 0;
};
CanonicalInput priv_canonical_input(const LinearSys &sys, const sets::Zonotope &U);

/// A halfspace {y | a'y <= b} of a specification.
struct SpecRow {
    std::vector<double> a;
    double b = 0;
};

/// The halfspaces of the polytope of a safe or unsafe specification, read from its own constraints
/// (an equality as two rows). The only place where verify uses the representation of the set; a
/// set that is not a Polytope, or a custom specification, is refused.
std::vector<SpecRow> priv_spec_rows(const specification::Specification &spec);

/// The specifications of the outputs C x + D u + k + F v as those of C x: with `outer` a "verified"
/// carries over to the outputs, else a counterexample.
std::vector<specification::Specification>
priv_output_specs(const std::vector<specification::Specification> &specs, const LinearSys &sys,
                  const ReachProblem<> &problem, bool outer);

/// The algorithm "reachavoid:supportFunc": the support function of the affine solution along
/// the specification directions, with an adaptive step size. The inputs are checked by verify.
VerifyResult priv_verify_ra_support_function(const LinearSys &sys, const sets::Zonotope &R0,
                                             const sets::Zonotope &U, double t_final,
                                             const std::vector<specification::Specification> &specs,
                                             const alg::ReachAvoidSupportFunction &options);

/// One pass of priv_verify_ra_support_function for the oracle tests, as CORALean traces it: r rows,
/// the matrices row-major with one row per step (E and up per time point); a falsifying pass lists
/// the steps up to the falsification.
struct VerifySupportPassRecord {
    double time_step = 0;
    int steps = 0;
    bool weighted = false; ///< a pass of the run with a weight of priv_verify_growth
    std::string outcome;   ///< notConverged, noBound, tooLarge, overflow, falsified or decided
    bool ran = false;      ///< whether the pass reached its steps: all below are its values
    int rows = 0;          ///< r
    double r_d = 0, Y = 0, f = 0, beta_f = 0, beta_w = 0, beta_g = 0, beta_u = 0;
    std::vector<double> E, up;                                 ///< (listed + 1) x r
    std::vector<double> curv, input_g, cw, cwd, cov, cin, low; ///< listed x r
    std::vector<bool> flag;                                    ///< listed x r
};

/// The record the passes of priv_verify_ra_support_function are appended to (none: nullptr, the
/// default), for the oracle tests; the verification is the same bit for bit with one.
void priv_trace_verify_support(std::vector<VerifySupportPassRecord> *record);

/// The algorithm "reachavoid:zonotope": adaptive zonotope reachable sets with a bound on their
/// error to the exact sets, refined until the outer and inner approximations decide.
VerifyResult priv_verify_ra_zonotope(const LinearSys &sys, const sets::Zonotope &R0,
                                     const sets::Zonotope &U, double t_final,
                                     const std::vector<specification::Specification> &specs,
                                     VerifyZonotopeTrace *trace = nullptr);

/// The algorithm "reach_avoid_krylov": Krylov subspaces of the specification directions under A',
/// the support function of the output set bounded per step, the step halved until it decides.
VerifyResult priv_verify_ra_krylov(const LinearSys &sys, const sets::Zonotope &R0,
                                   const sets::Zonotope &U, double t_final,
                                   const std::vector<specification::Specification> &specs,
                                   const alg::ReachAvoidKrylov &alg,
                                   VerifyKrylovTrace *trace = nullptr);

/// The seconds since `start`: the computation time of verify (CORA's tComp).
inline double priv_seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

/// The inverse of a square matrix, empty if it is (numerically) singular.
std::optional<Tensor> priv_inverse(const Tensor &A);

/// Flushes denormal numbers to zero while it lives: the powers and squarings of a stiff matrix
/// underflow through the denormal range, where every product is slow, and nothing there counts.
struct VerifyFlushDenormals {
#if defined(__SSE2__) || defined(_M_X64)
    unsigned saved = _mm_getcsr();
    VerifyFlushDenormals() { _mm_setcsr(saved | 0x8040); }
    ~VerifyFlushDenormals() { _mm_setcsr(saved); }
#endif
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
