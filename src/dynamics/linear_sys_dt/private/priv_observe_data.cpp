// priv_observe_data - the data of the set-based observers of a discrete-time linear system
//
// Brings the problem of observe to what every observer reads: the measurements without the known
// parts of the output, y(k) - D u(k) - k, the known part of each step, B u(k) + c, and the sets
// in the state and the output space, E W and F V (W and V themselves without E and F). Raises
// Error::wrong_value if X0 or the measurements are missing; Error::dimension_mismatch if a set,
// the measurements or the input do not fit the system; Error::not_supported for a set that is no
// zonotope, constrained zonotope, interval or ellipsoid.
//
// Syntax:
//           ObserveData d = priv_observe_data(sys, problem);
//           Zonotope Z = priv_observe_zonotope(S, like, dim, what);
//           Tensor G = priv_observe_columns(S, like, dim, what);
//           Ellipsoid E = priv_observe_ellipsoid(S, what);
//
// Inputs:
//           sys - a linear discrete-time system
//           problem - the problem of observe
//           S - a set of the data, or none
//           like - a tensor of the dtype and device of the result
//           dim - the dimension of the point 0 for none
//           what - the name of the set in the message
//
// Outputs:
//           d - the matrices A and C, the measurements y, the known parts drift and the sets
//           Z - the zonotope; Error::not_supported for another class
//           G - its generators (dim, m), one per column, m >= 1
//           E - the ellipsoid; Error::not_supported for another class
//
// See also: observe, linear_observe.h

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the checks and the known parts of the problem of the observers.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys_dt/algorithms/observe_problem.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The sets and the checks -------------------------------------------------------------------------

/// The set S of dimension dim mapped by M (none: the set itself); an interval becomes a zonotope.
sets::Set aux_mapped(const sets::Set &S, const std::optional<Tensor> &M, int64_t dim,
                     const std::string &what) {
    if (S->dim() != dim) {
        CORA_FAIL(Error::dimension_mismatch, what + " must have dimension " + std::to_string(dim) +
                                                 ", got " + std::to_string(S->dim()));
    }
    if (S.is<sets::Zonotope>() || S.is<sets::Interval>()) {
        const sets::Zonotope Z = S.is<sets::Zonotope>() ? S.as<sets::Zonotope>()
                                                        : sets::Zonotope(S.as<sets::Interval>());
        return M ? sets::Set(Z.linear_map(*M)) : sets::Set(Z);
    }
    if (S.is<sets::ConZonotope>()) {
        return M ? sets::Set(S.as<sets::ConZonotope>().linear_map(*M)) : S;
    }
    if (S.is<sets::Ellipsoid>()) {
        return M ? sets::Set(S.as<sets::Ellipsoid>().linear_map(*M)) : S;
    }
    CORA_FAIL(Error::not_supported, what +
                                        " must be a zonotope, a constrained zonotope, an "
                                        "interval or an ellipsoid, got a " +
                                        S.class_name());
}

/// Row k of a signal (rows, cols), or the vector itself if it is one.
Tensor aux_row(const Tensor &a, int64_t k) {
    return a.ndim() == 1 ? a : a.slice(0, k, k + 1).squeeze(0);
}

/// Raises if the measurements or the input do not fit the system.
void aux_check_inputs(const LinearSysDT &sys, const ObserveProblem &problem) {
    if (!problem.initial_set) {
        CORA_FAIL(Error::wrong_value, std::string("observe needs the initial set X0"));
    }
    if (!problem.measurements) {
        CORA_FAIL(Error::wrong_value,
                  std::string("observe needs the measurements y (K, p), one row per step"));
    }
    const Tensor &y = *problem.measurements;
    const int64_t p = sys.output_dim();
    if (y.ndim() != 2 || y.shape()[1] != p || y.shape()[0] < 1) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the measurements must be (K, " + std::to_string(p) + "), K >= 1");
    }
    if (!problem.input) {
        return;
    }
    const Tensor &u = *problem.input;
    const int64_t m = sys.input_dim(), K = y.shape()[0];
    // a constant input, or one row per step (the last measurement needs none without D)
    const bool rows = u.ndim() == 2 && u.shape()[1] == m &&
                      (u.shape()[0] == K || (u.shape()[0] == K - 1 && !sys.D()));
    if (!((u.ndim() == 1 && u.shape()[0] == m) || rows)) {
        CORA_FAIL(Error::dimension_mismatch, "the input must be (" + std::to_string(m) +
                                                 ") or one row per step (" + std::to_string(K) +
                                                 ", " + std::to_string(m) + ")" +
                                                 (sys.D() ? "" : " or (K-1, m)"));
    }
}


// The parts of the problem ------------------------------------------------------------------------

/// The set of the problem mapped by M (dimension: its columns), or none.
std::optional<sets::Set> aux_optional(const std::optional<sets::Set> &S,
                                      const std::optional<Tensor> &M, int64_t dim,
                                      const std::string &what) {
    if (!S) {
        return std::nullopt;
    }
    return aux_mapped(*S, M, M ? M->shape()[1] : dim, what);
}

/// The input of step k, or none (no input, or none given for the last step).
std::optional<Tensor> aux_input(const LinearSysDT &sys, const ObserveProblem &problem, int64_t k) {
    const bool has_u = problem.input && sys.input_dim() > 0 &&
                       (problem.input->ndim() == 1 || k < problem.input->shape()[0]);
    return has_u ? std::optional<Tensor>(aux_row(*problem.input, k)) : std::nullopt;
}

/// The measurement k without D u(k) + k.
Tensor aux_measurement(const LinearSysDT &sys, const ObserveProblem &problem, int64_t k) {
    const int64_t p = sys.output_dim(), m = sys.input_dim();
    Tensor y = aux_row(*problem.measurements, k);
    const std::optional<Tensor> u = aux_input(sys, problem, k);
    if (u && sys.D()) {
        y = y - sys.D()->matmul(u->reshape(Shape{m, 1})).reshape(Shape{p});
    }
    return sys.k() ? y - *sys.k() : y;
}

/// The known part B u(k) + c of step k.
Tensor aux_drift(const LinearSysDT &sys, const ObserveProblem &problem, int64_t k) {
    const int64_t n = sys.dim(), m = sys.input_dim();
    Tensor drift = sys.A().zeros_like(Shape{n});
    const std::optional<Tensor> u = aux_input(sys, problem, k);
    if (u && sys.B()) {
        drift = drift + sys.B()->matmul(u->reshape(Shape{m, 1})).reshape(Shape{n});
    }
    return sys.c() ? drift + *sys.c() : drift;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ObserveData priv_observe_data(const LinearSysDT &sys, const ObserveProblem &problem) {
    // 1. the measurements and the input fit the system
    aux_check_inputs(sys, problem);
    // 2. the matrices (C the identity without it), and the sets in the state and the output space
    const int64_t n = sys.dim(), K = problem.measurements->shape()[0];
    ObserveData d{sys.A(),
                  sys.C() ? *sys.C() : sys.A().eye_like(n),
                  {},
                  {},
                  aux_mapped(*problem.initial_set, std::nullopt, n, "X0"),
                  aux_optional(problem.disturbance_set, sys.E(), n, "W"),
                  aux_optional(problem.noise_set, sys.F(), sys.output_dim(), "V")};
    // 3. the measurements without D u(k) + k
    for (int64_t k = 0; k < K; ++k) {
        d.y.push_back(aux_measurement(sys, problem, k));
    }
    // 4. the known part B u(k) + c of each step
    for (int64_t k = 0; k + 1 < K; ++k) {
        d.drift.push_back(aux_drift(sys, problem, k));
    }
    // 5. the data
    return d;
}

sets::Zonotope priv_observe_zonotope(const std::optional<sets::Set> &S, const Tensor &like,
                                     int64_t dim, const char *what) {
    // 1. another class is refused
    if (S && !S->is<sets::Zonotope>()) {
        CORA_FAIL(Error::not_supported, std::string("the observer needs a zonotope ") + what +
                                            ", got a " + S->class_name());
    }
    // 2. the zonotope itself; none is the point 0
    return S ? S->as<sets::Zonotope>()
             : sets::Zonotope(like.zeros_like(Shape{dim}), like.zeros_like(Shape{0, dim}));
}

Tensor priv_observe_columns(const std::optional<sets::Set> &S, const Tensor &like, int64_t dim,
                            const char *what) {
    // 1. the generators
    const Tensor G = priv_observe_zonotope(S, like, dim, what).generators();
    // 2. as columns; a point has the generator 0
    return G.shape()[0] > 0 ? G.matrix_transpose() : like.zeros_like(Shape{dim, 1});
}

sets::Ellipsoid priv_observe_ellipsoid(const std::optional<sets::Set> &S, const char *what) {
    // 1. a missing set is refused
    if (!S) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the observer needs the ellipsoid ") + what + " of the problem");
    }
    // 2. another class too
    if (!S->is<sets::Ellipsoid>()) {
        CORA_FAIL(Error::not_supported, std::string("the observer needs an ellipsoid ") + what +
                                            ", got a " + S->class_name());
    }
    // 3. the ellipsoid
    return S->as<sets::Ellipsoid>();
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
