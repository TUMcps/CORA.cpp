// priv_canonical_problem - a problem of a linear system with all terms as one of x' = A x + B u
//
//           x' = A x + B' u',   y = C x + v'
//           B' = [B E c],   u' in U x W x {1},   v' in D U + k + F V
//
// The one place where the terms c, D, k, E and F enter: every algorithm runs on the canonical
// system. The input u' only collects the inputs, the disturbance and the offset, without a rounded
// operation, so a trajectory of the one system is a trajectory of the other and a theorem on A, B'
// and U' covers the run. The offset is the center of an input, which costs no tightness, and a
// sparse A stays sparse (canonical_form, the form with B = I, has n columns instead).
//
// Syntax:
//           priv_check_uncertain_sets(sys, W, V);
//           canonical = priv_canonical_problem(sys, problem);
//           canonical = priv_canonical_problem(sys, backward_problem);
//           canonical = priv_canonical_problem(sys, simulation_problem);
//           in = priv_collect_inputs(sys, U, W);
//           priv_require_no_disturbance(sys);
//           priv_require_canonical(sys);
//
// Inputs:
//           sys - a linear system
//           problem - a problem of reach, verify or simulate_random
//           backward_problem - a problem of reach_backward
//           simulation_problem - a problem of simulate
//           U - the input set; none: no input
//           W - the disturbance set; none: no disturbance
//           V - the noise set; none: no noise
//
// Outputs:
//           canonical - the canonical system and problem; none if the system has no other term than
//             B and C, or none that the problem reads
//           in - B' and U'; none if neither c nor E enters
//
// See also: LinearSys::reach, LinearSys::verify, LinearSys::canonical_form

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner, Niklas Kochdumper
// CORA: contDynamics/@linearSys/reach.m
// CORA: contDynamics/@linearSys/verify.m
// CORA: contDynamics/@linearSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_canonical_problem.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/backward_problem.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/dynamics/private/priv_linear_terms.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises unless the set `name` fits the `columns` of its matrix, as one set.
void aux_check_set(const std::optional<Zonotope> &S, int64_t columns, const std::string &name,
                   const std::string &matrix) {
    if (!S) {
        return;
    }
    if (columns == 0) {
        CORA_FAIL(Error::wrong_value,
                  "a " + name + " needs the matrix " + matrix + " of the system");
    }
    if (S->dim() != columns) {
        CORA_FAIL(Error::dimension_mismatch, "the " + name + " needs the dimension " +
                                                 std::to_string(columns) + " of the columns of " +
                                                 matrix + ", got " + std::to_string(S->dim()));
    }
    if (S->center().ndim() != 1) {
        CORA_FAIL(Error::not_supported, "the " + name + " must be one set, not a batch");
    }
}


// The parts of the canonical form -----------------------------------------------------------------

/// The offset as a column (n, 1); none if it is zero.
std::optional<Tensor> aux_column(const std::optional<Tensor> &c) {
    return priv_zero_term(c) ? std::nullopt : std::optional(c->expand_dims(-1));
}

/// The input of the offset: the point 1; none if it is zero.
std::optional<Zonotope> aux_one(const std::optional<Tensor> &c) {
    if (priv_zero_term(c)) {
        return std::nullopt;
    }
    const Tensor one = c->ones_like(Shape{1});
    return Zonotope(one, one.zeros_like(Shape{0, 1}));
}

/// The matrices of the inputs side by side, and the product of their sets.
struct Inputs {
    std::vector<Tensor> columns;
    std::optional<Zonotope> product;

    /// Adds the input M S, if there is one.
    void add(const std::optional<Tensor> &M, const std::optional<Zonotope> &S) {
        if (S && !priv_zero_term(M)) {
            columns.push_back(*M);
            product = product ? product->cart_prod(*S) : *S;
        }
    }
};

/// The sum of the sets that are there.
std::optional<Zonotope> aux_sum(const std::optional<Zonotope> &X,
                                const std::optional<Zonotope> &Y) {
    return X && Y ? *X + *Y : (X ? X : Y);
}

/// M S; none without the matrix (or with a zero one) or the set.
std::optional<Zonotope> aux_image(const std::optional<Tensor> &M,
                                  const std::optional<Zonotope> &S) {
    return S && !priv_zero_term(M) ? std::optional(S->linear_map(*M)) : std::nullopt;
}

/// The point k; none if it is zero.
std::optional<Zonotope> aux_point(const std::optional<Tensor> &k) {
    return priv_zero_term(k) ? std::nullopt
                             : std::optional(Zonotope(*k, k->zeros_like(Shape{0, k->shape()[0]})));
}

/// The system with the inputs B and the outputs C x, plus v if `noise`.
LinearSys aux_system(const LinearSys &sys, const std::optional<Tensor> &B, bool noise) {
    const std::optional<Tensor> F =
        noise ? std::optional(sys.k()   ? sys.k()->eye_like(sys.output_dim())
                              : sys.D() ? sys.D()->eye_like(sys.output_dim())
                                        : sys.F()->eye_like(sys.output_dim()))
              : std::nullopt;
    if (sys.A_sparse()) {
        return LinearSys(*sys.A_sparse(), *B, std::nullopt, sys.C(), std::nullopt, std::nullopt,
                         std::nullopt, F);
    }
    return LinearSys(sys.A(), B, std::nullopt, sys.C(), std::nullopt, std::nullopt, std::nullopt,
                     F);
}


// The problems ------------------------------------------------------------------------------------

/// The rows (N, .) of a constant signal: one vector (.) for every run, or a row per run.
Tensor aux_rows(const Tensor &a, int64_t N) {
    const Tensor rows = a.ndim() == 1 ? a.expand_dims(0) : a;
    return rows.broadcast_to(Shape{N, rows.shape()[1]});
}

/// The canonical system and problem of reach, whatever the class of the initial set.
template <class S>
std::optional<CanonicalProblem<ReachProblem<S>>> aux_canonical(const LinearSys &sys,
                                                               const ReachProblem<S> &problem) {
    // the inputs of the state and of the output
    std::optional<CollectedInputs> in =
        priv_collect_inputs(sys, problem.input_set, problem.disturbance_set);
    std::optional<Zonotope> v = priv_output_inputs(sys, problem.input_set, problem.noise_set);
    if (!in && !v && !problem.disturbance_set && !problem.noise_set &&
        !(problem.input_set && !sys.B() && sys.D())) {
        return std::nullopt;
    }
    // the same problem on them; an input that only D reads is one of the output
    ReachProblem<S> out = problem;
    if (in) {
        out.input_set = std::move(in->U);
    } else if (!sys.B()) {
        out.input_set = std::nullopt;
    }
    out.disturbance_set = std::nullopt;
    out.noise_set = v;
    return CanonicalProblem<ReachProblem<S>>{
        aux_system(sys, in ? std::optional(std::move(in->B)) : sys.B(), v.has_value()),
        std::move(out)};
}

/// The disturbance set of reach_backward in the state space; none stays none.
std::optional<Zonotope> aux_state_disturbance(const LinearSys &sys,
                                              const std::optional<Zonotope> &W) {
    return W && sys.E() ? std::optional(W->linear_map(*sys.E())) : W;
}

/// The canonical system and problem of simulate: every constant signal a column of the input.
CanonicalProblem<SimulationProblem> aux_simulation(const LinearSys &sys,
                                                   const SimulationProblem &problem) {
    const Tensor &x0 = problem.initial_state;
    const int64_t N = x0.shape()[x0.ndim() - 2];
    std::vector<Tensor> columns, rows;
    const auto add = [&](const std::optional<Tensor> &M, const std::optional<Tensor> &signal) {
        if (M && signal) {
            columns.push_back(*M);
            rows.push_back(aux_rows(*signal, N));
        }
    };
    // the input, the disturbance, and the offset as an input that is always 1
    add(sys.B(), problem.input);
    add(sys.E(), problem.disturbance);
    add(aux_column(sys.c()), x0.ones_like(Shape{1}));
    // the problem of the states
    SimulationProblem out = problem;
    out.input = Tensor::concat(rows, 1);
    out.disturbance = out.noise = std::nullopt;
    out.with_output = false;
    return {aux_system(sys, Tensor::concat(columns, 1), false), std::move(out)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_check_uncertain_sets(const LinearSys &sys, const std::optional<Zonotope> &W,
                               const std::optional<Zonotope> &V) {
    // 1. the disturbance enters by E
    aux_check_set(W, sys.disturbance_dim(), "disturbance_set", "E");
    // 2. the noise enters by F
    aux_check_set(V, sys.noise_dim(), "noise_set", "F");
}

std::optional<CollectedInputs> priv_collect_inputs(const LinearSys &sys,
                                                   const std::optional<Zonotope> &U,
                                                   const std::optional<Zonotope> &W) {
    // 1. nothing beside B u: the system stays
    if (priv_zero_term(sys.c()) && (!W || priv_zero_term(sys.E()))) {
        return std::nullopt;
    }
    // 2. the input and the disturbance
    Inputs in;
    in.add(sys.B(), U);
    in.add(sys.E(), W);
    // 3. the offset, an input that is always 1
    in.add(aux_column(sys.c()), aux_one(sys.c()));
    // 4. the matrix and the set
    return CollectedInputs{Tensor::concat(in.columns, 1), std::move(*in.product)};
}

std::optional<Zonotope> priv_output_inputs(const LinearSys &sys, const std::optional<Zonotope> &U,
                                           const std::optional<Zonotope> &V) {
    // 1. the input through D and the offset k, a point without the others
    const std::optional<Zonotope> v = aux_sum(aux_image(sys.D(), U), aux_point(sys.k()));
    // 2. the noise through F
    return aux_sum(v, aux_image(sys.F(), V));
}

template <>
std::optional<CanonicalProblem<ReachProblem<Zonotope>>>
priv_canonical_problem(const LinearSys &sys, const ReachProblem<Zonotope> &problem) {
    // 1. the form does not read the initial set
    return aux_canonical(sys, problem);
}

template <>
std::optional<CanonicalProblem<ReachProblem<PolyZonotope>>>
priv_canonical_problem(const LinearSys &sys, const ReachProblem<PolyZonotope> &problem) {
    // 1. the form does not read the initial set
    return aux_canonical(sys, problem);
}

template <>
std::optional<CanonicalProblem<ReachProblem<Set>>>
priv_canonical_problem(const LinearSys &sys, const ReachProblem<Set> &problem) {
    // 1. the form does not read the initial set
    return aux_canonical(sys, problem);
}

std::optional<CanonicalProblem<BackwardProblem>>
priv_canonical_problem(const LinearSys &sys, const BackwardProblem &problem) {
    // 1. the disturbance is an adversary of the input: only the offset joins the input
    std::optional<CollectedInputs> in = priv_collect_inputs(sys, problem.input_set, std::nullopt);
    // 2. nothing to bring into the form: the system stays
    if (!in && !(problem.disturbance_set && sys.E())) {
        return std::nullopt;
    }
    // 3. the same target and horizon
    BackwardProblem out = problem;
    // 4. the disturbance in the state space, the input with the offset
    out.disturbance_set = aux_state_disturbance(sys, problem.disturbance_set);
    out.input_set = in ? std::optional(std::move(in->U)) : problem.input_set;
    // 5. its matrix
    const std::optional<Tensor> B = in ? std::optional(std::move(in->B)) : sys.B();
    // 6. the canonical system with this problem
    return CanonicalProblem<BackwardProblem>{aux_system(sys, B, false), std::move(out)};
}

std::optional<CanonicalProblem<SimulationProblem>>
priv_canonical_problem(const LinearSys &sys, const SimulationProblem &problem) {
    // 1. nothing beside B u: the system stays
    if (priv_zero_term(sys.c()) && !problem.disturbance) {
        return std::nullopt;
    }
    // 2. the problem of the states, every signal an input
    return aux_simulation(sys, problem);
}

void priv_require_no_disturbance(const LinearSys &sys) {
    // 1. a disturbance would be ignored
    if (!priv_zero_term(sys.E())) {
        CORA_FAIL(Error::not_supported,
                  "a single step takes no disturbance set; call canonical_form(U, u_vec, W), whose "
                  "system and input set hold E w");
    }
}

void priv_require_canonical(const LinearSys &sys) {
    // 1. the operations of LinearSys hand their algorithms the canonical system
    if (!priv_zero_term(sys.c()) || !priv_zero_term(sys.E())) {
        CORA_FAIL(Error::not_supported,
                  "an algorithm that is started by itself takes x' = A x + B u; call the operation "
                  "of the system (sys.reach), which brings the offset c and E w into this form");
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
