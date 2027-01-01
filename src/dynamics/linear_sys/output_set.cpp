// output_set - the output sets y = C x + D u + k + F v of reachable sets of the states
//
// Every time-interval and time-point set X becomes C X + D U + k + F V; the step size is kept. The
// input and the noise at a time are free of the state then, so the set of a time point is the set
// of its outputs, no larger. Without output terms the outputs are the states and the sets are
// returned as they are. Without a set U or V the input or the noise is zero. Raises
// Error::dimension_mismatch if a set of R is not of dimension n, or U or V does not fit;
// Error::not_supported without a problem, if the outputs depend on the input or on a noise.
//
// Syntax:
//           ReachSet<> Y = sys.output_set(R);
//           ReachSet<> Y = sys.output_set(R, problem);
//
// Inputs:
//           sys - a linear system
//           R - the reachable sets of the states, zonotopes of dimension n
//           problem - the problem of reach: its input_set U and noise_set V; the call without it
//             takes a system without D and F
//
// Outputs:
//           Y - the output set of every set of R, zonotopes of dimension p
//
// See also: reach

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/outputSet.m
// CORA: contDynamics/@linearSys/private/priv_outputSet_canonicalForm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/dynamics/private/priv_linear_terms.h"
#include "dynamics/linear_sys/private/priv_canonical_problem.h"

#include <optional>
#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::output_set are wrong.
void aux_check_inputs(const LinearSys &self, const ReachSet<> &R) {
    for (const auto *sets : {&R.time_interval, &R.time_point}) {
        for (const Zonotope &Z : *sets) {
            if (!(Z.dim() == self.dim())) {
                CORA_FAIL(Error::dimension_mismatch,
                          "the reachable sets need the dimension " + std::to_string(self.dim()) +
                              " of the states, got " + std::to_string(Z.dim()));
            }
        }
    }
}

/// Raises if the outputs depend on more than the states.
void aux_check_terms(const LinearSys &self) {
    if (!priv_zero_term(self.D()) || !priv_zero_term(self.F())) {
        CORA_FAIL(Error::not_supported,
                  "the outputs of a system with D or F depend on the input and "
                  "the noise; use output_set(R, problem)");
    }
}

/// Raises if the sets U and V of the problem do not fit D and F.
void aux_check_problem(const LinearSys &self, const ReachProblem<> &problem) {
    if (problem.input_set && problem.input_set->dim() != self.input_dim()) {
        CORA_FAIL(Error::dimension_mismatch, "the input set needs the dimension " +
                                                 std::to_string(self.input_dim()) + ", got " +
                                                 std::to_string(problem.input_set->dim()));
    }
    priv_check_uncertain_sets(self, std::nullopt, problem.noise_set);
}

/// The terms of the output beside C x: D U, k and F V, those that are zero left out.
struct OutputTerms {
    std::optional<Zonotope> input;
    std::optional<Tensor> offset;
    std::optional<Zonotope> noise;
};

OutputTerms aux_terms(const LinearSys &sys, const std::optional<Zonotope> &U,
                      const std::optional<Zonotope> &V) {
    OutputTerms out;
    if (U && !priv_zero_term(sys.D())) {
        out.input = U->linear_map(*sys.D());
    }
    if (!priv_zero_term(sys.k())) {
        out.offset = sys.k();
    }
    if (V && !priv_zero_term(sys.F())) {
        out.noise = V->linear_map(*sys.F());
    }
    return out;
}

/// The outputs of a set of the states, C Z + D U + k + F V, summed in this order.
Zonotope aux_output(const LinearSys &sys, const Zonotope &Z, const OutputTerms &terms) {
    Zonotope Y = sys.C() ? Z.linear_map(*sys.C()) : Z;
    if (terms.input) {
        Y = Y + *terms.input;
    }
    if (terms.offset) {
        Y = Y + *terms.offset;
    }
    return terms.noise ? Y + *terms.noise : Y;
}

/// The outputs of every set of R.
ReachSet<> aux_outputs(const LinearSys &sys, const ReachSet<> &R, const OutputTerms &terms) {
    // the states are the outputs
    if (!sys.C() && !terms.input && !terms.offset && !terms.noise) {
        return R;
    }
    ReachSet<> Y;
    Y.time_step = R.time_step;
    Y.time = R.time;
    Y.trusted = R.trusted;
    for (const Zonotope &Z : R.time_interval) {
        Y.time_interval.push_back(aux_output(sys, Z, terms));
    }
    for (const Zonotope &Z : R.time_point) {
        Y.time_point.push_back(aux_output(sys, Z, terms));
    }
    return Y;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> LinearSys::output_set(const ReachSet<> &R) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, R);
        aux_check_terms(*this);
    }

    // 1. the outputs C x + k
    return aux_outputs(*this, R, aux_terms(*this, std::nullopt, std::nullopt));
}

ReachSet<> LinearSys::output_set(const ReachSet<> &R, const ReachProblem<> &problem) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, R);
        aux_check_problem(*this, problem);
    }

    // 1. the outputs C x + v with v in D U + k + F V
    return aux_outputs(*this, R, aux_terms(*this, problem.input_set, problem.noise_set));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
