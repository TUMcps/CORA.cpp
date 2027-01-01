// priv_vectors - the sets of a linear system as sets of vectors
//
// A linear system maps the whole state by its matrices; a set of tensors enters it as the set of
// its vectors (ContSet::tensor_shape), so its results are sets of vectors, too.
//
// Syntax:
//           flat = priv_vectors(problem);
//           x = priv_vector(X);
//
// Inputs:
//           problem - a reach problem
//           X - a set
//
// Outputs:
//           flat - the problem with every set as one of vectors; none if every one is one already
//           x - X, or none, without the shape of its elements
//
// See also: LinearSys::reach, LinearSysDT::reach

// Authors:       Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's sets hold column vectors.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/sets/cont_set/cont_set.h"

#include <optional>

namespace cora::dynamics {

/// Whether X holds tensors or matrices.
template <class S>
bool priv_has_shape(const S &X) {
    if constexpr (requires { X.elem_rank(); }) {
        if (X.elem_rank() == 2) {
            return true;
        }
    }
    return X.tensor_elements();
}

/// X as a set of vectors.
template <class S>
S priv_vector(const S &X) {
    return priv_has_shape(X) ? sets::with_tensor_shape(X, Shape{X.dim()}) : X;
}

/// X as a set of vectors, if there is one.
template <class S>
std::optional<S> priv_vector(const std::optional<S> &X) {
    return X ? std::optional<S>(priv_vector(*X)) : std::nullopt;
}

/// The problem with its sets as sets of vectors; none if they are already.
template <class S>
std::optional<ReachProblem<S>> priv_vectors(const ReachProblem<S> &problem) {
    const auto shaped = [](const auto &set) { return set && priv_has_shape(*set); };
    if (!(shaped(problem.initial_set) || shaped(problem.input_set) ||
          shaped(problem.disturbance_set) || shaped(problem.noise_set))) {
        return std::nullopt;
    }
    ReachProblem<S> flat = problem;
    const auto drop = [&shaped](auto &set) {
        if (shaped(set)) {
            set = priv_vector(*set);
        }
    };
    drop(flat.initial_set);
    drop(flat.input_set);
    drop(flat.disturbance_set);
    drop(flat.noise_set);
    return flat;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
