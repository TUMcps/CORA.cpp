// nested - the "nested" algorithm of the system identification
//
// For every state, each of 36 templates op(g1(a1'v), g2(a2'v)) with v = [x; u; 1], g in {z, 1/z,
// sin z, cos z} and op in {+, *} (and g1(a1'v) alone), fit by Levenberg-Marquardt from a = 1; the
// template of least squared error. Choose it when the form of the dynamics is unknown and not
// sparse in the templates of Sparse.
//
// Syntax:
//           NonlinearSys::identify(trajectories, alg::Nested{});
//
// Options:
//           max_iterations - the most Levenberg-Marquardt steps per template; >= 1; default: 100
//
// See also: nonlinear_sys.h, sparse.h
//
// References: none (CORA cites no paper for the templates)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinearSys/private/priv_identifyNested.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {
/// The identification "nested": for every state, each of 36 templates op(g1(a1'v), g2(a2'v)) with
/// v = [x; u; 1], g in {z, 1/z, sin z, cos z} and op in {+, *} (and g1(a1'v) alone), fit by
/// Levenberg-Marquardt from a = 1; the template of least squared error.
struct Nested {
    int max_iterations = 100; ///< the most Levenberg-Marquardt steps per template

    /// The name of the algorithm, "nested".
    static constexpr const char *name = "nested";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "Nested";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::Nested";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("max_iterations", &Nested::max_iterations, options::max_iterations));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
