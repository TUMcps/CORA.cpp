// decomposition - the "decomposition" algorithm of LinearSys::reach, block by block
//
// As FromStart, but the state is split into the blocks of partition (0-based [first, last] pairs
// that cover 0..n-1 in order), and each block is propagated on its own with low-dimensional sets
// and a high-dimensional matrix [1]. Choose it for systems of high dimension, where the sets of the
// whole state are too costly; the output sets are those of the blocks.
//
// Syntax:
//           sys.reach(problem, alg::Decomposition{.time_step = 0.01, .partition = {{0, 2}}});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the Taylor series of the curvature enlargement; >= 1;
//             default: 10
//           zonotope_order - with an input set, the order the input solution is reduced to; >= 1;
//             default: 50
//           partition - the blocks of the state, required; blocks from 0 without a gap; required
//
// See also: linear_sys.h, from_start.h
//
// References:
//    [1] S. Bogomolov, M. Forets, G. Frehse, A. Podelski, C. Schilling. "Decomposing reach set
//        computations with low-dimensional sets and high-dimensional matrices", Information and
//        Computation 289, 2022.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_reach_decomp.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/checks.h"
#include "cora/global/options.h"

#include <array>
#include <cstdint>
#include <tuple>
#include <vector>

namespace cora::dynamics::alg {
/// The linear algorithm "decomp": as fromStart, but the state is split into the blocks of
/// `partition` (0-based [first, last] pairs that cover 0..n-1 in order), and each block is
/// propagated on its own.
struct Decomposition {
    double time_step = 0;    ///< the step size, required
    int taylor_terms = 10;   ///< the order of the Taylor series of the curvature enlargement
    int zonotope_order = 50; ///< with an input set, the order the input solution is reduced to
    std::vector<std::array<int64_t, 2>> partition; ///< the blocks of the state, required

    /// The name of the algorithm, "decomposition".
    static constexpr const char *name = "decomposition";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &Decomposition::time_step),
                               field("taylor_terms", &Decomposition::taylor_terms),
                               field("zonotope_order", &Decomposition::zonotope_order),
                               field("partition", &Decomposition::partition));
    }

    /// Refuses invalid values of the options.
    void validate() const {
        validate_time_step(time_step, "Decomposition");
        validate_order(taylor_terms, 1, "taylor_terms", "Decomposition");
        validate_order(zonotope_order, 1, "zonotope_order", "Decomposition");
        validate_partition(partition, "Decomposition");
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
