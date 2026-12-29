// conform_white - the "white" algorithm of the conformance check
//
// The generators of the uncertain sets are scaled by factors alpha in [a_min, a_max] and their
// centers moved by at most cp_lim, so that every measured output lies in the reachable output set
// (task "reg") or its class wins (task "class") [1]. Choose it to make a model reachset-conformant
// to measurements; recursive = "alpha" or "unsico" works through batches of test cases [2].
//
// Syntax:
//           sys.conform(trajectories, alg::ConformWhite{.cost = "frob"});
//
// Options:
//           constraints - "gen", "half" (the facets), "auto": half if it can; "gen", "half" or
//             "auto"; default: "auto"
//           cost - "interval" (a linear program) or "frob" (quadratic); "interval" or "frob";
//             default: "interval"
//           task - "reg": y in the set; "class": a point of the set wins y; "reg" or "class";
//             default: "reg"
//           robustness - the margin of every containment; >= 0; default: 1e-9
//           a_min - the least scaling factor; >= 0; default: 0
//           a_max - >= a_min
//           cp_lim - >= 0
//           weights - the weight of each step in the cost (default: ones); each >= 0; default:
//           P - the weight (p, p) of the "frob" cost, row-major; the identity; default:
//           num_rotations - random rotations added to the "interval" cost; >= 0; default: 0
//           seed - the seed of the rotations; default: 0
//           num_outliers - test cases that may lie outside the sets; >= 0; default: 0
//           outlier_method - "rmse", "search", "greedy" or "MILP" (one mixed-integer program,
//             needs constraints "gen" and cost "interval", refused if not solved to optimality);
//             default: "rmse"
//           recursive - "", "alpha" or "unsico": batches of test cases [6]; "", "alpha" or
//             "unsico"; default: ""
//           batch_size - the test cases of a batch; >= 1; default: 50
//           forgetting - the factor of the bounds of the earlier batches; > 0; default: 1
//           forgetting_cost - the factor of the cost of the earlier batches; >= 0; default: 1
//           num_points - "unsico": the optimal points the constraints keep; >= 1; default: 1
//           num_clusters - "unsico": the clusters of the constraints; >= 1; default: 10
//
// See also: linear_sys_dt.h, linear_arx.h
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5), 2026.
//    [2] L. Luetzow, M. Althoff. "Recursive identification of reachset-conformant models using
//        constraint underapproximation", ACC 2025.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow, Matthias Althoff, Stefan Liu
// CORA: contDynamics/@contDynamics/private/priv_conform_white.m
// CORA: contDynamics/@contDynamics/private/priv_conform_whiteCon.m
// CORA: contDynamics/@linearSysDT/confSynth_dyn.m
// CORA: contDynamics/@linearSysDT/private/priv_conform_reachableHalfspaces.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/tensor/tolerance.h"

#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace cora::dynamics::alg {
/// The conformance algorithm "white" [3]: the generators of the uncertain sets are scaled by
/// factors alpha in [a_min, a_max] and their centers moved by at most cp_lim, so that every
/// measured output lies in the reachable output set (task "reg") or its class wins (task "class").
struct ConformWhite {
    std::string constraints = "auto"; ///< "gen", "half" (the facets), "auto": half if it can
    std::string cost = "interval";    ///< "interval" (a linear program) or "frob" (quadratic)
    std::string task = "reg";         ///< "reg": y in the set; "class": a point of the set wins y
    double robustness = numerics::kConformRobustness;        ///< the margin of every containment
    double a_min = 0;                                        ///< the least scaling factor
    double a_max = std::numeric_limits<double>::infinity();  ///< the largest scaling factor
    double cp_lim = std::numeric_limits<double>::infinity(); ///< the largest move of a center
    std::vector<double> weights = {}; ///< the weight of each step in the cost (default: ones)
    std::vector<double> P = {}; ///< the weight (p, p) of the "frob" cost, row-major; the identity
    int num_rotations = 0;      ///< random rotations added to the "interval" cost
    int seed = 0;               ///< the seed of the rotations
    int num_outliers = 0;       ///< test cases that may lie outside the sets
    std::string outlier_method = "rmse"; ///< "rmse", "search", "greedy" or "MILP"
    std::string recursive = "";          ///< "", "alpha" or "unsico": batches of test cases [6]
    int batch_size = 50;                 ///< the test cases of a batch
    double forgetting = 1;               ///< the factor of the bounds of the earlier batches
    double forgetting_cost = 1;          ///< the factor of the cost of the earlier batches
    int num_points = 1;                  ///< "unsico": the optimal points the constraints keep
    int num_clusters = 10;               ///< "unsico": the clusters of the constraints

    /// The name of the algorithm, "white".
    static constexpr const char *name = "white";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "ConformWhite";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::ConformWhite";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("constraints", &ConformWhite::constraints,
                  options::one_of({{"gen", "generators of the disturbance"},
                                   {"half", "halfspaces"},
                                   {"auto", "chosen by the dimension"}})),
            field("cost", &ConformWhite::cost, options::one_of("interval|frob")),
            field("task", &ConformWhite::task, options::one_of("reg|class")),
            field("robustness", &ConformWhite::robustness, options::at_least(0.0)),
            field("a_min", &ConformWhite::a_min, options::at_least(0.0)),
            field("a_max", &ConformWhite::a_max),
            field("cp_lim", &ConformWhite::cp_lim, options::at_least(0.0)),
            // the weights, the recursion and the counts
            field("weights", &ConformWhite::weights, options::at_least(0.0)),
            field("P", &ConformWhite::P),
            field("num_rotations", &ConformWhite::num_rotations, options::at_least(0)),
            field("seed", &ConformWhite::seed),
            field("num_outliers", &ConformWhite::num_outliers, options::at_least(0)),
            field("outlier_method", &ConformWhite::outlier_method,
                  options::one_of("rmse|search|greedy|MILP")),
            field("recursive", &ConformWhite::recursive, options::one_of("|alpha|unsico")),
            field("batch_size", &ConformWhite::batch_size, options::at_least(1)),
            field("forgetting", &ConformWhite::forgetting,
                  options::at_least(0.0).but({.min_open = true})),
            field("forgetting_cost", &ConformWhite::forgetting_cost, options::at_least(0.0)),
            field("num_points", &ConformWhite::num_points, options::at_least(1)),
            field("num_clusters", &ConformWhite::num_clusters, options::at_least(1)));
    }

    /// Refuses the rules across options only; the limits of each option are checked by
    /// validate_options, which calls this: call that, not this, for the full check.
    void validate_across() const {
        if (!(a_max >= a_min)) {
            CORA_FAIL(Error::wrong_value,
                      "a_max of " + std::string(type) + " must be at least a_min, got a_min = " +
                          std::to_string(a_min) + " and a_max = " + std::to_string(a_max));
        }
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
