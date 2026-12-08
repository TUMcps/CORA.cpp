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
//           outlier_method - "rmse", "search" or "greedy"; "rmse", "search" or "greedy"; default:
//             "rmse"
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
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow, Matthias Althoff
// CORA: contDynamics/@contDynamics/private/priv_conform_white.m
// CORA: contDynamics/@contDynamics/private/priv_conform_whiteCon.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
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
    std::string outlier_method = "rmse"; ///< "rmse", "search" or "greedy"
    std::string recursive = "";          ///< "", "alpha" or "unsico": batches of test cases [6]
    int batch_size = 50;                 ///< the test cases of a batch
    double forgetting = 1;               ///< the factor of the bounds of the earlier batches
    double forgetting_cost = 1;          ///< the factor of the cost of the earlier batches
    int num_points = 1;                  ///< "unsico": the optimal points the constraints keep
    int num_clusters = 10;               ///< "unsico": the clusters of the constraints

    /// The name of the algorithm, "white".
    static constexpr const char *name = "white";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("constraints", &ConformWhite::constraints), field("cost", &ConformWhite::cost),
            field("task", &ConformWhite::task), field("robustness", &ConformWhite::robustness),
            field("a_min", &ConformWhite::a_min), field("a_max", &ConformWhite::a_max),
            field("cp_lim", &ConformWhite::cp_lim), field("weights", &ConformWhite::weights),
            field("P", &ConformWhite::P), field("num_rotations", &ConformWhite::num_rotations),
            field("seed", &ConformWhite::seed), field("num_outliers", &ConformWhite::num_outliers),
            field("outlier_method", &ConformWhite::outlier_method),
            field("recursive", &ConformWhite::recursive),
            field("batch_size", &ConformWhite::batch_size),
            field("forgetting", &ConformWhite::forgetting),
            field("forgetting_cost", &ConformWhite::forgetting_cost),
            field("num_points", &ConformWhite::num_points),
            field("num_clusters", &ConformWhite::num_clusters));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a value is none of the names (`what` names the option).
inline void check_one_of(const std::string &value, const std::vector<std::string> &names,
                         const char *what) {
    if (!(std::find(names.begin(), names.end(), value) != names.end())) {
        std::string list;
        for (const std::string &n : names) {
            list += " '" + n + "'";
        }
        CORA_FAIL(Error::wrong_value, std::string("ConformWhite: ") + what + " must be one of" +
                                          list + ", got '" + value + "'");
    }
}

/// Raises if a name, a bound, a weight, a count or a factor of ConformWhite is out of its range.
inline void check_conform_white(const ConformWhite &o) {
    // the names: the constraints, the cost, the task, the outliers and the recursion
    check_one_of(o.constraints, {"gen", "half", "auto"}, "constraints");
    check_one_of(o.cost, {"interval", "frob"}, "cost");
    check_one_of(o.task, {"reg", "class"}, "task");
    check_one_of(o.outlier_method, {"rmse", "search", "greedy"}, "outlier_method");
    check_one_of(o.recursive, {"", "alpha", "unsico"}, "recursive");

    // the bounds of the factors and the centers, the weights
    if (!(o.a_min >= 0 && o.a_max >= o.a_min && o.cp_lim >= 0 && o.robustness >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("ConformWhite: need 0 <= a_min <= a_max, cp_lim >= 0 "
                              "and robustness >= 0"));
    }
    for (const double w : o.weights) {
        if (!(w >= 0)) {
            CORA_FAIL(Error::wrong_value, std::string("ConformWhite: the weights must be >= 0"));
        }
    }

    // the counts and the factors of the recursion
    if (!(o.num_rotations >= 0 && o.num_outliers >= 0 && o.batch_size >= 1 && o.num_points >= 1 &&
          o.num_clusters >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("ConformWhite: num_rotations and num_outliers must be "
                              ">= 0, batch_size, num_points and num_clusters >= 1"));
    }
    if (!(o.forgetting > 0 && o.forgetting_cost >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("ConformWhite: need forgetting > 0 and forgetting_cost >= 0"));
    }
}

/// Refuses invalid values of the options.
inline void ConformWhite::validate() const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_conform_white(*this);
    }
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
