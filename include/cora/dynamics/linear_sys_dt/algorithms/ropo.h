// ropo - the observer "ropo" of LinearSysDT::observe, on parallelotopes
//
// Each step maps the parallelotope, adds the drift and W, reduces it to n generators and cuts it
// by the strip of each output, whose half width is the radius of the box of V [1]. Every state
// that fits the measurements stays inside. Choose it for cheap sets of n generators.
//
// Syntax:
//           ReachSet<Set> R = sys.observe(problem, alg::Ropo{});
//
// Options:
//           reduction_technique - a method of Zonotope::reduce; default: "girard"
//
// See also: linear_observe.h, linear_sys_dt.h

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_ROPO.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/options.h"

#include <string>
#include <tuple>

namespace cora::dynamics::alg {
/// The observer "ropo": parallelotopes cut by the measurement strips, one after the other.
struct Ropo {
    /// The reduction of the prediction to a parallelotope (a method of Zonotope::reduce).
    std::string reduction_technique = "girard";

    /// The name of the algorithm, "ropo".
    static constexpr const char *name = "ropo";
    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "Ropo";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::Ropo";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("reduction_technique", &Ropo::reduction_technique));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
