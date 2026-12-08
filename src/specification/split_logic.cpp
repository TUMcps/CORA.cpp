// split_logic - the specifications of a list apart into those of sets and those of logic
//
// Syntax:
//           auto [non_logic, logic] = split_logic(specs);
//
// Inputs:
//           specs - a list of specifications
//
// Outputs:
//           non_logic - the specifications that are no temporal logic, in order
//           logic - the temporal logic specifications, in order
//
// See also: add, Specification::logic

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@specification/splitLogic.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/specification.h"

#include <utility>
#include <vector>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

std::pair<std::vector<Specification>, std::vector<Specification>>
split_logic(const std::vector<Specification> &specs) {
    // check inputs
    InputChecks checks;

    // 1. the two lists
    std::vector<Specification> non_logic, logic;
    // 2. each specification goes to the list of its kind
    for (const Specification &spec : specs) {
        (spec.type() == SpecType::logic ? logic : non_logic).push_back(spec);
    }
    // 3. both lists
    return {non_logic, logic};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
