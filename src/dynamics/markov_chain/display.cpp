// display - the text of a Markov chain
//
// The number of states and inputs, and the partition.
//
// Syntax:
//           std::cout << chain;
//           std::string s = chain.display();
//
// Inputs:
//           chain - a Markov chain
//
// Outputs:
//           s - the block of the chain as text
//
// See also: Partition::display

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has no display of a markovchain

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/global/settings.h"

#include <string>
#include <vector>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Record MarkovChain::record() const {
    // check inputs
    InputChecks checks;

    // 1. the sizes and the partition as data
    return Record{.type = "MarkovChain",
                  .summary = std::to_string(nr_of_states()) + " states with the outside, " +
                             std::to_string(nr_of_inputs()) + " inputs",
                  .fields = {{"field", std::vector<Record>{field_.record()}}},
                  .printable = false};
}

std::string MarkovChain::display() const {
    // check inputs
    InputChecks checks;

    // 1. the block of the record
    return cora::display(*this);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
