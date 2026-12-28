// test_markov_chain_display - the text of a Markov chain
//
//   HAND       the sizes are in the text, also through operator<<

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has no display of a markovchain

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <sstream>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    const MarkovChain chain(Partition(Tensor({{0.0, 2.0}}), {2}));
    std::ostringstream out;
    out << chain;
    check(out.str() == chain.display() && out.str().find("3 states") != std::string::npos,
          "the states and the outside");
    check(test::raises([&] { chain.T(0); }, Error::out_of_domain), "no transitions to show");
    ChecksScope off(false);
    check(!chain.display().empty(), "valid with checks off");
    return test::finish("markov_chain display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
