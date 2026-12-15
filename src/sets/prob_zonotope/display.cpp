// display - a probabilistic zonotope as its block and its JSON object
//
// The header gives the dimension and the number of generators of the means; the fields are the
// zonotope of the means Z, the covariance Sigma and gamma, as from_covariance takes them, so that
// print builds the object again. MATLAB's constructor takes probabilistic generators, which the
// object does not keep: there is no MATLAB form.
//
// Syntax:
//           std::string text = P.display();
//           std::cout << P;
//           Record r = P.record();
//
// Inputs:
//           P - a probabilistic zonotope
//
// Outputs:
//           text - the block "ProbZonotope (dimension 2, 3 generators):" and the fields
//           r - the class, the summary and the fields Z, Sigma and gamma
//
// See also: cora/global/display.h, from_covariance

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/settings.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"

#include <memory>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Record ProbZonotope::record() const {
    // check inputs
    InputChecks checks;

    // 1. the sizes: the dimension and the generators of the means
    const std::string summary =
        "dimension " + std::to_string(dim()) + ", " + counted(Z_.nr_generators(), "generator");
    // 2. result: the means, the covariance and gamma, as from_covariance takes them
    return Record{.type = "ProbZonotope",
                  .summary = summary,
                  .fields = {{"Z", std::make_shared<const Record>(Z_.record())},
                             {"Sigma", Sigma_},
                             {"gamma", gamma_}},
                  .factory = "from_covariance",
                  .variable = "P"};
}

std::string ProbZonotope::display() const {
    // check inputs
    InputChecks checks;

    // 1. result: the block, or the JSON object
    return cora::display(*this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
