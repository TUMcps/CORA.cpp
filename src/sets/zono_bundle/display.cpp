// display - the fields of a zonotope bundle: its zonotopes
//
// The zonotopes whose intersection is the set, as ZonoBundle(zonotopes) and MATLAB's
// zonoBundle({Z1, Z2}) take them.
//
// Syntax:
//           std::string text = zB.display();
//           std::cout << zB;
//           Record r = zB.record();
//
// Inputs:
//           zB - a zonotope bundle
//
// Outputs:
//           text - the block "ZonoBundle (dimension 2, 2 zonotopes):" and one line per zonotope
//           r - the class, the summary and the field zonotopes
//
// See also: ContSet::display, cora/global/display.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: contSet/@zonoBundle/display.m
// CORA: contSet/@zonoBundle/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

#include <string>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Record ZonoBundle::record_impl() const {
    // 1. the records, none yet
    std::vector<Record> zonotopes;
    zonotopes.reserve(Z_.size());
    // 2. the record of each zonotope
    for (const Zonotope &Z : Z_) {
        zonotopes.push_back(Z.record());
    }
    // 3. result: the zonotopes
    return Record{.type = "ZonoBundle",
                  .summary = "dimension " + std::to_string(dim()) + ", " +
                             counted(parallel_sets(), "zonotope"),
                  .fields = {{"zonotopes", zonotopes}},
                  .matlab = "zonoBundle",
                  .variable = "zb"};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
