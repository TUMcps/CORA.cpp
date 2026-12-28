// specifications - the unsafe sets of a case of a VNN-LIB property
//
// Syntax:
//           std::vector<specification::Specification> S = P.specifications();
//           std::vector<specification::Specification> S = P.specifications(k);
//
// Inputs:
//           P - a property
//           k - the number of a case; optional, default: 0
//
// Outputs:
//           S - one unsafe set per polytope of the case
//
// See also: cora/nn/vnnlib/vnnlib.h
//
// References: none (the VNN-LIB standard, www.vnnlib.org)

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: converter/neuralnetwork2cora/vnnlib2cora.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/nn/vnnlib/vnnlib.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/specification.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises unless the property has a case k.
void aux_check_inputs(int64_t k, std::size_t cases) {
    if (!(k >= 0 && std::size_t(k) < cases)) {
        CORA_FAIL(Error::out_of_domain, "there are " + std::to_string(cases) + " cases");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<specification::Specification> VnnLibProperty::specifications(int64_t k) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(k, cases.size());
    }

    // 1. the list of the sets
    std::vector<specification::Specification> out;
    // 2. one unsafe set per polytope
    for (const VnnLibPolytope &P : cases[std::size_t(k)].polytopes) {
        out.push_back(specification::Specification::unsafe_set(sets::Polytope(P.A, P.b)));
    }
    // 3. result
    return out;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
