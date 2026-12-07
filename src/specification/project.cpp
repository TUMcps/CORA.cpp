// project - the specification on some dimensions, as CORA's project
//
// Syntax:
//           spec2 = spec.project(dims);
//           specs2 = project(specs, dims);
//
// Inputs:
//           dims - the dimensions to keep, 0-based
//
// Outputs:
//           spec2 - the specification with the projected set; time and locations stay
//
// See also: isequal

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/specification.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Specification::project are wrong.
void aux_check_inputs(SpecType type) {
    if (!(type != SpecType::custom && type != SpecType::logic)) {
        CORA_FAIL(Error::not_supported,
                  std::string("project: only a set specification can be projected"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Specification Specification::project(const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type_);
    }

    // 1. the set checks its dimensions
    checks.hand_over();
    // 2. a copy of the specification
    Specification out = *this;
    // 3. whose set is projected
    out.set_ = set_->get().project(dims);
    // 4. projected specification
    return out;
}

std::vector<Specification> project(const std::vector<Specification> &specs,
                                   const std::vector<int64_t> &dims) {
    // check inputs
    InputChecks checks;

    // 1. each specification checks its dimensions
    checks.hand_over();
    // 2. the projected specifications
    std::vector<Specification> out;
    // 3. room for one per specification
    out.reserve(specs.size());
    // 4. project each specification
    for (const Specification &spec : specs) {
        out.push_back(spec.project(dims));
    }
    // 5. projected specifications
    return out;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
