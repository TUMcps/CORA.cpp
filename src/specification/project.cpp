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
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/specification.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Specification::project are wrong.
void aux_check_inputs(SpecType type) {
    if (!(type != SpecType::custom && type != SpecType::logic))
        CORA_FAIL(Error::not_supported,
                  std::string("project: only a set specification can be projected"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Specification Specification::project(const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(type_);

    checks.hand_over(); // the set checks its dimensions

    Specification out = *this;
    out.set_ = set_->get().project(dims);
    return out;
}

std::vector<Specification> project(const std::vector<Specification> &specs,
                                   const std::vector<int64_t> &dims) {
    // check inputs
    InputChecks checks;

    checks.hand_over();

    std::vector<Specification> out;
    out.reserve(specs.size());
    for (const Specification &spec : specs) out.push_back(spec.project(dims));
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
