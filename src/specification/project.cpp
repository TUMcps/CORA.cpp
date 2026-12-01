// project - the specification on some dimensions, as CORA's project
//
// Syntax:
//           spec2 = spec.project(dims);   specs2 = project(specs, dims);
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


// ===========================================  MAIN  =========================================== //

Specification Specification::project(const std::vector<int64_t> &dims) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(type_ != SpecType::custom && type_ != SpecType::logic, Error::not_supported,
               [] { return std::string("project: only a set specification can be projected"); });
    checks.hand_over(); // the set checks its dimensions
    // end of input checks ---

    Specification out = *this;
    out.set_ = set_->get().project(dims);
    return out;
}

std::vector<Specification> project(const std::vector<Specification> &specs,
                                   const std::vector<int64_t> &dims) {
    detail::InputChecks checks; // ---
    checks.hand_over();
    // end of input checks ---

    std::vector<Specification> out;
    out.reserve(specs.size());
    for (const Specification &spec : specs) out.push_back(spec.project(dims));
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
