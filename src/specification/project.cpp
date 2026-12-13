// project - the specification on some dimensions
//
// The set of the specification is projected onto the dimensions (the project of its class); the
// type, the window and the locations stay. A custom or logic specification has no set to project
// (Error::not_supported), and the dimensions must be in 0..n-1 (Error::wrong_value); an error of a
// list names the specification by its position. A list is projected specification by
// specification.
//
// Syntax:
//           spec2 = spec.project(dims);
//           specs2 = project(specs, dims);
//
// Inputs:
//           spec - a specification with a set
//           specs - a list of specifications with sets
//           dims - the dimensions to keep, 0-based, each in 0..n-1
//
// Outputs:
//           spec2 - the specification with the projected set
//           specs2 - the projected specifications, in order
//
// See also: isequal

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
//                13-December-2026 (checks the dimensions up front, #497)
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/specification.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the specification has no set, or the dimensions are none or outside 0..n-1 of its set;
/// `which` names the entry of a list ("specification 2: "), empty for one specification.
void aux_check_inputs(const Specification &spec, const std::vector<int64_t> &dims,
                      const std::string &which) {
    if (!(spec.type() != SpecType::custom && spec.type() != SpecType::logic)) {
        CORA_FAIL(Error::not_supported, which + "only a set specification can be projected");
    }
    if (!(!dims.empty())) {
        CORA_FAIL(Error::wrong_value, which + "name at least one dimension, e.g. {0, 1}");
    }
    const int64_t n = spec.set()->dim();
    for (const int64_t d : dims) {
        if (!(d >= 0 && d < n)) {
            CORA_FAIL(Error::wrong_value, which + "the dimension " + std::to_string(d) +
                                              " is outside 0.." + std::to_string(n - 1) +
                                              " (dimensions are 0-based)");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Specification Specification::project(const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, dims, "");
    }

    // 1. the class of the set checks what only it knows (a polygon keeps one or two coordinates)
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
    if (checks.on()) {
        for (std::size_t k = 0; k < specs.size(); ++k) {
            aux_check_inputs(specs[k], dims, "specification " + std::to_string(k) + ": ");
        }
    }

    // 1. the class of each set checks what only it knows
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
