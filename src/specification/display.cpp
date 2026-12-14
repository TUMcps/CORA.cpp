// display - a specification as its block, its JSON object and its code
//
// The header names the kind ("safe set", "unsafe set", "invariant", "custom", "logic"); the fields
// are the set (as its own block), the formula of a logic specification, the time window and the
// locations in which it is active. Code builds an untimed safe set, unsafe set or invariant:
// Specification::safe_set(S); MATLAB's specification(S, 'safeSet') is not printed.
//
// Syntax:
//           std::string text = spec.display();
//           std::cout << spec;
//           Record r = spec.record();
//
// Inputs:
//           spec - a specification
//
// Outputs:
//           text - the block "Specification (safe set):" and the fields
//           r - the class, the kind and the fields S, formula, time and locations
//
// See also: cora/global/display.h, Specification

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: specification/@specification/printSpec.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/specification.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Record Specification::record() const {
    // check inputs
    InputChecks checks;

    // 1. the kind, as the factory that builds it
    static const std::array<const char *, 5> factories = {"safe_set", "unsafe_set", "invariant",
                                                          "custom", "logic"};
    const std::string factory = factories.at(static_cast<std::size_t>(type_));
    // 2. the kind in words
    std::string kind = factory;
    std::replace(kind.begin(), kind.end(), '_', ' ');

    // 3. the set, the formula, the window and the locations (each only if there is one)
    std::vector<double> locations(locations_.begin(), locations_.end());
    const std::vector<RecordField> fields = {
        {"S", set_ ? RecordValue(std::make_shared<const Record>((*set_)->record())) : RecordValue(),
         RecordField::positional},
        {"formula", formula_ ? RecordValue(formula_->to_string()) : RecordValue(),
         RecordField::derived},
        {"time", time_ ? RecordValue(Tensor({time_->first, time_->second})) : RecordValue(),
         RecordField::derived},
        {"locations",
         locations.empty() ? RecordValue()
                           : RecordValue(Tensor::from_data(locations, {int64_t(locations.size())})),
         RecordField::derived | RecordField::integer}};

    // 4. result: code builds an untimed specification of a set everywhere
    return Record{.type = "Specification",
                  .summary = kind,
                  .fields = fields,
                  .factory = factory,
                  .variable = "spec",
                  .printable = set_.has_value() && !time_ && locations_.empty()};
}


std::string Specification::display() const {
    // check inputs
    InputChecks checks;

    // 1. the block of the record
    return cora::display(*this);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
