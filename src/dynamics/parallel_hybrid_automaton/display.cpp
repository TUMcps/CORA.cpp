// display - the record of a parallel hybrid automaton
//
// The name, the components and, per component, the source of each of its inputs.
//
// Syntax:
//           pHA.record();
//           display(pHA);
//           std::cout << pHA;
//
// Inputs:
//           pHA - a parallel hybrid automaton
//
// Outputs:
//           -
//
// See also: cora/global/display.h

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@parallelHybridAutomaton/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sources of the inputs of one component: "u1 <- output 2 of component 1, u2 <- u1".
std::string aux_sources(const std::vector<InputBind> &binds) {
    std::string text;
    for (std::size_t j = 0; j < binds.size(); ++j) {
        const InputBind &b = binds[j];
        const std::string source = b.is_global()
                                       ? "global input " + std::to_string(b.index)
                                       : "output " + std::to_string(b.index) + " of component " +
                                             std::to_string(b.component);
        text += (j > 0 ? "\n" : "") + std::string("input ") + std::to_string(j) + " <- " + source;
    }
    return text.empty() ? "none" : text;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Record ParallelHybridAutomaton::record() const {
    // check inputs
    InputChecks checks;

    // 1. the name, then every component in full and the sources of its inputs
    std::vector<RecordField> fields = {{"name", name_}};
    // 2. every component and its inputs
    for (std::size_t i = 0; i < components_.size(); ++i) {
        // 2.a the component as a nested record
        fields.push_back({"component " + std::to_string(i),
                          std::make_shared<const Record>(components_[i].record())});
        // 2.b where its inputs come from
        fields.push_back(
            {"inputs of " + std::to_string(i), aux_sources(input_binds_[i]), RecordField::derived});
    }
    // 3. result: name, components and bindings
    return Record{.type = "ParallelHybridAutomaton",
                  .summary = "'" + name_ + "', " + counted(dim(), "state") + ", " +
                             counted(int64_t(components_.size()), "component"),
                  .fields = fields,
                  .variable = "pHA",
                  .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
