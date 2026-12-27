// spaceex2cora - a SpaceEx model as the finished system
//
// The xml file gives a network of hybrid automata; its base components become a parallel hybrid
// automaton, or their product one flat automaton. One component is a hybrid automaton, one location
// without transitions a linear or nonlinear system. A linear one holds its affine outputs, except
// beside forbidden states: those are sets of the states. A cfg file adds the initial set, the input
// set, the forbidden states and the times.
//
// In a location without an invariant a run may stay, as in SpaceEx. CORA makes its jumps happen as
// soon as their guards hold, which leaves out runs of the model; urgent asks for that.
//
// Warnings: a location with jumps and no invariant, a dropped condition on an input (the sets get
// larger) and a missing derivative (taken as 0). Vectors, inequalities in flows and resets, and
// alternatives in the xml file are refused.
//
// Raises Error::file_not_found for a missing file; Error::converter_issue for a broken one and
// Error::not_supported for what CORA.cpp has no form of, both with the file and the line.
//
// Syntax:
//           model = spaceex2cora(xml_file);
//           model = spaceex2cora(xml_file, parallel);
//           model = spaceex2cora(xml_file, parallel, root_id);
//           model = spaceex2cora(xml_file, parallel, root_id, cfg_file);
//           model = spaceex2cora(xml_file, parallel, root_id, cfg_file, name);
//           model = spaceex2cora(xml_file, parallel, root_id, cfg_file, name, urgent);
//
// Inputs:
//           xml_file - the path of the xml file, any string (the ending .xml may be left out)
//           parallel - (optional) true: a component each (default), false: their flat product
//           root_id - (optional) the id of the root component, any string; default: the entry
//             system of the cfg file if the model has it, else the last component
//           cfg_file - (optional) the path of the cfg file, any string; default: none
//           name - (optional) the name of the model, any string; default: that of the xml file
//           urgent - (optional) whether the jumps of a location without an invariant happen as
//             soon as their guards hold, as in CORA; default: false
//
// Outputs:
//           model - the system, the names of the file and the contents of the cfg file
//
// See also: cora2spaceex, HybridAutomaton, ParallelHybridAutomaton
//
// References:
//    [1] G. Frehse. "An introduction to SpaceEx v0.8", 2010.
//    [2] A. Donze, G. Frehse. "Modular, hierarchical models of control systems in SpaceEx",
//        ECC 2013.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Maximilian Perschl, Johann Schoepfer
// CORA: converter/spaceex2cora/spaceex2cora.m
// CORA: converter/spaceex2cora/phase1/SX2structHA.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "dynamics/spaceex/private/priv.h"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of spaceex2cora are wrong.
void aux_check_inputs(const std::string &xml_file) {
    if (xml_file.empty()) {
        CORA_FAIL(Error::wrong_value, "the path of a SpaceEx model is expected, got an empty text");
    }
}

/// The position of the component with the id, or the number of components.
std::size_t aux_find(const std::vector<Template> &templates, const std::string &id) {
    std::size_t i = 0;
    while (i < templates.size() && templates[i].id != id) {
        ++i;
    }
    return i;
}

/// The position of the root: the component asked for, that of the cfg file, or the last one.
std::size_t aux_root(const std::vector<Template> &templates, const std::string &root_id,
                     const Text &system) {
    if (!root_id.empty()) {
        const std::size_t i = aux_find(templates, root_id);
        if (i == templates.size()) {
            std::string ids;
            for (const Template &t : templates) {
                ids += (ids.empty() ? "" : ", ") + t.id;
            }
            priv_fail(Error::converter_issue, templates.front().place,
                      "no component '" + root_id + "'; the file has " + ids);
        }
        return i;
    }
    if (system.text.empty()) {
        return templates.size() - 1;
    }
    const std::size_t i = aux_find(templates, system.text);
    if (i == templates.size()) {
        priv_warn(Warning::fallback, system.place,
                  "the model has no component '" + system.text + "': its last one is the root");
    }
    return i == templates.size() ? i - 1 : i;
}

/// The base components below the root, or their product as the only one.
std::vector<Instance> aux_instances(const std::vector<Template> &templates, std::size_t root,
                                    bool parallel, Names &names) {
    std::vector<Instance> all = priv_instantiate(templates, root, names);
    return parallel ? all : std::vector<Instance>{priv_product(all)};
}

/// A linear system without its outputs if there are forbidden states: those are sets of x, and
/// verify reads a specification on y. SpaceExModel::output keeps the outputs.
void aux_specs_on_states(SpaceExModel &model) {
    const auto *sys = std::get_if<LinearSys>(&model.system);
    if (sys != nullptr && !model.specs.empty()) {
        model.system = LinearSys(sys->A(), sys->B(), sys->c(), std::nullopt);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

SpaceExModel spaceex2cora(const std::string &xml_file, bool parallel, const std::string &root_id,
                          const std::string &cfg_file, const std::string &name, bool urgent) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(xml_file);
    }

    // 1. the files
    const std::vector<Template> templates = priv_templates(priv_read_xml(xml_file));
    const Config config = cfg_file.empty() ? Config{} : priv_read_config(cfg_file);
    // 2. the base components below the root, or their product, with the variables bound
    const std::size_t root = aux_root(templates, root_id, config.system);
    Names names;
    std::vector<Instance> instances = aux_instances(templates, root, parallel, names);
    // 3. the states, the inputs and the outputs of each
    const std::vector<Component> components = priv_classify(std::move(instances), names);
    // 4. the system, its name by default that of the file
    SpaceExModel model = priv_formalize(
        components, names, name.empty() ? std::filesystem::path(xml_file).stem().string() : name,
        urgent);
    // 5. the initial set, the specifications and the times
    priv_apply_config(config, components, names, model);
    // 6. forbidden states are sets of the states
    aux_specs_on_states(model);
    return model;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
