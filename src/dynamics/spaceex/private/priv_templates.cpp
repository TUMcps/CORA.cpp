// priv_templates - the components of a SpaceEx model as they are written
//
// A base component has parameters, locations and transitions, a network component parameters and
// binds. The formulas stay texts with their lines: their names get a meaning only where a network
// binds the parameters. A component without locations and binds is refused, and so are vectors and
// matrices as parameters.
//
// Errors are raised by priv_fail (CORA_FAIL with the file and the line in front of the message):
// Error::converter_issue for a missing attribute, an unknown or
// repeated component and a transition between unknown locations.
//
// Syntax:
//           templates = priv_templates(root);
//
// Inputs:
//           root - the root element <sspaceex>
//
// Outputs:
//           templates - the components in the order of the file
//
// See also: priv_read_xml, priv_instantiate

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer
// CORA: converter/spaceex2cora/phase1/step2/ParseTemplates.m
// CORA: converter/spaceex2cora/phase1/step2/ComputeBaseComponent.m
// CORA: converter/spaceex2cora/phase1/step2/ComputeNetworkComponent.m
// CORA: converter/spaceex2cora/phase1/step2/CollectVariables.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "dynamics/spaceex/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Elements of a component -------------------------------------------------------------------------

/// The text without white space at its ends.
std::string aux_trim(const std::string &text) {
    const std::size_t from = text.find_first_not_of(" \t\r\n");
    return from == std::string::npos
               ? std::string()
               : text.substr(from, text.find_last_not_of(" \t\r\n") - from + 1);
}

/// The parameter of an element <param>.
Parameter aux_parameter(const XmlNode &node) {
    const std::string *controlled = node.find("controlled"), *dynamics = node.find("dynamics");
    const Parameter p{node.at("name"), node.at("type") == "label",
                      controlled != nullptr && *controlled == "false" &&
                          (dynamics == nullptr || *dynamics != "const")};
    // a vector or matrix has no counterpart in the state vector of names
    for (const char *size : {"d1", "d2"}) {
        const std::string *d = node.find(size);
        if (d != nullptr && *d != "1" && !p.is_label) {
            priv_fail(Error::not_supported, node.place,
                      "the parameter '" + p.name + "' is a vector or matrix (" + size + " = " + *d +
                          "): write one parameter per entry");
        }
    }
    // SpaceEx also knows integers, whose values are read as reals
    const std::string &type = node.at("type");
    if (type != "label" && type != "real") {
        priv_warn(Warning::fallback, node.place,
                  "the parameter '" + p.name + "' of type '" + type + "' is read as real");
    }
    return p;
}

/// The position of the location with the id.
int64_t aux_location_at(const Template &t, const std::string &id, const Place &place) {
    for (std::size_t i = 0; i < t.locations.size(); ++i) {
        if (t.locations[i].id == id) {
            return int64_t(i);
        }
    }
    priv_fail(Error::converter_issue, place,
              "a transition of '" + t.id + "' names the location " + id + ", which does not exist");
}

/// The bind of an element <bind>.
Bind aux_bind(const XmlNode &node) {
    Bind b{node.at("component"), node.at("as"), {}, node.place};
    for (const XmlNode &map : node.children) {
        if (map.name == "map") {
            b.map.emplace_back(map.at("key"), Text{aux_trim(map.text.text), map.text.place});
        }
    }
    return b;
}


// Components --------------------------------------------------------------------------------------

/// Adds the element of a component to it; elements of the graphical editor are passed over.
void aux_add_element(const XmlNode &node, Template &t) {
    if (node.name == "param") {
        t.parameters.push_back(aux_parameter(node));
    } else if (node.name == "location") {
        const std::string &id = node.at("id");
        const std::string *name = node.find("name");
        t.locations.push_back({id, name != nullptr && !name->empty() ? *name : "S" + id,
                               node.text_of("flow"), node.text_of("invariant")});
    } else if (node.name == "bind") {
        t.binds.push_back(aux_bind(node));
    } else if (node.name == "note") {
        t.hybrid = aux_trim(node.text.text) == kHybridNote;
    }
}

/// The transitions of a component, whose locations are known by now.
void aux_add_transitions(const XmlNode &component, Template &t) {
    for (const XmlNode &node : component.children) {
        if (node.name == "transition") {
            Text label = node.text_of("label");
            label.text = aux_trim(label.text);
            t.transitions.push_back({aux_location_at(t, node.at("source"), node.place),
                                     aux_location_at(t, node.at("target"), node.place),
                                     std::move(label), node.text_of("guard"),
                                     node.text_of("assignment")});
        }
    }
}

/// The component of an element <component>.
Template aux_component(const XmlNode &node) {
    Template t;
    t.id = node.at("id");
    t.place = node.place;
    for (const XmlNode &child : node.children) {
        aux_add_element(child, t);
    }
    aux_add_transitions(node, t);
    // either locations or components inside
    if (t.locations.empty() == t.binds.empty()) {
        priv_fail(Error::converter_issue, node.place,
                  "the component '" + t.id +
                      (t.binds.empty() ? "' has neither locations nor components"
                                       : "' has both locations and components"));
    }
    return t;
}

/// Raises if the last component has the id of another one.
void aux_check_id(const std::vector<Template> &all) {
    for (std::size_t i = 0; i + 1 < all.size(); ++i) {
        if (all[i].id == all.back().id) {
            priv_fail(Error::converter_issue, all.back().place,
                      "the component '" + all[i].id + "' is defined twice");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Template> priv_templates(const XmlNode &root) {
    // 1. the root of a SpaceEx file
    if (root.name != "sspaceex") {
        priv_fail(Error::converter_issue, root.place,
                  "the root element is <" + root.name + ">, a SpaceEx model has <sspaceex>");
    }
    // 2. its components
    std::vector<Template> out;
    // 3. each id once
    for (const XmlNode &node : root.children) {
        if (node.name == "component") {
            out.push_back(aux_component(node));
            aux_check_id(out);
        }
    }
    // 4. there is at least one
    if (out.empty()) {
        priv_fail(Error::converter_issue, root.place, "the file defines no component");
    }
    // 5. all of them
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
