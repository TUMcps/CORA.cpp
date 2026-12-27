// priv_product - the flat automaton of several components
//
// A location of the product is a tuple of locations; its flow holds the flows, its invariant the
// invariants of the tuple. A transition jumps alone, unless its label occurs in both automata: then
// one of each jumps together. CORA ignores the labels here, so that synchronized components jump
// one by one. Two components may give one variable the same flow, not different ones.
//
// Raises Error::converter_issue with the file and the line for contradicting assignments;
// Error::not_supported for a product of too many locations.
//
// Syntax:
//           product = priv_product(instances);
//
// Inputs:
//           instances - the base components, at least one
//
// Outputs:
//           product - their product; the last component counts fastest in its locations
//
// See also: priv_instantiate, ParallelHybridAutomaton::location_product

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer
// CORA: converter/spaceex2cora/phase1/step4/ProductMerge.m
// CORA: converter/spaceex2cora/phase1/step4/automatonProduct.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "dynamics/spaceex/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <set>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The most locations of a product.
constexpr std::size_t kMaxModes = 20000;

/// Both lists of assignments; a variable in both must get the same value.
std::vector<Assignment> aux_join(std::vector<Assignment> a, const std::vector<Assignment> &b) {
    for (const Assignment &y : b) {
        const auto same = std::find_if(
            a.begin(), a.end(), [&](const Assignment &x) { return x.variable == y.variable; });
        if (same == a.end()) {
            a.push_back(y);
        } else if (!priv_same(same->value, y.value)) {
            priv_fail(Error::converter_issue, y.place,
                      "two components give one variable different values, the other one in line " +
                          std::to_string(same->place.line));
        }
    }
    return a;
}

/// Both lists one after the other.
template <class T>
std::vector<T> aux_concat(std::vector<T> a, const std::vector<T> &b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

/// The labels of the transitions of an automaton.
std::set<std::string> aux_labels(const Instance &instance) {
    std::set<std::string> out;
    for (const Mode &mode : instance.modes) {
        for (const Jump &jump : mode.jumps) {
            if (!jump.label.empty()) {
                out.insert(jump.label);
            }
        }
    }
    return out;
}

/// The jumps from the pair of the locations i of a and j of b, in the numbers of the product.
std::vector<Jump> aux_jumps(const Instance &a, std::size_t i, const Instance &b, std::size_t j,
                            const std::set<std::string> &shared) {
    const auto pair = [&](int64_t x, int64_t y) { return x * int64_t(b.modes.size()) + y; };
    std::vector<Jump> out;
    for (const Jump &s : a.modes[i].jumps) {
        // alone, or together with each jump of b on the same label
        if (!shared.contains(s.label)) {
            out.push_back(s);
            out.back().target = pair(s.target, int64_t(j));
            continue;
        }
        for (const Jump &t : b.modes[j].jumps) {
            if (t.label == s.label) {
                out.push_back({pair(s.target, t.target), s.label, aux_concat(s.guard, t.guard),
                               aux_join(s.reset, t.reset), s.place});
            }
        }
    }
    // the jumps of b alone
    for (const Jump &t : b.modes[j].jumps) {
        if (!shared.contains(t.label)) {
            out.push_back(t);
            out.back().target = pair(int64_t(i), t.target);
        }
    }
    return out;
}

/// The product of two automata.
Instance aux_product(const Instance &a, const Instance &b) {
    Instance out{a.name + " X " + b.name,
                 aux_concat(a.parts, b.parts),
                 aux_concat(a.part_locations, b.part_locations),
                 aux_concat(a.variables, b.variables),
                 {},
                 a.declared_inputs};
    out.declared_inputs.insert(b.declared_inputs.begin(), b.declared_inputs.end());
    if (a.modes.size() * b.modes.size() > kMaxModes) {
        CORA_FAIL(Error::not_supported, "the flat automaton has more than " +
                                            std::to_string(kMaxModes) +
                                            " locations: convert with parallel = true");
    }
    // the labels on which both jump together
    std::set<std::string> shared;
    const std::set<std::string> first = aux_labels(a), second = aux_labels(b);
    std::set_intersection(first.begin(), first.end(), second.begin(), second.end(),
                          std::inserter(shared, shared.end()));
    // a location per pair
    for (std::size_t i = 0; i < a.modes.size(); ++i) {
        for (std::size_t j = 0; j < b.modes.size(); ++j) {
            const Mode &s = a.modes[i], &t = b.modes[j];
            out.modes.push_back({s.name + " X " + t.name, aux_concat(s.tuple, t.tuple),
                                 aux_join(s.flow, t.flow), aux_concat(s.invariant, t.invariant),
                                 aux_jumps(a, i, b, j, shared), s.place});
        }
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Instance priv_product(const std::vector<Instance> &instances) {
    // 1. the first component
    Instance out = instances.front();
    // 2. with each further one, from left to right
    for (std::size_t i = 1; i < instances.size(); ++i) {
        out = aux_product(out, instances[i]);
    }
    // 3. the variables in the order of the network, each once
    std::sort(out.variables.begin(), out.variables.end());
    out.variables.erase(std::unique(out.variables.begin(), out.variables.end()),
                        out.variables.end());
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
