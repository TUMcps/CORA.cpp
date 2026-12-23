// priv_fallbacks - the methods of verify that memory, time or the problem replaced in a run
//
// The options name the methods of a run. Where one runs out of memory or time or does not take the
// problem, another method answers: sound, but not what was asked for. Each such place counts itself
// in the statistics ("fallback_..." or an older name); this table says in words what was replaced,
// by what and why, for the result. A smaller batch or chunk is no fallback: the method is the same.
//
// Syntax:
//           result.fallbacks = priv_fallbacks(stats);
//
// Inputs:
//           stats - the statistics of the run
//
// Outputs:
//           fallbacks - one entry per counted place, in the order of the table
//
// See also: priv_verify.h, NnFallback, docs/nn_verification.md

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the text of what a run replaced

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "nn/neural_network/private/priv_verify.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One place: its statistic, what it replaces, by what and why.
struct Place {
    const char *stat, *replaced, *by, *why;
    bool counts = true; ///< the statistic is a count, else a value
};

constexpr const char *kMemory = "out of memory";
constexpr const char *kBudget = "the memory budget";
constexpr const char *kRange = "a bound beyond the float range";

constexpr Place kPlaces[] = {
    // the bounding as a whole
    {"fallback_attack_alone", "the bounding", "the attack alone", "the net (see the note)"},
    {"prepare_oom", "the bounding", "the attack alone", kMemory},
    {"fallback_out_of_range", "the bounding", "the attack alone", kRange},
    {"bab_oom", "the branch and bound", "the attack alone", kMemory},
    {"bab_out_of_range", "the branch and bound", "the attack alone", kRange},
    {"root_check_oom", "the root check", "the attack", kMemory},
    {"lean_root_oom", "the lean root check", "the usual search", "out of memory or time"},
    {"fallback_lean_root", "the lean root check", "the usual search", kBudget},
    // the generators of the zonotopes
    {"slot_budget", "the error slots of the options", "fewer slots per layer", kBudget, false},
    {"init_gen_budget", "the input generators of the options", "fewer of them", kBudget, false},
    {"fallback_root_budget", "a slot per crossing neuron and all input generators at the root",
     "fewer of them", "the memory budget or the free memory"},
    {"fallback_root_oom", "the root's zonotope", "one of fewer generators or slots", kMemory},
    // CROWN's bounds of the layer inputs
    {"fallback_layer_bounds", "CROWN's layer bounds", "the zonotope's", kMemory},
    {"fallback_slope_steps", "the slope steps of the layer bounds", "plain passes", kMemory},
    {"fallback_neuron_bounds", "CROWN's bounds of some neurons", "the zonotope's", kMemory},
    {"fallback_windows", "CROWN's bounds of some neurons on their windows",
     "those on the whole layers", "out of memory or time"},
    {"fallback_product_planes", "the products' planes", "the zonotope's lines",
     "a round of layer bounds took too long"},
    // the searches
    {"fallback_relu_rows", "the ReLU rows of the refinement", "fewer or none", kMemory},
    {"fallback_look_ahead", "the look-ahead's split", "BaBSR's", kMemory},
    {"fallback_affine_inapplicable", "affine-bab", "crown-bab",
     "a layer that is no ReLU, a polytope of several rows or too many neurons"},
    {"fallback_affine_oom", "affine-bab", "crown-bab", kMemory},
    {"fallback_affine_open", "affine-bab", "crown-bab", "undecided within its limits"},
    {"relu_bab_frontier_cut", "the rest of relu-bab's search", "no verdict",
     "the memory limit of the open nodes"},
    {"crown_bab_frontier_cut", "the rest of crown-bab's search", "no verdict",
     "the memory limit of the open nodes"},
};

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<NnFallback> priv_fallbacks(const std::map<std::string, double> &stats) {
    // 1. the list
    std::vector<NnFallback> out;

    // 2. the counted places in the table's order
    for (const Place &place : kPlaces) {
        const auto it = stats.find(place.stat);
        if (it == stats.end() || (place.counts && !(it->second > 0))) {
            continue;
        }
        const int64_t count = place.counts ? int64_t(it->second) : 1;
        out.push_back({place.replaced, place.by, place.why, count});
    }

    // 3. the replaced methods
    return out;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
