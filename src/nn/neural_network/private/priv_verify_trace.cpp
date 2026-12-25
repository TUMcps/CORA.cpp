// priv_verify_trace - the tests' records of verify's search: guides, bounds, choices
//
// The records that the oracle tests set before a call of verify and read after it. None is set by
// default: each place in the search then reads one null pointer. No number of the search comes
// from here.
//
// See also: priv_verify.h, cora/nn/neural_network/nn_results.h

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the tests' records of verify's search

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/nn_results.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The records -------------------------------------------------------------------------------------

/// The records that are set, none by default.
struct Traces {
    ZonotackTrace *zonotack = nullptr;
    std::vector<NnVerifyGuide> *guides = nullptr;
    std::vector<NnReluBabGuide> *relu_guides = nullptr;
    std::vector<NnLayerBounds> *layer_bounds = nullptr;
};

Traces &aux_traces() {
    static Traces traces;
    return traces;
}

/// The entry of an interval in the record: a new one of the case, or the last one.
NnLayerBounds &aux_entry(std::vector<NnLayerBounds> &boxes, const Tensor &box_case, bool fresh) {
    if (fresh) {
        boxes.emplace_back();
        boxes.back().box_case = int64_t(box_case.item());
    }
    return boxes.back();
}

/// The bounds l and u of one more layer.
void aux_add_layer(std::vector<Tensor> &ls, std::vector<Tensor> &us, const Tensor &l,
                   const Tensor &u) {
    ls.push_back(l);
    us.push_back(u);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The records of the tests ------------------------------------------------------------------------

void priv_trace_zonotack(ZonotackTrace *trace) {
    // 1. from here on
    aux_traces().zonotack = trace;
}

ZonotackTrace *priv_zonotack_trace() {
    // 1. the record, if one is set
    return aux_traces().zonotack;
}

void priv_trace_guides(std::vector<NnVerifyGuide> *guides) {
    // 1. from here on
    aux_traces().guides = guides;
}

std::vector<NnVerifyGuide> *priv_guide_trace() {
    // 1. the record, if one is set
    return aux_traces().guides;
}

void priv_trace_relu_guides(std::vector<NnReluBabGuide> *guides) {
    // 1. from here on
    aux_traces().relu_guides = guides;
}

std::vector<NnReluBabGuide> *priv_relu_guide_trace() {
    // 1. the record, if one is set
    return aux_traces().relu_guides;
}

void priv_trace_layer_bounds(std::vector<NnLayerBounds> *boxes) {
    // 1. from here on
    aux_traces().layer_bounds = boxes;
}


// The bounds of the search ------------------------------------------------------------------------

void priv_record_alpha(const std::vector<int64_t> &sets, const Tensor &lower) {
    // 1. the record
    ZonotackTrace *trace = priv_zonotack_trace();

    // 2. into its last batch, if there is one (relu-bab's root has none)
    if (trace && !trace->alpha.empty()) {
        trace->alpha.back().push_back({sets, lower});
    }
}

void priv_record_lean_root(const Tensor &box_case, const Tensor &lower) {
    // 1. the record, if one is set
    if (ZonotackTrace *trace = priv_zonotack_trace()) {
        trace->lean_root_cases.push_back(int64_t(box_case.item()));
        trace->lean_root.push_back(lower);
    }
}

void priv_record_root(const std::vector<double> &bounds, const std::vector<int64_t> &polytopes) {
    // 1. the record
    std::vector<NnVerifyGuide> *guides = priv_guide_trace();

    // 2. into its last search
    if (guides && !guides->empty()) {
        guides->back().root = bounds;
        guides->back().polytopes = polytopes;
    }
}

void priv_record_bounds(const Tensor &bounds) {
    // 1. the record
    std::vector<NnVerifyGuide> *guides = priv_guide_trace();

    // 2. nothing to do without a search
    if (!guides || guides->empty()) {
        return;
    }

    // 3. a list of rows per node
    for (int64_t i = 0; i < bounds.shape()[0]; ++i) {
        guides->back().bounds.push_back(bounds.slice(0, i, i + 1).data());
    }
}

void priv_record_layer_bounds(const Tensor &box_case, const ZonoPropagation &out,
                              const ZonoNet &net, const ZonoBounds *cut) {
    // 1. the record
    std::vector<NnLayerBounds> *boxes = aux_traces().layer_bounds;

    // 2. nothing to do without one
    if (!boxes) {
        return;
    }

    // 3. the zonotope's bounds open the interval's entry
    NnLayerBounds &box = aux_entry(*boxes, box_case, !cut);

    // 4. the bounds of every ReLU layer
    for (const ZonoLayerRecord &rec : out.layers) {
        const auto k = std::size_t(rec.index);
        if (net.activations[k] == Activation::relu) {
            const bool held = cut && k < cut->l.size() && cut->l[k].defined();
            aux_add_layer(cut ? box.l : box.zonotope_l, cut ? box.u : box.zonotope_u,
                          held ? cut->l[k] : rec.l, held ? cut->u[k] : rec.u);
            // after the rounds `out` is the zonotope propagated at their bounds
            if (cut) {
                aux_add_layer(box.enclosed_l, box.enclosed_u, rec.l, rec.u);
            }
        }
    }
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
