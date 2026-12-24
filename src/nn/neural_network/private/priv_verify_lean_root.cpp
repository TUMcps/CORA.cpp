// priv_verify_lean_root - the lean root check of verify's bounding
//
// lean_root_check: before the branch and bound, a box with few moved inputs is bounded by a
// zonotope of only those generators and no record. test_lean_nn_lean_root compares its margin and
// verdict with the proven check where the memory holds a generator per error; with fewer slots
// nothing compares it.
//
// See also: priv_verify_zonotack.h, priv_verify_phase2.cpp

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA has no such check
// CORA.cpp: coracpp/neuralNetwork/lean_root_check

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "global/tensor/device_memory.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn/neural_network/private/priv_verify_zonotack.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace cora::nn {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

} // namespace


// ===========================================  MAIN  =========================================== //

// The lean root -----------------------------------------------------------------------------------

// NOLINT(length): the root's check and its memory back-off
bool ConZonotopeBounding::aux_lean_root(const NnProblem &problem,
                                        std::map<std::string, double> &stats) const {
    // 1. the time spent here goes to the statistics
    const StepTimer timer(&stats, "lean_root_seconds", problem.outer_lo.device_id());

    // 2. the boxes, and the memory a pass may use
    const int64_t boxes = problem.outer_lo.shape()[0];
    const int64_t budget = aux_free_share(problem.batch_memory_budget / 4);

    // 3. each box: its moved inputs as generators; its case's polytopes must all be excluded
    try {
        priv_oom_site("lean_root");
        for (int64_t i = 0; i < boxes; ++i) {
            const auto [xi, ri, ci] = aux_box(problem, i);
            // the moved inputs: each a generator, if they fit a layer's generators
            const std::vector<int64_t> moved = ri.squeeze(0).greater(ri.zeros_like({1})).nonzero();
            int64_t widest = net_->n0;
            for (const int64_t w : net_->widths) {
                widest = std::max(widest, w);
            }
            const auto p = int64_t(moved.size());
            stats["lean_root_generators"] = double(p);
            if (p == 0) {
                return false;
            }
            if (8 * 2 * p * widest > budget) {
                stats["fallback_lean_root"] += 1;
                return false;
            }
            // the net: no record, a layer's slots where its errors are (the rest: the interval)
            ZonoNet net(problem.net(), double(p), kInf, o_.poly_method, "length");
            net.dynamic_slot_bytes = budget;
            net.deadline = net_->deadline;
            std::vector<double> ids;
            ids.reserve(moved.size());
            for (const int64_t d : moved) {
                ids.push_back(double(d));
            }
            const ZonoInput in = net.input_zonotope(xi, ri, Tensor::like(xi, ids, {1, p}));
            const ZonoPropagation out =
                net.forward(in.c, in.dr, in.G, xi.zeros_like({1, 0}), nullptr, false);
            stats["lean_root_factors"] = double(out.G.shape()[1]);
            // every polytope of the interval's case excluded by the zonotope's margins
            const Tensor lower = aux_margins(out);
            priv_record_lean_root(ci, lower);
            stats["lean_root_margin"] = lower.max(2).min().item();
            if (!(aux_excluded_lower(lower, ci).min().item() > 0)) {
                return false;
            }
        }
    } catch (const std::exception &error) {
        // out of memory, or the deadline: the usual branch and bound
        if (!priv_is_oom(error) && !is_deadline(error)) {
            std::rethrow_exception(std::current_exception());
        }
        free_device_cache(problem.outer_lo.device_id());
        stats["lean_root_oom"] += 1;
        return false;
    }

    // 4. every box is excluded by the lean root
    stats["lean_root_verified"] = 1;
    return true;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
