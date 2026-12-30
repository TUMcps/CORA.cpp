// priv_verify_phase2 - the memory budget, CROWN and crown-bab of the bounding
//
// What the options add to the zonotack loop (docs/nn_verification.md): the memory budget (fewer
// error slots and input generators, the rest in the interval center), the check's CROWN rounds and
// backward bound, zonotope-alpha's optimized slopes (and its registration), and the ReLU-split
// branch and bound with CROWN's node bound (crown-bab, affine-bab) with its root net. The zonotack
// loop itself is priv_verify_zonotack.cpp, the dual certificate and relu-bab
// priv_verify_relu_bab.cpp, the look-ahead neuron split priv_verify_heuristics.cpp.
//
// See also: priv_verify_zonotack.h, priv_verify_zonotack.cpp, priv_crown_bab.cpp,
//           priv_verify_dual.cpp
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: Phase 2 of verify's bounding (memory budget, CROWN, slopes, crown-bab)
// CORA.cpp: coracpp/neuralNetwork/verify_bounding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "global/tensor/device_memory.h"
#include "nn/neural_network/private/priv_outward.h"
#include "nn/neural_network/private/priv_refine_steps.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn/neural_network/private/priv_verify_zonotack.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kMiB = 1048576.0;

/// The statistics of the root's bounds ("before" and "after" CROWN's rounds): per activation layer
/// the sum of the widths, per ReLU layer its crossing neurons and, over those that crossed at the
/// first call (masks), the widths.
void aux_tally(const ZonoNet &net, const ZonoPropagation &p, const std::string &when,
               std::vector<Tensor> &masks, std::map<std::string, double> &stats) {
    double count = 0, width = 0;
    std::size_t r = 0;
    for (const ZonoLayerRecord &rec : p.layers) {
        // every activation layer: the sum of its input bounds' widths (the finite ones)
        const Tensor span = rec.u - rec.l;
        stats["relu_bab_span_layer" + std::to_string(rec.index) + "_" + when] =
            Tensor::where(span.isfinite(), span, span.zeros_like()).sum().item();
        if (net.activations[std::size_t(rec.index)] != Activation::relu) {
            continue;
        }
        const Tensor cross =
            rec.l.less(rec.l.zeros_like()).multiply(rec.u.greater(rec.u.zeros_like()));
        if (masks.size() <= r) {
            masks.push_back(cross);
        }
        const double c = cross.sum().item(), w = masks[r++].multiply(rec.u - rec.l).sum().item();
        // the stats of the layer and the sums
        const std::string layer = "relu_bab_crown_layer" + std::to_string(rec.index);
        stats[layer + "_crossing_" + when] = c;
        stats[layer + "_width_" + when] = w;
        count += c;
        width += w;
    }
    stats["relu_bab_crown_crossing_" + when] = count;
    stats["relu_bab_crown_width_" + when] = width;
}

/// The statistics of the products' planes: used or not, and a net with products whose planes the
/// time of a round ruled out.
void aux_note_planes(const ZonoNet &net, bool planes, int64_t steps,
                     std::map<std::string, double> &stats) {
    const bool products =
        std::count(net.activations.begin(), net.activations.end(), Activation::product) > 0;
    stats["crown_product_planes"] = planes ? 1.0 : 0.0;
    if (products && steps > 0 && !planes) {
        stats["fallback_product_planes"] += 1;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //


// The memory budget -------------------------------------------------------------------------------

// NOLINT(length): the two halving loops of the budgets
void ConZonotopeBounding::aux_fit_memory(const NnProblem &problem, int64_t elements) {
    // 1. the budgets start at the options'; a set takes 8 bytes, 4 copies per factor and element
    double slots = o_.num_approx_err;
    double gens = o_.num_init_gens;
    const auto bytes = [&](const ZonoNet &net) { return 8 * 4 * net.q * elements; };

    // 2. fewer error slots per layer (half the widest layer's) until one set fits the budget
    while (bytes(*net_) > problem.memory_budget && net_->q > net_->q0) {
        int64_t widest = 0;
        for (const int64_t s : net_->slots) {
            widest = std::max(widest, s);
        }
        const int64_t half = widest / 2;
        slots = double(half);
        net_ =
            std::make_unique<ZonoNet>(aux_new_net(o_.num_init_gens, slots, o_.approx_error_order));
    }

    // 3. then fewer input generators, halved (the rest goes into the interval center)
    while (bytes(*net_) > problem.memory_budget && net_->q0 > 1) {
        const int64_t half = net_->q0 / 2;
        gens = double(half);
        net_ = std::make_unique<ZonoNet>(aux_new_net(gens, slots, o_.approx_error_order));
    }

    // 4. the slot budget is kept if it changed
    if (slots != o_.num_approx_err) {
        slot_budget_ = slots;
    }

    // 5. the input generator budget is kept if it changed
    if (gens != o_.num_init_gens) {
        init_gen_budget_ = gens;
    }
}

int64_t ConZonotopeBounding::aux_free_share(int64_t budget) const {
    // 1. at most 90 % of the device's free memory (on the CPU: the budget itself)
    const int64_t free = device_memory(A_.device_id()).free;
    return free < 0 ? budget : std::min(budget, int64_t(double(free) * 0.9));
}

StepTimer::StepTimer(std::map<std::string, double> *stats, const char *name, Device device)
    : stats_(stats), name_(name), started_(now_seconds()), device_(device), peak_(true) {}


// The bounds of the check -------------------------------------------------------------------------

void ConZonotopeBounding::aux_backward_lower(const ZonoPropagation &out, const Tensor &xi,
                                             const Tensor &ri, const Tensor &ci, const Tensor &si,
                                             Tensor &lower) {
    // 1. CROWN's backward bound where it is better, on the rows the zonotope left open
    lower = aux_crown_lower(out, xi, ri, si, lower, aux_excluded_lower(lower, ci), false);
}

void ConZonotopeBounding::aux_check_crown(const ZonoInput &in, const Tensor &xi, const Tensor &ri,
                                          const Tensor &si, ZonoPropagation &out) {
    // 1. per round: CROWN's bounds of the layers' inputs, then the zonotope at their intersection
    for (int64_t r = 0; r < o_.check_crown_rounds && !aux_late(); ++r) {
        const StepTimer crown_timer(stats_, "check_crown_seconds");
        const ZonoBounds bounds =
            priv_crown_bounds(out, *net_, xi, ri, o_.check_crown_iterations, o_.relu_bab_crown_step,
                              problem_->batch_memory_budget / 8, deadline_, o_.crown_softmax_lse);
        out = net_->forward(in.c, in.dr, in.G, si, nullptr, true, nullptr, &bounds);
    }
}

// NOLINT(length): the two optional refinements of the open sets, one block each
void ConZonotopeBounding::aux_optimize(const Tensor &xi, const Tensor &ri, const Tensor &ci,
                                       const Tensor &si, const Tensor &gap, Tensor &excluded,
                                       std::vector<int64_t> &open) {
    // 1. optimized ReLU slopes for the near open sets (zonotope-alpha); what they verify closes
    if (alpha_ && !open.empty() && o_.alpha_iterations > 0) {
        // the sets whose gap is at most optimize_gap (all for inf)
        const std::vector<int64_t> near = aux_near(open, gap);
        if (!near.empty()) {
            const StepTimer timer(stats_, "alpha_seconds");
            (*stats_)["alpha_sets"] += double(near.size());
            // the slopes of the zonotope's lines or CROWN's backward pass
            const Tensor xn = xi.take(near, 0), rn = ri.take(near, 0), cn = ci.take(near, 0),
                         sn = si.take(near, 0), en = excluded.take(near, 0);
            const Tensor ex = o_.alpha_method == "crown"
                                  ? aux_crown_alpha_excluded(xn, rn, cn, sn, en)
                                  : aux_alpha_excluded(xn, rn, cn, sn, en);
            excluded = priv_put_rows(excluded, near, ex);
            // the tests' record: the near sets as sets of the batch
            if (ZonotackTrace *trace = priv_zonotack_trace()) {
                for (ZonotackTrace::AlphaStep &alpha_step : trace->alpha.back()) {
                    for (int64_t &set : alpha_step.sets) {
                        set = near[std::size_t(set)];
                    }
                }
            }
            // the sets the slopes verified
            const std::size_t before = open.size();
            open = priv_where(1.0 - excluded.min(1));
            (*stats_)["alpha_verified"] += double(before - open.size());
        }
    }

    // 2. the dual certificate for the near open sets; the polytopes it verifies close
    if (o_.dual_certificate) {
        const std::vector<int64_t> near = aux_near(open, gap);
        if (!near.empty()) {
            // the propagation of these sets, recorded, and their rows' dual bounds
            const StepTimer timer(stats_, "dual_seconds");
            const Tensor cn = ci.take(near, 0), sn = si.take(near, 0);
            const ZonoInput in = net_->input_zonotope(xi.take(near, 0), ri.take(near, 0));
            const ZonoPropagation out = net_->forward(in.c, in.dr, in.G, sn, nullptr, true);
            const Tensor ex =
                aux_excluded_lower(aux_dual_margins(out, sn), cn).maximum(excluded.take(near, 0));
            excluded = priv_put_rows(excluded, near, ex);
            // the sets the dual bound verified
            const std::size_t before = open.size();
            open = priv_where(1.0 - excluded.min(1));
            (*stats_)["dual_verified"] += double(before - open.size());
        }
    }
}


// The dual and CROWN lower bounds -----------------------------------------------------------------

Tensor ConZonotopeBounding::aux_crown_alpha_excluded(const Tensor &xi, const Tensor &ri,
                                                     const Tensor &ci, const Tensor &si,
                                                     const Tensor &excluded) const {
    // 1. the zonotope of the intervals, its propagation and its margins
    const ZonoInput in = net_->input_zonotope(xi, ri);
    const ZonoPropagation out = net_->forward(in.c, in.dr, in.G, si, nullptr, true);
    const Tensor zono = aux_margins(out);

    // 2. the polytopes the zonotope excludes, and those CROWN's bound with optimized slopes does
    const Tensor ex = excluded.maximum(aux_excluded_lower(zono, ci));
    const Tensor lower = aux_crown_lower(out, xi, ri, si, zono, ex, true);

    // 3. the tests' record of the bounds, for every set
    if (priv_zonotack_trace()) {
        priv_record_alpha(priv_where(ci.ones_like({ci.shape()[0]})), lower);
    }

    // 4. the polytopes excluded
    return ex.maximum(aux_excluded_lower(lower, ci));
}

std::vector<int64_t> ConZonotopeBounding::aux_open_rows(const Tensor &excluded) const {
    // 1. the polytopes that some set has open, and the real rows
    const std::vector<double> open = (1.0 - excluded).max(0).data(), real = real_row_.data();
    std::vector<int64_t> rows;

    // 2. the real rows (not the padding rows) of the open polytopes
    for (int64_t p = 0; p < P_; ++p) {
        if (open[std::size_t(p)] <= 0) {
            continue;
        }
        for (int64_t k = 0; k < K_; ++k) {
            if (real[std::size_t(p * K_ + k)] > 0) {
                rows.push_back(p * K_ + k);
            }
        }
    }

    // 3. the rows, as indices into the P K rows
    return rows;
}

// NOLINT(length): one bound of the open rows, one statement per tensor
Tensor ConZonotopeBounding::aux_crown_lower(const ZonoPropagation &out, const Tensor &xi,
                                            const Tensor &ri, const Tensor &si, const Tensor &lower,
                                            const Tensor &excluded, bool alpha) const {
    // 1. the real rows of the polytopes that are still open
    const std::vector<int64_t> rows = aux_open_rows(excluded);

    // 2. nothing to bound without an open row
    if (rows.empty()) {
        return lower;
    }

    // 3. the number of sets, and the open rows as CROWN's output rows
    const int64_t B = xi.shape()[0];
    const Tensor R = AT_.matrix_transpose().take(rows, 0);

    // 4. the default pass bounds a softmax above by its log-sum-exp if asked
    ZonoBackward soft; // the default pass, a softmax above by its log-sum-exp if asked
    soft.softmax_lse = o_.crown_softmax_lse;

    // 5. CROWN's bound of the rows, with optimized slopes (alpha) or by the default pass
    const Tensor bound = alpha ? priv_backward_alpha(out, *net_, si, xi, ri, R, o_.alpha_iterations,
                                                     o_.alpha_step_size, deadline_)
                               : priv_backward_lower(out, *net_, si, xi, ri, R, nullptr, &soft);

    // 6. the bound relative to the polytopes' offsets
    const Tensor offsets = b_.reshape({P_ * K_}).take(rows, 0);
    const Tensor crown = net_->outward ? priv_lower_minus(bound, offsets) : bound - offsets;
    const Tensor flat = lower.reshape({B, P_ * K_}).matrix_transpose();

    // 7. the better of the two bounds on those rows, the others as they are
    const Tensor better = flat.take(rows, 0).maximum(crown.matrix_transpose());
    return priv_put_rows(flat, rows, better).matrix_transpose().reshape({B, P_, K_});
}

std::vector<int64_t> ConZonotopeBounding::aux_near(const std::vector<int64_t> &open,
                                                   const Tensor &gap) const {
    // 1. without a gap all open sets are near
    if (!gap.defined()) {
        return open;
    }

    // 2. the gaps on the host, and the sets that are near
    const std::vector<double> g = gap.data();
    std::vector<int64_t> near;

    // 3. each open set whose gap is at most optimize_gap is near
    for (const int64_t i : open) {
        if (g[std::size_t(i)] <= o_.optimize_gap) {
            near.push_back(i);
        }
    }

    // 4. the near sets
    return near;
}

Tensor ConZonotopeBounding::aux_gap(const ZonoPropagation &out, const Tensor &lower,
                                    const Tensor &excluded) const {
    // 1. the width of each row: the generators' radius, plus
    const int64_t B = out.c.shape()[0];
    Tensor radius = out.G.matmul(AT_).abs().sum(1);

    // 2. the interval center's radius
    if (out.dr.defined()) {
        radius = radius + out.dr.matmul(abs_at_);
    }

    // 3. the share of the row's width that its lower bound is below 0 (B, P, K)
    const Tensor share =
        lower.negative().divide(radius.reshape({B, P_, K_}).maximum(numerics::kTiny) * 2.0);

    // 4. per polytope its best row, per set the largest over the polytopes not excluded
    const Tensor best = share.min(2);
    return Tensor::where(excluded.greater(excluded.zeros_like()), best.full_like({1}, -kInf), best)
        .max(1);
}


// The optimized slopes ----------------------------------------------------------------------------

// NOLINT(length): the ascent of the slopes, which holds the sets' state across steps
Tensor ConZonotopeBounding::aux_alpha_excluded(const Tensor &xi_, const Tensor &ri_,
                                               const Tensor &ci_, const Tensor &si_,
                                               const Tensor &excluded_, std::vector<Tensor> *slopes,
                                               int64_t steps, const ZonoBounds *bounds) const {
    // 1. the net and the polytopes' rows as one matrix (P K, m)
    const ZonoNet &net = *net_;
    const Tensor A = A_.reshape({P_ * K_, A_.shape()[2]}), abs_a = A.abs();

    // 2. the sets in the loop (one leaves once its case is excluded), numbered by rows
    Tensor ci = ci_, si = si_, excluded = excluded_;
    std::vector<int64_t> rows(static_cast<std::size_t>(xi_.shape()[0]));

    // 3. the sets are numbered 0 to B - 1
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] = int64_t(i);
    }

    // 4. the result starts as the polytopes already excluded, with the zonotope of the intervals
    Tensor result = excluded_;
    ZonoInput in = net.input_zonotope(xi_, ri_);

    // 5. given bounds are for one set only (relu-bab's root), which stays while it is open
    if (bounds && xi_.shape()[0] != 1) {
        CORA_FAIL(Error::wrong_value, "given bounds of one set only");
    }

    // 6. the propagation at the start, recorded, and the slopes' start with their Adam moments
    ZonoPropagation out = net.forward(in.c, in.dr, in.G, si, nullptr, true, nullptr, bounds);
    std::vector<Tensor> alpha = priv_alpha_start(out, net, si), m1(alpha.size()), m2(alpha.size());

    // 7. the slopes asked for (one set): the best step's by the weakest open polytope's best row
    const Tensor open0 = 1.0 - excluded_;
    double best_score = -kInf;
    const auto consider = [&]() {
        if (!slopes) {
            return;
        }
        const Tensor best_rows = aux_margins(out).max(2);
        const Tensor masked = Tensor::where(open0.greater(open0.zeros_like()), best_rows,
                                            best_rows.full_like({1}, kInf));
        const double score = masked.min().item();
        if (slopes->empty() || score > best_score) {
            *slopes = alpha;
        }
        // a score that is not a number is no best one
        best_score = std::fmax(best_score, score);
    };

    // 8. the start's slopes as first candidate; the count of excluded polytopes for the patience
    consider();
    double count = excluded.sum().item();
    int64_t gained = 0;

    // 9. steps >= 0: that many without patience, else alpha_iterations
    const int64_t iterations = steps >= 0 ? steps : o_.alpha_iterations;

    // 10. the ascent of the slopes, stopped after alpha_patience steps without a new exclusion
    for (int64_t t = 1; t <= iterations && now_seconds() < deadline_; ++t) {
        if (steps < 0 && t - gained > o_.alpha_patience) {
            break;
        }
        // the ascent of the sum over the open polytopes of their best row's lower bound
        const Tensor lower = aux_margins(out);
        const int64_t B = lower.shape()[0];
        const Tensor best =
            priv_onehot(lower.argmax(2), K_).multiply((1.0 - excluded).expand_dims(-1));
        const Tensor w = best.reshape({B, P_ * K_});
        const Tensor S = out.G.matmul(AT_).sign().multiply(w.expand_dims(1));
        const std::vector<Tensor> g =
            priv_alpha_gradients(out, net, si, alpha, w.matmul(A), S.matmul(A).negative(),
                                 out.dr.defined() ? w.matmul(abs_a).negative() : Tensor());
        // Adam, projected onto [0, 1]
        priv_adam_slopes(alpha, m1, m2, g, t, o_.alpha_step_size);
        // every bound is sound: a polytope excluded once stays excluded
        out = net.forward(in.c, in.dr, in.G, si, nullptr, true, &alpha, bounds);
        consider();
        const Tensor reached = aux_margins(out);
        priv_record_alpha(rows, reached);
        excluded = excluded.maximum(aux_excluded_lower(reached, ci));
        result = priv_put_rows(result, rows, excluded);
        const double now = excluded.sum().item();
        if (now > count) {
            gained = t;
        }
        count = now;
        const std::vector<int64_t> open = priv_where(1.0 - excluded.min(1));
        if (open.empty()) {
            break;
        }
        if (int64_t(open.size()) == B) {
            continue;
        }
        // the open sets only, from here
        std::vector<int64_t> kept;
        kept.reserve(open.size());
        for (const int64_t i : open) {
            kept.push_back(rows[std::size_t(i)]);
        }
        rows = kept;
        excluded = excluded.take(open, 0);
        count = excluded.sum().item();
        ci = ci.take(open, 0);
        si = si.take(open, 0);
        in = {in.c.take(open, 0), in.dr.defined() ? in.dr.take(open, 0) : Tensor(),
              in.G.take(open, 0), in.dims.take(open, 0), in.values.take(open, 0)};
        for (std::size_t k = 0; k < alpha.size(); ++k) {
            if (!alpha[k].defined()) {
                continue;
            }
            alpha[k] = alpha[k].take(open, 0);
            if (m1[k].defined()) {
                m1[k] = m1[k].take(open, 0);
            }
            if (m2[k].defined()) {
                m2[k] = m2[k].take(open, 0);
            }
        }
        out = net.forward(in.c, in.dr, in.G, si, nullptr, true, &alpha, bounds);
    }

    // 11. the polytopes excluded
    return result;
}


// The branch and bound of ReLU splits with the CROWN node bound -----------------------------------

// sound: each node's bound is weak duality over its inputs (nn_verification.md, crown-bab)

// NOLINT(length): the boxes' search, which holds the verdict and the net across boxes
std::string ConZonotopeBounding::aux_crown_bab(NnProblem &problem,
                                               std::map<std::string, double> &stats) {
    // 1. the boxes of the problem
    const int64_t boxes = problem.outer_lo.shape()[0];

    // 2. each box: its root, the open rows' roots, then each open polytope's branch and bound
    for (int64_t i = 0; i < boxes; ++i) {
        const auto [xi, ri, ci] = aux_box(problem, i);
        const Tensor si = xi.zeros_like({1, 0});
        // the root as relu-bab's: the zonotope of its slots, CROWN's bounds of the layers' inputs
        if (i == 0) {
            aux_relu_bab_slots(problem, xi, ri, stats);
        }
        Tensor excluded;
        ZonoPropagation out;
        ZonoBounds bounds;
        // out of memory: a smaller root net, then no CROWN bounds, then open (unknown)
        bool crown = o_.relu_bab_crown_rounds > 0;
        for (;;) {
            try {
                const StepTimer timer(&stats, "crown_bab_root_seconds", xi.device_id());
                priv_oom_site("crown_bab_root");
                const ZonoInput in = net_->input_zonotope(xi, ri);
                out = net_->forward(in.c, in.dr, in.G, si, nullptr, true);
                priv_record_layer_bounds(ci, out, *net_);
                if (crown) {
                    aux_relu_bab_crown(xi, ri, si, out, bounds, stats);
                }
                priv_record_layer_bounds(ci, out, *net_, &bounds);
                excluded = aux_excluded(out, ci);
                break;
            } catch (const std::exception &error) {
                // what the failed pass held freed, then the next smaller try
                if (!priv_is_oom(error)) {
                    std::rethrow_exception(std::current_exception());
                }
                out = ZonoPropagation();
                bounds = ZonoBounds();
                free_device_cache(xi.device_id());
                stats["crown_bab_root_oom"] += 1;
                if (aux_shrink_root()) {
                    stats["fallback_root_oom"] += 1;
                    continue;
                }
                if (!crown) {
                    return "unknown";
                }
                crown = false;
                stats["fallback_layer_bounds"] += 1;
            }
        }
        const ZonoNet &net = *net_;
        // every open polytope on its own, the weakest first (one left open: unknown)
        std::vector<int64_t> open = aux_open_polytopes(out, excluded);
        stats["crown_bab_open_polytopes"] += double(open.size());
        const CrownBabOptions co = aux_crown_bab_options(problem);
        const auto check = [&](const Tensor &points) {
            const StepTimer timer(&stats, "crown_bab_witness_seconds");
            return priv_check_points(problem, points, ci.broadcast_to({points.shape()[0]}),
                                     *found_);
        };
        // the steps' copy in the search dtype, where it differs from the record's
        const DType sdt = problem.search_dtype();
        const bool searching = o_.crown_bab_search && (sdt != xi.dtype() || o_.native_conv);
        ZonoNet net_s = searching ? priv_zono_net_to(net, sdt, o_.native_conv) : ZonoNet(net);
        const ZonoPropagation out_s = searching ? priv_record_to(out, sdt) : ZonoPropagation();
        const ZonoBounds bounds_s = searching ? priv_bounds_to(bounds, sdt) : ZonoBounds();
        net_s.deadline = net.deadline;
        net_s.outward = net.outward && !searching; // the copy chooses only: its bounds never decide
        const CrownBabSearch store{&out_s, &net_s, &bounds_s};
        const CrownBabSearch *search = searching ? &store : nullptr;
        // the tests' record: a search each, of polytope p (-1: the roots)
        const auto record = [&](int64_t p, bool affine_forms) {
            if (std::vector<NnVerifyGuide> *guides = priv_guide_trace()) {
                NnVerifyGuide g;
                g.box_case = int64_t(ci.item());
                g.polytope = p;
                g.affine = affine_forms;
                guides->push_back(std::move(g));
            }
        };
        // the roots of all open polytopes' rows at once: one verified row excludes its polytope
        if (open.size() > 1) {
            record(-1, false);
            open = aux_crown_bab_roots(out, bounds, xi, ri, open, co, search, stats);
        }
        // affine-bab: the one-row polytopes' slopes and root bounds at once, in float64 (ReLU nets)
        AffineSlopes lines;
        bool affine = o_.affine_bab && !open.empty();
        if (affine) {
            affine = aux_affine_slopes(out, bounds, xi, ri, open, co, stats, lines);
        }
        bool skipped = stats.count("affine_bab_oom") > 0; // affine-bab ran out of memory
        for (const int64_t p : open) {
            // the polytope's real rows a_k y - b_k
            const std::vector<int64_t> real = real_row_.slice(0, p, p + 1).squeeze(0).nonzero();
            const Tensor A = A_.slice(0, p, p + 1).squeeze(0).take(real, 0);
            const Tensor b = b_.slice(0, p, p + 1).squeeze(0).take(real, 0);
            int res = 0;
            // a one-row polytope of a ReLU net: first on the root's affine form
            if (affine && lines.index.count(p)) {
                const StepTimer timer(&stats, "affine_bab_search_seconds", xi.device_id());
                try {
                    AffineBabOptions ao;
                    ao.batch = o_.affine_bab_batch;
                    ao.steps = o_.affine_bab_steps;
                    ao.bisections = o_.affine_bab_bisections;
                    ao.polyak = o_.affine_bab_polyak;
                    ao.margin = co.margin;
                    ao.search_dtype = o_.affine_bab_search ? sdt : xi.dtype();
                    ao.max_bytes = co.max_bytes;
                    ao.frontier_bytes = co.frontier_bytes;
                    const double now = now_seconds();
                    ao.deadline = now + o_.affine_bab_time_share * (co.deadline - now);
                    // the form at this row's slopes (the chords': one table for all rows)
                    const int64_t at = lines.index.at(p);
                    std::vector<Tensor> slopes;
                    slopes.reserve(lines.slopes.size());
                    for (const Tensor &t : lines.slopes) {
                        slopes.push_back(t.defined() ? t.slice(0, at, at + 1) : t);
                    }
                    if (!lines.table.x.defined() || !slopes.empty()) {
                        lines.table =
                            priv_affine_table(out, net, bounds, xi, ri, slopes, co.max_bytes);
                    }
                    stats["affine_bab_crossing"] = double(lines.table.U);
                    affine = lines.table.applicable;
                    if (affine) {
                        record(p, true);
                        res = priv_affine_bab(lines.table, out, net, bounds, A, b, ao, stats);
                    }
                } catch (const std::exception &error) {
                    // out of memory: the polytope goes to the search below, no more tables
                    if (!priv_is_oom(error)) {
                        std::rethrow_exception(std::current_exception());
                    }
                    lines.table = AffineTable();
                    free_device_cache(xi.device_id());
                    stats["affine_bab_oom"] += 1;
                    affine = false;
                    skipped = true;
                }
                if (res == 1) {
                    stats["affine_bab_verified"] += 1;
                }
            }
            if (res == 0 && !aux_late()) {
                // affine-bab was asked for: why this polytope goes to crown-bab
                if (o_.affine_bab) {
                    const bool tried = affine && lines.index.count(p) > 0;
                    stats[tried     ? "fallback_affine_open"
                          : skipped ? "fallback_affine_oom"
                                    : "fallback_affine_inapplicable"] += 1;
                }
                const StepTimer timer(&stats, "crown_bab_search_seconds", xi.device_id());
                record(p, false);
                res = priv_crown_bab(out, net, bounds, xi, ri, A, b, co, check, stats, search);
            }
            if (res == 2) {
                return "sat";
            }
            if (res == 0 || aux_late()) {
                return "unknown";
            }
            stats["crown_bab_polytopes_verified"] += 1;
        }
    }

    // 3. every box verified
    return "unsat";
}


// The slopes of the affine forms ------------------------------------------------------------------

// NOLINT(length): one chunked pass over the rows, one statement per tensor
bool ConZonotopeBounding::aux_affine_slopes(const ZonoPropagation &out, const ZonoBounds &bounds,
                                            const Tensor &xi, const Tensor &ri,
                                            const std::vector<int64_t> &open,
                                            const CrownBabOptions &co,
                                            std::map<std::string, double> &stats,
                                            AffineSlopes &lines) const {
    // 1. the time spent here goes to the statistics
    const StepTimer timer(&stats, "affine_bab_slopes_seconds", xi.device_id());

    // 2. only ReLU nets have affine forms
    for (const Activation a : net_->activations) {
        if (a != Activation::relu && a != Activation::identity) {
            return false;
        }
    }

    // 3. the open polytopes of exactly one real row, and their rows
    std::vector<int64_t> rows;
    const std::vector<double> real = real_row_.data();

    // 4. the one real row of each open polytope that has exactly one
    for (const int64_t p : open) {
        int64_t count = 0, row = 0;
        for (int64_t k = 0; k < K_; ++k) {
            if (real[std::size_t(p * K_ + k)] > 0) {
                ++count;
                row = p * K_ + k;
            }
        }
        if (count != 1) {
            continue;
        }
        lines.index[p] = int64_t(rows.size());
        rows.push_back(row);
    }

    // 5. no such row, or the chords' slopes only: no optimization
    if (rows.empty() || o_.affine_bab_slopes != "crown") {
        return !rows.empty();
    }

    // 6. the floats of a pass per row: the input's size, plus each layer's width and map's work
    int64_t width = net_->n0;

    // 7. plus each layer's width
    for (const int64_t w : net_->widths) {
        width += w;
    }

    // 8. plus each map's work
    for (const Layer &layer : net_->maps) {
        width += layer.work();
    }

    // 9. the rows per pass the budget holds (8 bytes, 32 copies per float), and the chunks' slopes
    const auto chunk =
        std::size_t(std::max<int64_t>(1, co.max_bytes / std::max<int64_t>(1, 8 * 32 * width)));
    const Tensor Aall = A_.reshape({P_ * K_, A_.shape()[2]}), ball = b_.reshape({P_ * K_});
    std::vector<std::vector<Tensor>> parts(net_->W.size());

    // 10. the slopes chunk by chunk, one pass of CROWN each (out of memory: no affine forms)
    try {
        priv_oom_site("affine_bab_slopes");
        for (std::size_t at = 0; at < rows.size(); at += chunk) {
            const std::size_t to = std::min(rows.size(), at + chunk);
            const std::vector<int64_t> part(rows.begin() + std::ptrdiff_t(at),
                                            rows.begin() + std::ptrdiff_t(to));
            const std::vector<Tensor> got = priv_crown_bab_slopes(
                out, *net_, bounds, xi, ri, Aall.take(part, 0), ball.take(part, 0), co, stats);
            for (std::size_t k = 0; k < got.size(); ++k) {
                if (got[k].defined()) {
                    parts[k].push_back(got[k]);
                }
            }
        }
    } catch (const std::exception &error) {
        // out of memory: no affine forms, the search of every polytope as without them
        if (!priv_is_oom(error)) {
            std::rethrow_exception(std::current_exception());
        }
        free_device_cache(xi.device_id());
        stats["affine_bab_oom"] += 1;
        return false;
    }

    // 11. the slopes of the lines per layer
    lines.slopes.assign(net_->W.size(), Tensor());

    // 12. the chunks' slopes of each layer stacked
    for (std::size_t k = 0; k < parts.size(); ++k) {
        if (!parts[k].empty()) {
            lines.slopes[k] = Tensor::concat(parts[k], 0);
        }
    }

    // 13. the rows have slopes
    return true;
}


// The options of the CROWN search -----------------------------------------------------------------

// NOLINT(length): one assignment per option
CrownBabOptions ConZonotopeBounding::aux_crown_bab_options(const NnProblem &problem) const {
    // 1. the options of crown-bab from verify's: the steps of its ascent and of its root
    CrownBabOptions co;
    co.steps = o_.crown_bab_steps;
    co.root_steps = o_.crown_bab_root_steps;

    // 2. the batch, the witnesses and fsb
    co.batch = o_.crown_bab_batch;
    co.witnesses = o_.crown_bab_witnesses;
    co.fsb = o_.crown_bab_fsb;

    // 3. the steps of the slopes and the multipliers, and the margin that verifies
    co.alpha_step = o_.crown_bab_alpha_step;
    co.beta_step = o_.crown_bab_beta_step;
    co.margin = o_.verified_margin;

    // 4. the memory budgets and the softmax option
    co.max_bytes = o_.crown_bab_memory_budget > 0 ? o_.crown_bab_memory_budget
                                                  : problem.batch_memory_budget / 2;
    co.frontier_bytes = o_.relu_bab_frontier_bytes > 0 ? o_.relu_bab_frontier_bytes
                                                       : problem.batch_memory_budget / 4;
    co.softmax_lse = o_.crown_softmax_lse;

    // 5. the products' planes
    co.product_steps = planes_ ? o_.crown_product_steps : 0;
    co.product_step = o_.crown_product_step;
    co.product_start = o_.crown_product_start;

    // 6. the deadline, and the options
    co.deadline = deadline_;
    return co;
}


// The intervals and the open polytopes ------------------------------------------------------------

std::tuple<Tensor, Tensor, Tensor> ConZonotopeBounding::aux_box(const NnProblem &problem,
                                                                int64_t i) const {
    // 1. the box i as center and radius, with its case
    const Tensor lo = problem.outer_lo.slice(0, i, i + 1), hi = problem.outer_hi.slice(0, i, i + 1);
    const auto [x, r] = priv_center_radius(lo, hi, net_->outward);
    return {x, r, problem.box_case.slice(0, i, i + 1)};
}

std::vector<int64_t> ConZonotopeBounding::aux_open_polytopes(const ZonoPropagation &out,
                                                             const Tensor &excluded) const {
    // 1. the polytopes the root leaves open, and the zonotope's margins
    const std::vector<double> ex = excluded.data();
    const std::vector<double> root = aux_margins(out).max(2).squeeze(0).data();
    std::vector<int64_t> open;

    // 2. the polytopes that some set has open
    for (int64_t p = 0; p < P_; ++p) {
        if (ex[std::size_t(p)] == 0) {
            open.push_back(p);
        }
    }

    // 3. the weakest first: the least root margin
    std::stable_sort(open.begin(), open.end(), [&](int64_t a, int64_t b) {
        return root[std::size_t(a)] < root[std::size_t(b)];
    });

    // 4. the open polytopes
    return open;
}


// The roots of the CROWN search -------------------------------------------------------------------

// NOLINT(length): one chunked pass over the rows, one statement per tensor
std::vector<int64_t> ConZonotopeBounding::aux_crown_bab_roots(
    const ZonoPropagation &out, const ZonoBounds &bounds, const Tensor &xi, const Tensor &ri,
    const std::vector<int64_t> &open, const CrownBabOptions &co, const CrownBabSearch *search,
    std::map<std::string, double> &stats) const {
    // 1. the time spent here goes to the statistics
    const StepTimer timer(&stats, "crown_bab_roots_seconds", xi.device_id());

    // 2. the real rows of the open polytopes, and the polytope of each
    std::vector<int64_t> rows, owner;
    const std::vector<double> real = real_row_.data();

    // 3. collect each open polytope's real rows
    for (const int64_t p : open) {
        for (int64_t k = 0; k < K_; ++k) {
            if (real[std::size_t(p * K_ + k)] > 0) {
                rows.push_back(p * K_ + k);
                owner.push_back(p);
            }
        }
    }

    // 4. the floats of a pass per row: the input's size, plus each layer's width and map's work
    int64_t width = net_->n0;

    // 5. plus each layer's width
    for (const int64_t w : net_->widths) {
        width += w;
    }

    // 6. plus each map's work
    for (const Layer &layer : net_->maps) {
        width += layer.work();
    }

    // 7. the rows per chunk the passes' budget holds, and the rows' lower bounds
    int64_t chunk = std::max<int64_t>(1, co.max_bytes / std::max<int64_t>(1, 8 * 32 * width));
    const Tensor Aall = A_.reshape({P_ * K_, A_.shape()[2]}), ball = b_.reshape({P_ * K_});
    std::vector<double> low;

    // 8. the chunks of rows (out of memory: half the rows, one row: no bound)
    for (std::size_t at = 0; at < rows.size();) {
        const std::size_t to = std::min(rows.size(), at + std::size_t(chunk));
        const std::vector<int64_t> part(rows.begin() + std::ptrdiff_t(at),
                                        rows.begin() + std::ptrdiff_t(to));
        std::vector<double> v;
        try {
            priv_oom_site("crown_bab_roots");
            v = priv_crown_bab_roots(out, *net_, bounds, xi, ri, Aall.take(part, 0),
                                     ball.take(part, 0), co, stats, search)
                    .data();
        } catch (const std::exception &error) {
            // out of memory: half the rows; one row: no bound (its polytope stays open)
            if (!priv_is_oom(error)) {
                std::rethrow_exception(std::current_exception());
            }
            free_device_cache(xi.device_id());
            stats["crown_bab_oom"] += 1;
            if (chunk > 1) {
                chunk /= 2;
                continue;
            }
            v.assign(part.size(), -kInf);
        }
        low.insert(low.end(), v.begin(), v.end());
        at = to;
    }

    // 9. the polytopes that no verified row excludes stay open; the tests' record of the bounds
    priv_record_root(low, open);
    std::vector<int64_t> still;

    // 10. a polytope is done once one of its rows is above the margin
    for (const int64_t p : open) {
        bool done = false;
        for (std::size_t j = 0; j < owner.size(); ++j) {
            done = done || (owner[j] == p && low[j] > o_.verified_margin);
        }
        if (!done) {
            still.push_back(p);
        }
    }

    // 11. the number of polytopes the roots verified
    stats["crown_bab_roots_verified"] += double(open.size() - still.size());
    stats["crown_bab_polytopes_verified"] += double(open.size() - still.size());

    // 12. the polytopes still open
    return still;
}


// The root of the ReLU splits ---------------------------------------------------------------------

// NOLINT(length): the budget search, which fits the net's slots and generators in turn
void ConZonotopeBounding::aux_relu_bab_slots(NnProblem &problem, const Tensor &xi, const Tensor &ri,
                                             std::map<std::string, double> &stats) {
    // 1. the time spent here goes to the statistics
    const StepTimer timer(&stats, "relu_bab_slots_seconds", xi.device_id());

    // 2. the crossing neurons per layer of the first interval's zonotope, by a net
    const auto crossing = [&](const ZonoNet &net) {
        priv_oom_site("relu_bab_crossing");
        const ZonoInput in = net.input_zonotope(xi, ri);
        const ZonoPropagation out =
            net.forward(in.c, in.dr, in.G, xi.zeros_like({1, 0}), nullptr, true);
        std::vector<int64_t> per(net.slots.size(), 0);
        for (const ZonoLayerRecord &rec : out.layers) {
            // another activation keeps the batch's slots (a softmax's bounds stay finite)
            if (net.activations[std::size_t(rec.index)] != Activation::relu) {
                per[std::size_t(rec.index)] = net_->slots[std::size_t(rec.index)];
                continue;
            }
            const Tensor cross =
                rec.l.less(rec.l.zeros_like()).multiply(rec.u.greater(rec.u.zeros_like()));
            per[std::size_t(rec.index)] = int64_t(cross.max(0).sum().item());
        }
        return per;
    };

    // 3. a net of gens generators and per[k] slots in layer k; the elements per factor: the input
    const auto make = [&](double gens, const std::vector<int64_t> &per) {
        return aux_root_net(gens, per);
    };
    int64_t elements = net_->n0, work = 0;

    // 4. plus each layer's width
    for (const int64_t w : net_->widths) {
        elements += w;
    }

    // 5. the work of the largest map
    for (const Layer &layer : net_->maps) {
        work = std::max(work, layer.work());
    }

    // 6. the elements per factor with the largest map's work
    elements += work;

    // 7. the budgets of the root set and of one pass, each within the device's free memory
    const int64_t budget =
        aux_free_share(o_.relu_bab_memory_budget > 0 ? o_.relu_bab_memory_budget
                                                     : problem.batch_memory_budget / 4 * 3);
    const int64_t pass = aux_free_share(problem.batch_memory_budget);
    const auto fits = [&](const ZonoNet &net) { return 8 * 4 * net.q * elements <= budget; };

    // 8. a pass takes twice its record and patches, 8 bytes per factor and element
    const auto passes = [&](const ZonoNet &net) { return 8 * 2 * net.q * elements <= pass; };
    stats["relu_bab_root_elements"] = double(elements);

    // 9. start from the batch net's crossing neurons and generators
    std::vector<int64_t> per = crossing(*net_);
    double gens = std::max(o_.relu_bab_init_gens, double(net_->q0));
    auto net = make(gens, per);

    // 10. whether no budget takes slots or generators
    bool whole = passes(*net);

    // 11. fewer slots per layer (halved) until a pass fits
    while (!passes(*net) && net->q > net->q0) {
        for (int64_t &v : per) {
            v /= 2;
        }
        net = make(gens, per);
    }

    // 12. then fewer input generators until a pass fits
    while (!passes(*net) && net->q0 > net_->q0) {
        gens = std::max(double(net_->q0), std::floor(double(net->q0) / 2));
        net = make(gens, per);
    }

    // 13. the crossing neurons of that net (out of memory: half its generators, then its slots)
    for (;;) {
        try {
            per = crossing(*net);
            break;
        } catch (const std::exception &error) {
            if (!priv_is_oom(error)) {
                std::rethrow_exception(std::current_exception());
            }
            free_device_cache(A_.device_id());
            stats["relu_bab_root_oom"] += 1;
            stats["fallback_root_oom"] += 1;
            if (net->q0 > net_->q0) {
                gens = std::max(double(net_->q0), std::floor(double(net->q0) / 2));
            } else if (net->q > net->q0) {
                for (int64_t &v : per) {
                    v /= 2;
                }
            } else {
                break; // the batch's net: its crossing neurons as counted
            }
            net = make(gens, per);
        }
    }

    // 14. the root's net from them
    net = make(gens, per);
    whole = whole && fits(*net);
    double slots = 0;

    // 15. fewer slots per layer (halved) until the root set fits
    while (!fits(*net) && net->q > net->q0) {
        for (int64_t &v : per) {
            v /= 2;
        }
        net = make(gens, per);
    }

    // 16. then fewer input generators until it fits
    while (!fits(*net) && net->q0 > net_->q0) {
        gens = std::max(double(net_->q0), std::floor(double(net->q0) / 2));
        net = make(gens, per);
    }

    // 17. the slots of the root's net, summed
    for (const int64_t v : per) {
        slots += double(v);
    }

    // 18. the statistics of the root's net
    stats["relu_bab_slots"] = slots;
    stats["relu_bab_init_gens"] = double(net->q0);
    stats["relu_bab_root_budget_mib"] = double(budget) / kMiB;

    // 19. less than asked for: what the budgets left
    if (!whole) {
        stats["fallback_root_budget"] += 1;
    }

    // 20. the root's net is kept if it fits or has more slots than the batch's
    if (fits(*net) || net->q > net_->q) {
        // the root's net, and what aux_shrink_root halves
        root_floor_ = 1; // out of memory any fewer (the rest goes in the interval center)
        root_gens_ = double(net->q0);
        root_per_ = per;
        net_ = std::move(net);
    }

    // 21. the deadline of the net
    net_->deadline = deadline_;
}

std::unique_ptr<ZonoNet> ConZonotopeBounding::aux_root_net(double gens,
                                                           const std::vector<int64_t> &per) const {
    // 1. a net of gens input generators and per[k] slots in layer k
    auto net = std::make_unique<ZonoNet>(aux_new_net(gens, kInf, "length"));
    net->q = net->q0;

    // 2. each layer's slots, at most its crossing neurons
    for (std::size_t k = 0; k < per.size(); ++k) {
        net->slots[k] = std::min(net->slots[k], per[k]);
        net->q += net->slots[k];
    }

    // 3. the net
    return net;
}

// NOLINT(length): the halving of the root's net by its two budgets
bool ConZonotopeBounding::aux_shrink_root() {
    // 1. half the input generators down to the floor, then half the slots; false without either
    if (root_gens_ > root_floor_) {
        root_gens_ = std::max(root_floor_, std::floor(root_gens_ / 2));
    } else {
        bool any = false;
        for (int64_t &v : root_per_) {
            any = any || v > 0;
            v /= 2;
        }
        if (!any) {
            return false;
        }
    }

    // 2. the smaller net keeps the old net's deadline
    const double deadline = net_->deadline;
    net_ = aux_root_net(root_gens_, root_per_);
    net_->deadline = deadline;

    // 3. the generators and slots of the new net in the statistics
    if (stats_) {
        (*stats_)["relu_bab_init_gens"] = double(net_->q0);
        double slots = 0;
        for (const int64_t v : root_per_) {
            slots += double(v);
        }
        (*stats_)["relu_bab_slots"] = slots;
    }

    // 4. the net is smaller
    return true;
}


// CROWN bounds at the root ------------------------------------------------------------------------

// NOLINT(length): the rounds of CROWN's bounds, one statement per tensor
void ConZonotopeBounding::aux_relu_bab_crown(const Tensor &xi, const Tensor &ri, const Tensor &si,
                                             ZonoPropagation &out, ZonoBounds &bounds,
                                             std::map<std::string, double> &stats) const {
    // 1. the time spent here goes to the statistics; the net; the first tally's crossing masks
    const StepTimer timer(&stats, "relu_bab_crown_seconds", xi.device_id());
    const ZonoNet &net = *net_;
    std::vector<Tensor> masks;

    // 2. the statistics before the rounds
    aux_tally(net, out, "before", masks, stats);

    // 3. the zonotope of the intervals, the rows per pass the budget holds
    const ZonoInput in = net.input_zonotope(xi, ri);
    const int64_t chunk = problem_->batch_memory_budget / 8;

    // 4. the slope steps get a share of the time left, after it the rows' plain passes
    const double began = now_seconds();
    const double steps_until = began + o_.relu_bab_crown_time_share * (deadline_ - began);
    planes_ = false;

    // 5. rounds: CROWN's bounds, then the zonotope at their intersection (nn_verification.md)
    for (int64_t r = 0; r < o_.relu_bab_crown_rounds && now_seconds() < deadline_; ++r) {
        const double round = now_seconds();
        bounds = priv_crown_bounds(out, net, xi, ri, o_.relu_bab_crown_iterations,
                                   o_.relu_bab_crown_step, chunk, deadline_, o_.crown_softmax_lse,
                                   &stats, false, 0.0, steps_until, o_.relu_bab_crown_windows);
        // the products' planes where a round is cheap: their operands' bounds and stepped planes
        const double took = now_seconds() - round;
        if (o_.crown_product_steps > 0 &&
            took <= o_.crown_product_max_share * (deadline_ - round)) {
            planes_ = true;
            bounds = priv_crown_bounds(
                out, net, xi, ri, o_.crown_product_iterations, o_.relu_bab_crown_step, chunk,
                deadline_, o_.crown_softmax_lse, &stats, true, o_.crown_product_start, steps_until);
        }
        out = ZonoPropagation(); // the old record freed before the new one (one at a time)
        out = net.forward(in.c, in.dr, in.G, si, nullptr, true, nullptr, &bounds);
    }

    // 6. the statistics after the rounds
    aux_note_planes(net, planes_, o_.crown_product_steps, stats);
    aux_tally(net, out, "after", masks, stats);
}


// The registry ------------------------------------------------------------------------------------

void priv_register_zonotope_alpha() {
    // 1. the bounding "zonotope-alpha": the conzonotope bounding with optimized slopes
    register_bounding("zonotope-alpha", [](const NnVerifyOptions &o) {
        return std::make_unique<ConZonotopeBounding>(o, true);
    });
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
