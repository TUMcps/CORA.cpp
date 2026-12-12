// priv_verify_phase2 - the memory budget, CROWN and the split strategies of the bounding
//
// What the options add to the zonotack loop (docs/nn_verification.md): the memory budget (fewer
// error slots and input generators, the rest in the interval center), the check's CROWN rounds and
// backward bound, zonotope-alpha's optimized slopes (and its registration), the dual certificate,
// the look-ahead neuron split ("fsb"), the ReLU-split branch and bound on a frozen zonotope
// (relu-bab, its root net, the lean root check) and with CROWN's node bound (crown-bab,
// affine-bab). The zonotack loop itself is priv_verify_zonotack.cpp.
//
// See also: priv_verify_zonotack.h, priv_verify_zonotack.cpp, priv_crown_bab.cpp,
//           priv_verify_dual.cpp
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   03-December-2026
// Reviewed:      ---

// CORA.cpp only: Phase 2 of verify's bounding (memory budget, CROWN, slopes, duals, relu-bab)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "global/tensor/device_memory.h"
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
        net_ = std::make_unique<ZonoNet>(problem.net(), o_.num_init_gens, slots, o_.poly_method,
                                         o_.approx_error_order);
    }

    // 3. then fewer input generators, halved (the rest goes into the interval center)
    while (bytes(*net_) > problem.memory_budget && net_->q0 > 1) {
        const int64_t half = net_->q0 / 2;
        gens = double(half);
        net_ = std::make_unique<ZonoNet>(problem.net(), gens, slots, o_.poly_method,
                                         o_.approx_error_order);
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

Tensor ConZonotopeBounding::aux_dual_margins(const ZonoPropagation &out, const Tensor &si) const {
    // 1. the number of sets, and the dual rows of the splits and the ReLU faces
    const int64_t B = out.c.shape()[0];
    const auto [C, d] = priv_dual_rows(out, *net_, si, o_.dual_relu_rows);

    // 2. without dual rows the margins are the zonotope's
    if (!C.defined()) {
        return aux_margins(out);
    }

    // 3. the polytopes' rows a_k y - b_k at the zonotope's center
    Tensor base = out.c.matmul(AT_) - b_.reshape({P_ * K_});

    // 4. less the interval center's radius at its worst, |a_k| dr
    if (out.dr.defined()) {
        base = base - out.dr.matmul(abs_at_);
    }

    // 5. the rows' coefficients w on the generators, and their dual lower bound (priv_dual_lower)
    const Tensor w = out.G.matmul(AT_).permute_dims({0, 2, 1});
    const Tensor dual =
        priv_dual_lower(w, C, d, o_.dual_iterations, o_.dual_step_size, problem_->options().dtype);
    return (base + dual).reshape({B, P_, K_});
}

Tensor ConZonotopeBounding::aux_crown_alpha_excluded(const Tensor &xi, const Tensor &ri,
                                                     const Tensor &ci, const Tensor &si,
                                                     const Tensor &excluded) const {
    // 1. the zonotope of the intervals, its propagation and its margins
    const ZonoInput in = net_->input_zonotope(xi, ri);
    const ZonoPropagation out = net_->forward(in.c, in.dr, in.G, si, nullptr, true);
    const Tensor zono = aux_margins(out);

    // 2. the polytopes the zonotope excludes, and those CROWN's bound with optimized slopes does
    const Tensor ex = excluded.maximum(aux_excluded_lower(zono, ci));
    return ex.maximum(aux_excluded_lower(aux_crown_lower(out, xi, ri, si, zono, ex, true), ci));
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
    const Tensor crown = bound - b_.reshape({P_ * K_}).take(rows, 0);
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
        CORA_FAIL(Error::wrong_value, "verify: given bounds of one set only");
    }

    // 6. the propagation at the start, recorded, and the slopes' start with their Adam moments
    ZonoPropagation out = net.forward(in.c, in.dr, in.G, si, nullptr, true, nullptr, bounds);
    std::vector<Tensor> alpha = priv_alpha_start(out, net, si), m1(alpha.size()), m2(alpha.size());

    // 7. the slopes asked for (one set): the best step's by the weakest open polytope's best row
    const Tensor open0 = 1.0 - excluded_;
    double best_score = -kInf;
    const auto consider = [&]() {
        if (!slopes || out.c.shape()[0] != 1) {
            return;
        }
        const Tensor best_rows = aux_margins(out).max(2);
        const Tensor masked = Tensor::where(open0.greater(open0.zeros_like()), best_rows,
                                            best_rows.full_like({1}, kInf));
        const double score = masked.min().item();
        if (score > best_score) {
            best_score = score;
            *slopes = alpha;
        }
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
        excluded = excluded.maximum(aux_excluded(out, ci));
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

    // 11. several sets: the slopes of the last step
    if (slopes && (best_score == -kInf || in.c.shape()[0] != 1)) {
        *slopes = alpha;
    }

    // 12. the polytopes excluded
    return result;
}


// The branch and bound of ReLU splits on a frozen zonotope ----------------------------------------

// sound: a split only intersects with true facts of its phase (nn_verification.md, relu-bab)

// NOLINT(length): the boxes' search, which holds the verdict and the net across boxes
std::string ConZonotopeBounding::aux_relu_bab(NnProblem &problem,
                                              std::map<std::string, double> &stats) {
    // 1. the boxes of the problem; the verdict is unsat unless a polytope stays open
    const int64_t boxes = problem.outer_lo.shape()[0];
    std::string status = "unsat";

    // 2. each box: its root zonotope, the split order, then each open polytope's branch and bound
    for (int64_t i = 0; i < boxes; ++i) {
        const auto [xi, ri, ci] = aux_box(problem, i);
        const Tensor si = xi.zeros_like({1, 0});
        // 2.a a slot for every crossing neuron's error, as the root's budget allows (a new net_)
        if (i == 0) {
            aux_relu_bab_slots(problem, xi, ri, stats);
        }
        const ZonoNet &net = *net_;
        // 2.b the root once: the zonotope, its ReLU slopes optimized ("zonotope-alpha")
        Tensor excluded;
        ZonoInput in;
        ZonoPropagation out;
        ZonoBounds bounds;
        {
            const StepTimer timer(&stats, "relu_bab_root_seconds", xi.device_id());
            in = net.input_zonotope(xi, ri);
            out = net.forward(in.c, in.dr, in.G, si, nullptr, true);
            // CROWN's bounds of the layers' inputs at the zonotope's (nn_verification.md, relu-bab)
            if (o_.relu_bab_crown_rounds > 0) {
                aux_relu_bab_crown(xi, ri, si, out, bounds, stats);
            }
            const ZonoBounds *given = o_.relu_bab_crown_rounds > 0 ? &bounds : nullptr;
            excluded = aux_excluded(out, ci);
            // CROWN's backward bound of the rows the zonotope left open, as the check's
            if (o_.backward_bound && excluded.min().item() == 0) {
                excluded = aux_excluded_lower(
                    aux_crown_lower(out, xi, ri, si, aux_margins(out), excluded, false), ci);
            }
            if (alpha_ && o_.relu_bab_alpha_iterations > 0 && excluded.min().item() == 0) {
                std::vector<Tensor> alpha;
                excluded = aux_alpha_excluded(xi, ri, ci, si, excluded, &alpha,
                                              o_.relu_bab_alpha_iterations, given);
                out = net.forward(in.c, in.dr, in.G, si, nullptr, true, &alpha, given);
                excluded = excluded.maximum(aux_excluded(out, ci));
            }
        }
        // 2.c the crossing neurons, split in the order of their lines' errors (largest first)
        const PrivSplitTable table = priv_split_table(out, net);
        const std::vector<double> er = table.er.data();
        std::vector<int64_t> order(er.size());
        for (std::size_t j = 0; j < order.size(); ++j) {
            order[j] = int64_t(j);
        }
        std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
            return er[std::size_t(a)] > er[std::size_t(b)];
        });
        stats["relu_bab_crossing"] = std::max(stats["relu_bab_crossing"], double(order.size()));
        stats["relu_bab_slotless"] = std::max(stats["relu_bab_slotless"], double(table.slotless));
        stats["relu_bab_dual_steps"] = double(o_.relu_bab_dual_steps);
        // 2.d every open polytope on its own frontier, the weakest first (one open: unknown)
        const std::vector<int64_t> open = aux_open_polytopes(out, excluded);
        stats["relu_bab_open_polytopes"] += double(open.size());
        for (const int64_t p : open) {
            const int res = aux_relu_bab_polytope(problem, p, out, in, table, order, ci, stats);
            if (res == 2) {
                return "sat";
            }
            if (res == 0 || aux_late()) {
                return "unknown";
            }
        }
    }

    // 3. every box verified
    return status;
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
                if (crown) {
                    aux_relu_bab_crown(xi, ri, si, out, bounds, stats);
                }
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
                    continue;
                }
                if (!crown) {
                    return "unknown";
                }
                crown = false;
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
        // the steps' copy in the search dtype (the bounds that decide stay float64)
        const DType sdt = problem.options().dtype;
        const bool searching = o_.crown_bab_search && sdt != xi.dtype();
        ZonoNet net_s = searching ? priv_zono_net_to(net, sdt, o_.native_conv) : ZonoNet(net);
        const ZonoPropagation out_s = searching ? priv_record_to(out, sdt) : ZonoPropagation();
        const ZonoBounds bounds_s = searching ? priv_bounds_to(bounds, sdt) : ZonoBounds();
        net_s.deadline = net.deadline;
        const CrownBabSearch store{&out_s, &net_s, &bounds_s};
        const CrownBabSearch *search = searching ? &store : nullptr;
        // the roots of all open polytopes' rows at once: one verified row excludes its polytope
        if (open.size() > 1) {
            open = aux_crown_bab_roots(out, bounds, xi, ri, open, co, search, stats);
        }
        // affine-bab: the one-row polytopes' slopes and root bounds at once, in float64 (ReLU nets)
        AffineSlopes lines;
        bool affine = o_.affine_bab && !open.empty();
        if (affine) {
            affine = aux_affine_slopes(out, bounds, xi, ri, open, co, nullptr, stats, lines);
        }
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
                    ao.search = o_.affine_bab_search && sdt != xi.dtype();
                    ao.search_dtype = sdt;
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
                }
                if (res == 1) {
                    stats["affine_bab_verified"] += 1;
                }
            }
            if (res == 0 && !aux_late()) {
                const StepTimer timer(&stats, "crown_bab_search_seconds", xi.device_id());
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
                                            const CrownBabOptions &co, const CrownBabSearch *search,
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
    for (const NeuralNetwork::Layer &layer : net_->maps) {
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
            const std::vector<Tensor> got =
                priv_crown_bab_slopes(out, *net_, bounds, xi, ri, Aall.take(part, 0),
                                      ball.take(part, 0), co, stats, search);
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
    return {(lo + hi) * 0.5, (hi - lo) * 0.5, problem.box_case.slice(0, i, i + 1)};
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
    for (const NeuralNetwork::Layer &layer : net_->maps) {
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

    // 9. the polytopes that no verified row excludes stay open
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
    for (const NeuralNetwork::Layer &layer : net_->maps) {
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

    // 10. fewer slots per layer (halved) until a pass fits
    while (!passes(*net) && net->q > net->q0) {
        for (int64_t &v : per) {
            v /= 2;
        }
        net = make(gens, per);
    }

    // 11. then fewer input generators until a pass fits
    while (!passes(*net) && net->q0 > net_->q0) {
        gens = std::max(double(net_->q0), std::floor(double(net->q0) / 2));
        net = make(gens, per);
    }

    // 12. the crossing neurons of that net (out of memory: half its generators, then its slots)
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

    // 13. the root's net from them
    net = make(gens, per);
    double slots = 0;

    // 14. fewer slots per layer (halved) until the root set fits
    while (!fits(*net) && net->q > net->q0) {
        for (int64_t &v : per) {
            v /= 2;
        }
        net = make(gens, per);
    }

    // 15. then fewer input generators until it fits
    while (!fits(*net) && net->q0 > net_->q0) {
        gens = std::max(double(net_->q0), std::floor(double(net->q0) / 2));
        net = make(gens, per);
    }

    // 16. the slots of the root's net, summed
    for (const int64_t v : per) {
        slots += double(v);
    }

    // 17. the statistics of the root's net
    stats["relu_bab_slots"] = slots;
    stats["relu_bab_init_gens"] = double(net->q0);
    stats["relu_bab_root_budget_mib"] = double(budget) / kMiB;

    // 18. the root's net is kept if it fits or has more slots than the batch's
    if (fits(*net) || net->q > net_->q) {
        // the root's net, and what aux_shrink_root halves
        root_floor_ = 1; // out of memory any fewer (the rest goes in the interval center)
        root_gens_ = double(net->q0);
        root_per_ = per;
        net_ = std::move(net);
    }

    // 19. the deadline of the net
    net_->deadline = std::min(deadline_, problem.deadline);
}

std::unique_ptr<ZonoNet> ConZonotopeBounding::aux_root_net(double gens,
                                                           const std::vector<int64_t> &per) const {
    // 1. a net of gens input generators and per[k] slots in layer k
    auto net = std::make_unique<ZonoNet>(problem_->net(), gens, kInf, o_.poly_method, "length");
    net->q = net->q0;

    // 2. each layer's slots, at most its crossing neurons
    for (std::size_t k = 0; k < per.size(); ++k) {
        net->slots[k] = std::min(net->slots[k], per[k]);
        net->q += net->slots[k];
    }

    // 3. the net
    return net;
}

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
            if (p == 0 || 8 * 2 * p * widest > budget) {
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
            stats["lean_root_margin"] = lower.max(2).min().item();
            if (aux_excluded_lower(lower, ci).min().item() <= 0) {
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

// NOLINT(length): the halving of the root's net by its two budgets
bool ConZonotopeBounding::aux_shrink_root() {
    // 1. nothing to shrink while no root net was fitted
    if (root_gens_ < 0) {
        return false;
    }

    // 2. half the input generators down to the floor, then half the slots; false when none is left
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

    // 3. the smaller net keeps the old net's deadline
    const double deadline = net_->deadline;
    net_ = aux_root_net(root_gens_, root_per_);
    net_->deadline = deadline;

    // 4. the generators and slots of the new net in the statistics
    if (stats_) {
        (*stats_)["relu_bab_init_gens"] = double(net_->q0);
        double slots = 0;
        for (const int64_t v : root_per_) {
            slots += double(v);
        }
        (*stats_)["relu_bab_slots"] = slots;
    }

    // 5. the net is smaller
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

    // 2. the statistics per activation layer: its bounds' widths, a ReLU's crossing neurons
    const auto tally = [&](const ZonoPropagation &p, const std::string &when) {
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
            const double c = cross.sum().item(),
                         w = masks[r++].multiply(rec.u - rec.l).sum().item();
            // the stats of the layer and the sums
            const std::string layer = "relu_bab_crown_layer" + std::to_string(rec.index);
            stats[layer + "_crossing_" + when] = c;
            stats[layer + "_width_" + when] = w;
            count += c;
            width += w;
        }
        stats["relu_bab_crown_crossing_" + when] = count;
        stats["relu_bab_crown_width_" + when] = width;
    };
    tally(out, "before");

    // 3. the zonotope of the intervals, the rows per pass the budget holds, the back-offs
    const ZonoInput in = net.input_zonotope(xi, ri);
    const int64_t chunk = problem_->batch_memory_budget / 8;
    int64_t backoffs = 0;

    // 4. the slope steps get a share of the time left, after it the rows' plain passes
    const double began = now_seconds();
    const double steps_until = began + o_.relu_bab_crown_time_share * (deadline_ - began);
    planes_ = false;

    // 5. rounds: CROWN's bounds, then the zonotope at their intersection (nn_verification.md)
    for (int64_t r = 0; r < o_.relu_bab_crown_rounds && now_seconds() < deadline_; ++r) {
        const double round = now_seconds();
        bounds = priv_crown_bounds(out, net, xi, ri, o_.relu_bab_crown_iterations,
                                   o_.relu_bab_crown_step, chunk, deadline_, o_.crown_softmax_lse,
                                   &backoffs, false, 0.0, steps_until, o_.relu_bab_crown_windows);
        // the products' planes where a round is cheap: their operands' bounds and stepped planes
        const double took = now_seconds() - round;
        if (o_.crown_product_steps > 0 &&
            took <= o_.crown_product_max_share * (deadline_ - round)) {
            planes_ = true;
            bounds =
                priv_crown_bounds(out, net, xi, ri, o_.crown_product_iterations,
                                  o_.relu_bab_crown_step, chunk, deadline_, o_.crown_softmax_lse,
                                  &backoffs, true, o_.crown_product_start, steps_until);
        }
        out = ZonoPropagation(); // the old record freed before the new one (one at a time)
        out = net.forward(in.c, in.dr, in.G, si, nullptr, true, nullptr, &bounds);
    }

    // 6. whether the products' planes were used
    stats["crown_product_planes"] = planes_ ? 1.0 : 0.0;

    // 7. the memory back-offs
    if (backoffs > 0) {
        stats["relu_bab_crown_oom"] += double(backoffs);
    }

    // 8. the statistics after the rounds
    tally(out, "after");
}


// The nodes of the ReLU splits --------------------------------------------------------------------

// NOLINT(length): the branch and bound over one polytope, which holds its frontier across steps
int ConZonotopeBounding::aux_relu_bab_polytope(NnProblem &problem, int64_t p,
                                               const ZonoPropagation &out, const ZonoInput &in,
                                               const PrivSplitTable &table,
                                               const std::vector<int64_t> &order_, const Tensor &ci,
                                               std::map<std::string, double> &stats) {
    // 1. the search's dtype, the numbers of factors and splittable neurons, the input's size
    const DType dtype = problem.options().dtype;
    const int64_t q = net_->q, U = int64_t(order_.size()), n0 = in.c.shape()[1];

    // 2. the polytope's rows a_k y - b_k as base_k + w_k beta, beta in [-1, 1]^q
    const Tensor A = A_.slice(0, p, p + 1).squeeze(0), b = b_.slice(0, p, p + 1).squeeze(0);
    const Tensor real = real_row_.slice(0, p, p + 1).squeeze(0);
    const Tensor w = out.G.squeeze(0).matmul(A.matrix_transpose()).matrix_transpose(); // (K, q)

    // 3. the rows' values at the zonotope's center
    Tensor base = out.c.matmul(A.matrix_transpose()).squeeze(0) - b;

    // 4. less the interval center's radius at its worst
    if (out.dr.defined()) {
        base = base - out.dr.matmul(A.abs().matrix_transpose()).squeeze(0);
    }

    // 5. a padding row decides nothing; the splits' order starts as the table's
    base = Tensor::where(real, base, base.full_like({1}, -kInf)); // a padding row decides nothing
    const Tensor zero_w = w.zeros_like({1, q});
    std::vector<int64_t> order = order_;

    // 6. order "output": the neurons with the largest |w_k| at their slot first
    if (o_.relu_bab_order == "output") {
        const std::vector<double> col = table.col.data(), wa = w.abs().max(0).data();
        std::vector<double> score(col.size(), -1); // no slot: after all, as the error orders
        for (std::size_t j = 0; j < col.size(); ++j) {
            if (col[j] >= 0) {
                score[j] = wa[std::size_t(col[j])];
            }
        }
        std::stable_sort(order.begin(), order.end(), [&](int64_t lhs, int64_t rhs) {
            return score[std::size_t(lhs)] > score[std::size_t(rhs)];
        });
    }

    // 7. the root's bound: the best row's, the weakest open polytope's (below 0: open)
    const double root = (base - w.abs().sum(-1)).max().item();
    stats["relu_bab_root_margin"] =
        std::min(stats.count("relu_bab_root_margin") ? stats["relu_bab_root_margin"] : kInf, root);

    // 8. a node of depth d: its d splits, then the faces of the next min(relu_bab_faces, U - d)
    const auto faces = [&](int64_t d) { return std::min<int64_t>(o_.relu_bab_faces, U - d); };
    const auto subset = [&](int64_t n) {
        const std::vector<int64_t> j(order.begin(), order.begin() + n);
        // the table's rows of the first n neurons of the order
        PrivSplitTable t;
        t.rows = table.rows.take(j, 0);
        t.c = table.c.take(j, 0);
        t.dr = table.dr.take(j, 0);
        t.rows_out = table.rows_out.take(j, 0);
        t.c_out = table.c_out.take(j, 0);
        t.dr_out = table.dr_out.take(j, 0);
        t.l = table.l.take(j, 0);
        t.u = table.u.take(j, 0);
        return t;
    };

    // 9. the nodes' signs (0 for the faces), their dual bound (priv_dual_lower_phases)
    const auto signs = [&](const Tensor &sg, int64_t m) {
        return m == 0 ? sg : Tensor::concat({sg, sg.zeros_like({sg.shape()[0], m})}, 1);
    };
    const auto bound = [&](const PrivSplitTable &sub, const Tensor &sg, int64_t m, const Tensor &l0,
                           Tensor *best, int64_t steps) {
        const StepTimer timer(&stats, "relu_bab_bound_seconds");
        return base.expand_dims(0) + priv_dual_lower_phases(w, sub, signs(sg, m), steps,
                                                            o_.dual_step_size, dtype, l0, best);
    };
    Tensor L;

    // 10. the root: no split, the faces only, more steps; above the margin it is decided
    {
        const int64_t m = faces(0);
        Tensor lows;
        if (m > 0) {
            lows = bound(subset(m), w.zeros_like({1, 0}), m, w.zeros_like({1, K_, 3 * m}), &L,
                         o_.relu_bab_root_steps);
        } else {
            lows = (base - w.abs().sum(-1)).expand_dims(0);
            L = w.zeros_like({1, K_, 0}).to(dtype);
        }
        // decided at the root: no split
        stats["relu_bab_root_faces_margin"] = lows.max(1).min().item();
        if (lows.max(1).min().item() > o_.verified_margin) {
            stats["relu_bab_polytopes_verified"] += 1;
            return 1;
        }
    }

    // 11. the open nodes in parts of one depth, the last part's children first
    struct Part {
        Tensor S, L;
        int64_t d = 0;
    };
    const auto bytes = [&](const Part &x) {
        const int64_t D = x.d + faces(x.d);
        return x.S.shape()[0] * (8 * x.d + 4 * 3 * K_ * D);
    };
    const int64_t cap = o_.relu_bab_frontier_bytes > 0 ? o_.relu_bab_frontier_bytes
                                                       : problem.batch_memory_budget / 4;

    // 12. the largest part, the first part (no split, the root's multipliers) and the bytes held
    const int64_t part_cap = std::max<int64_t>(1, cap / 16);
    std::vector<Part> parts{{w.zeros_like({1, 0}), L, 0}};
    int64_t held = bytes(parts.back());

    // 13. the parts: split the next neuron of the last part, bound the children, keep the open ones
    while (!parts.empty()) {
        if (aux_late()) {
            return 0;
        }
        const Part x = parts.back();
        parts.pop_back();
        held -= bytes(x);
        const int64_t d = x.d;
        if (d >= U) {
            return 0; // every crossing neuron split, still open: the lines cannot decide
        }
        // the children split neuron order[d]: s = +1: inactive, z <= 0; -1: active, z >= 0
        const int64_t m0 = faces(d), m1 = faces(d + 1), D1 = d + 1 + m1;
        const PrivSplitTable sub = subset(D1);
        const int64_t F = x.S.shape()[0];
        const Tensor plus = x.S.ones_like({F, 1});
        const Tensor S2 = Tensor::concat(
            {Tensor::concat({x.S, plus}, 1), Tensor::concat({x.S, plus.negative()}, 1)}, 0);
        // the parents' multipliers: the splits', 0 for the new split, the faces left, 0 for a new
        const Tensor z1 = x.L.zeros_like({F, K_, 1});
        const int64_t D0 = d + m0;
        std::vector<Tensor> blocks;
        for (int64_t k = 0; k < 3; ++k) {
            blocks.push_back(x.L.slice(2, k * D0, k * D0 + d));
            blocks.push_back(z1);
            if (m0 > 1) {
                blocks.push_back(x.L.slice(2, k * D0 + d + 1, (k + 1) * D0));
            }
            const int64_t fresh = m1 - std::max<int64_t>(m0 - 1, 0);
            if (fresh > 0) {
                blocks.push_back(x.L.zeros_like({F, K_, fresh}));
            }
        }
        const Tensor L1 = Tensor::concat(blocks, 2);
        const Tensor L2 = Tensor::concat({L1, L1}, 0);
        // the children in chunks of a quarter of the batch's memory (the root holds the rest)
        const int64_t per_node = 8 * (4 * K_ * q + 30 * K_ * D1 + 2 * q);
        const int64_t chunk =
            std::max<int64_t>(1, problem.batch_memory_budget / 4 / std::max<int64_t>(1, per_node));
        std::vector<Tensor> keep_s, keep_l, keep_low;
        for (int64_t at = 0; at < 2 * F; at += chunk) {
            if (aux_late()) {
                return 0;
            }
            // one chunk of the children: their bounds from their parents' multipliers
            const int64_t to = std::min(2 * F, at + chunk);
            const Tensor s = S2.slice(0, at, to), l0 = L2.slice(0, at, to);
            Tensor best;
            const Tensor low = bound(sub, s, m1, l0, &best, o_.relu_bab_dual_steps);
            // verified: some row's float64 bound above the margin
            const Tensor margin = low.max(1); // (N)
            const Tensor done = margin.greater(margin.full_like({1}, o_.verified_margin));
            std::vector<int64_t> kept = priv_where(1.0 - done);
            stats["relu_bab_nodes"] += double(to - at);
            stats["relu_bab_verified_nodes"] += double((to - at) - int64_t(kept.size()));
            if (kept.empty()) {
                continue;
            }
            // infeasible (Farkas over the interval) among the rest: min_beta mu^T (C beta - d) > 0
            std::vector<int64_t> open = kept;
            if (o_.relu_bab_farkas_steps > 0) {
                const Tensor farkas =
                    priv_dual_lower_phases(zero_w, sub, signs(s.take(kept, 0), m1),
                                           o_.relu_bab_farkas_steps, o_.dual_step_size, dtype)
                        .squeeze(1);
                const Tensor empty = farkas.greater(farkas.full_like({1}, o_.verified_margin));
                open = priv_where(1.0 - empty);
                stats["relu_bab_infeasible_nodes"] += double(kept.size() - open.size());
                for (int64_t &v : open) {
                    v = kept[std::size_t(v)];
                }
            }
            if (open.empty()) {
                continue;
            }
            // the open children stay, with their multipliers and bounds
            keep_s.push_back(s.take(open, 0));
            keep_l.push_back(best.take(open, 0));
            keep_low.push_back(low.take(open, 0));
        }
        stats["relu_bab_depth"] = std::max(stats["relu_bab_depth"], double(d + 1));
        if (keep_s.empty()) {
            continue;
        }
        const Tensor S = Tensor::concat(keep_s, 0), Lk = Tensor::concat(keep_l, 0);
        const Tensor lows = Tensor::concat(keep_low, 0);
        stats["relu_bab_open_margin"] = lows.max(1).min().item(); // the weakest open node's
        // witnesses: the factors minimizing the row nearest to deciding, at the weakest nodes
        if (o_.relu_bab_witnesses > 0) {
            const StepTimer timer(&stats, "relu_bab_witness_seconds");
            const int64_t M = std::min<int64_t>(o_.relu_bab_witnesses, S.shape()[0]);
            const Tensor pick = lows.max(1).negative().topk(M, 0).second;
            const Tensor sp = S.take(pick, 0), lp = Lk.take(pick.to(Lk.dtype()), 0);
            // the Lagrangian's minimizer for the row k* nearest to deciding (all rows must hold)
            const Tensor hot = priv_onehot(lows.take(pick, 0).argmax(1, true), K_).squeeze(1);
            Tensor mins;
            priv_dual_lower_phases(w, sub, signs(sp, m1), 0, o_.dual_step_size, dtype, lp, nullptr,
                                   &mins);
            const Tensor beta = mins.multiply(hot.expand_dims(-1)).sum(1); // (M, q)
            const int64_t q0 = in.G.shape()[1];
            const Tensor xs = in.c + beta.slice(1, 0, q0).matmul(in.G.squeeze(0));
            if (priv_check_points(problem, xs.reshape({M, n0}), ci.broadcast_to({M}), *found_)) {
                return 2;
            }
        }
        // the children as parts of at most part_cap bytes, all the parts at most cap
        const Part all{S, Lk, d + 1};
        const int64_t n = S.shape()[0], part_bytes = bytes(all);
        const int64_t pieces = std::max<int64_t>(1, (part_bytes + part_cap - 1) / part_cap);
        const int64_t size = (n + pieces - 1) / pieces;
        for (int64_t at = 0; at < n; at += size) {
            const int64_t to = std::min(n, at + size);
            parts.push_back({S.slice(0, at, to), Lk.slice(0, at, to), d + 1});
            held += bytes(parts.back());
        }
        double nodes = 0;
        for (const Part &y : parts) {
            nodes += double(y.S.shape()[0]);
        }
        stats["relu_bab_frontier_peak"] = std::max(stats["relu_bab_frontier_peak"], nodes);
        if (held > cap) {
            stats["relu_bab_frontier_cut"] = 1;
            return 0;
        }
    }

    // 14. no node is left open: the polytope is verified
    stats["relu_bab_polytopes_verified"] += 1;
    return 1;
}


// The lookahead of the neuron splits -------------------------------------------------------------

// NOLINT(length): the children's bounds, one statement per tensor
Tensor ConZonotopeBounding::aux_look_ahead(const Tensor &xi, const Tensor &ri, const Tensor &ci,
                                           const Tensor &si, const Artifacts &art,
                                           const Tensor &score, int64_t k) const {
    // 1. the numbers of sets, columns and candidates, and the best columns of the score
    const int64_t B = xi.shape()[0], cols = score.shape()[1];
    const int64_t C = std::min(std::max(k, o_.look_ahead_candidates), cols);
    const Tensor cand = score.topk(C, 1).second;

    // 2. the neuron id of every column of the score (0 for the padding columns)
    std::vector<Tensor> id_cols;
    id_cols.reserve(art.out.layers.size() + 1);

    // 3. the ids of each activation layer's neurons
    for (const ZonoLayerRecord &rec : art.out.layers) {
        id_cols.push_back(rec.l.arange_like(rec.l.shape()[1]) + double(rec.first_id));
    }

    // 4. the padding columns' ids (0), and the candidates' ids
    id_cols.push_back(xi.zeros_like({k}));
    const Tensor all_ids = Tensor::concat(id_cols, 0).reshape({1, cols}).broadcast_to({B, cols});
    const Tensor ids = all_ids.take_along_axis(cand, 1);

    // 5. each candidate's two children: at least 0 (-id) and at most 0 (+id) (FSB)
    const Tensor sides = Tensor::concat({ids.negative(), ids}, 1).reshape({B * 2 * C, 1});
    std::vector<int64_t> each;

    // 6. each set's rows for its 2 C children
    for (int64_t i = 0; i < B; ++i) {
        for (int64_t j = 0; j < 2 * C; ++j) {
            each.push_back(i);
        }
    }

    // 7. the children's record: only the layers' bounds, repeated per child
    ZonoPropagation light;

    // 8. each layer's bounds taken per child
    for (const ZonoLayerRecord &rec : art.out.layers) {
        ZonoLayerRecord r;
        r.index = rec.index;
        r.first_id = rec.first_id;
        r.l = rec.l.take(each, 0);
        r.u = rec.u.take(each, 0);
        light.layers.push_back(r);
    }

    // 9. the children's splits, and their lower bounds by CROWN's backward pass
    const Tensor child_splits = Tensor::concat({si.take(each, 0), sides}, 1);
    const Tensor lower = (priv_backward_lower(light, *net_, child_splits, xi.take(each, 0),
                                              ri.take(each, 0), AT_.matrix_transpose()) -
                          b_.reshape({P_ * K_}))
                             .reshape({B, 2 * C, P_, K_});

    // 10. a child's objective: the worst polytope of the case, by the polytope's best row
    const Tensor other = ci.expand_dims(1).not_equal(poly_case_.expand_dims(0)).expand_dims(1);
    const Tensor best = Tensor::where(other, lower.full_like({1}, kInf), lower.max(3));
    const Tensor child = best.min(2);

    // 11. a pair of children is worth the smaller; padding and filtered columns never win
    Tensor value = child.slice(1, 0, C).minimum(child.slice(1, C, 2 * C));
    const Tensor allowed =
        score.take_along_axis(cand, 1).isfinite().multiply(ids.not_equal(ids.zeros_like()));
    value = Tensor::where(allowed, value, value.full_like({1}, -kInf));

    // 12. the k candidates of the largest value
    const Tensor order = value.argsort(1, true).slice(1, 0, k);
    return cand.take_along_axis(order, 1);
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
