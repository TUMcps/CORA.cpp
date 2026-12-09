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

void ConZonotopeBounding::aux_fit_memory(const NnProblem &problem, int64_t elements) {
    // the slot budget: fewer error slots per layer until one set fits (docs/nn_verification.md)
    double slots = o_.num_approx_err;
    const auto bytes = [&](const ZonoNet &net) { return 8 * 4 * net.q * elements; };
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
    // then fewer input generators, the rest of the input interval in the interval center too
    double gens = o_.num_init_gens;
    while (bytes(*net_) > problem.memory_budget && net_->q0 > 1) {
        const int64_t half = net_->q0 / 2;
        gens = double(half);
        net_ = std::make_unique<ZonoNet>(problem.net(), gens, slots, o_.poly_method,
                                         o_.approx_error_order);
    }
    if (slots != o_.num_approx_err) {
        slot_budget_ = slots;
    }
    if (gens != o_.num_init_gens) {
        init_gen_budget_ = gens;
    }
}

int64_t ConZonotopeBounding::aux_free_share(int64_t budget) const {
    // on the CPU (free < 0) the budget itself
    const int64_t free = device_memory(A_.device_id()).free;
    return free < 0 ? budget : std::min(budget, int64_t(double(free) * 0.9));
}

StepTimer::StepTimer(std::map<std::string, double> *stats, const char *name, Device device)
    : stats_(stats), name_(name), started_(now_seconds()), device_(device), peak_(true) {}


// The bounds of the check -------------------------------------------------------------------------

void ConZonotopeBounding::aux_backward_lower(const ZonoPropagation &out, const Tensor &xi,
                                             const Tensor &ri, const Tensor &ci, const Tensor &si,
                                             Tensor &lower) {
    // CROWN's backward bound where it is better, on the rows the zonotope left open
    lower = aux_crown_lower(out, xi, ri, si, lower, aux_excluded_lower(lower, ci), false);
}

void ConZonotopeBounding::aux_check_crown(const ZonoInput &in, const Tensor &xi, const Tensor &ri,
                                          const Tensor &si, ZonoPropagation &out) {
    // CROWN's bounds of the layers' inputs, the zonotope's lines at the intersection
    const ZonoNet &net = *net_;
    for (int64_t r = 0; r < o_.check_crown_rounds && !aux_late(); ++r) {
        const StepTimer crown_timer(stats_, "check_crown_seconds");
        const ZonoBounds bounds =
            priv_crown_bounds(out, net, xi, ri, o_.check_crown_iterations, o_.relu_bab_crown_step,
                              problem_->batch_memory_budget / 8, deadline_, o_.crown_softmax_lse);
        out = net.forward(in.c, in.dr, in.G, si, nullptr, true, nullptr, &bounds);
    }
}

void ConZonotopeBounding::aux_optimize(const Tensor &xi, const Tensor &ri, const Tensor &ci,
                                       const Tensor &si, const Tensor &gap, Tensor &excluded,
                                       std::vector<int64_t> &open) {
    const ZonoNet &net = *net_;
    // 1b. the open sets again with optimized ReLU slopes ("zonotope-alpha")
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
    // 1c. the dual certificate on the open sets near enough
    if (o_.dual_certificate) {
        const std::vector<int64_t> near = aux_near(open, gap);
        if (!near.empty()) {
            // the propagation of these sets, recorded, and their rows' dual bounds
            const StepTimer timer(stats_, "dual_seconds");
            const Tensor cn = ci.take(near, 0), sn = si.take(near, 0);
            const ZonoInput in = net.input_zonotope(xi.take(near, 0), ri.take(near, 0));
            const ZonoPropagation out = net.forward(in.c, in.dr, in.G, sn, nullptr, true);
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
    const int64_t B = out.c.shape()[0];
    const auto [C, d] = priv_dual_rows(out, *net_, si, o_.dual_relu_rows);
    if (!C.defined()) {
        return aux_margins(out);
    }
    // the rows' centers and radii of the interval center, and their generator coefficients w
    Tensor base = out.c.matmul(AT_) - b_.reshape({P_ * K_});
    if (out.dr.defined()) {
        base = base - out.dr.matmul(abs_at_);
    }
    const Tensor w = out.G.matmul(AT_).permute_dims({0, 2, 1});
    const Tensor dual =
        priv_dual_lower(w, C, d, o_.dual_iterations, o_.dual_step_size, problem_->options().dtype);
    return (base + dual).reshape({B, P_, K_});
}

Tensor ConZonotopeBounding::aux_crown_alpha_excluded(const Tensor &xi, const Tensor &ri,
                                                     const Tensor &ci, const Tensor &si,
                                                     const Tensor &excluded) const {
    // CROWN's bound with the lower ReLU slopes optimized per row, over the zonotope's bounds
    const ZonoInput in = net_->input_zonotope(xi, ri);
    const ZonoPropagation out = net_->forward(in.c, in.dr, in.G, si, nullptr, true);
    const Tensor zono = aux_margins(out);
    const Tensor ex = excluded.maximum(aux_excluded_lower(zono, ci));
    return ex.maximum(aux_excluded_lower(aux_crown_lower(out, xi, ri, si, zono, ex, true), ci));
}

std::vector<int64_t> ConZonotopeBounding::aux_open_rows(const Tensor &excluded) const {
    // the real rows (P K) of the polytopes that some set has open
    const std::vector<double> open = (1.0 - excluded).max(0).data(), real = real_row_.data();
    std::vector<int64_t> rows;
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
    return rows;
}

Tensor ConZonotopeBounding::aux_crown_lower(const ZonoPropagation &out, const Tensor &xi,
                                            const Tensor &ri, const Tensor &si, const Tensor &lower,
                                            const Tensor &excluded, bool alpha) const {
    // CROWN's bound (alpha: optimized slopes) of the open polytopes' rows only, each row on its own
    const std::vector<int64_t> rows = aux_open_rows(excluded);
    if (rows.empty()) {
        return lower;
    }
    const int64_t B = xi.shape()[0];
    const Tensor R = AT_.matrix_transpose().take(rows, 0);
    ZonoBackward soft; // the default pass, a softmax above by its log-sum-exp if asked
    soft.softmax_lse = o_.crown_softmax_lse;
    const Tensor bound = alpha ? priv_backward_alpha(out, *net_, si, xi, ri, R, o_.alpha_iterations,
                                                     o_.alpha_step_size, deadline_)
                               : priv_backward_lower(out, *net_, si, xi, ri, R, nullptr, &soft);
    const Tensor crown = bound - b_.reshape({P_ * K_}).take(rows, 0);
    // the better of the two on those rows, the others as they are
    const Tensor flat = lower.reshape({B, P_ * K_}).matrix_transpose();
    const Tensor better = flat.take(rows, 0).maximum(crown.matrix_transpose());
    return priv_put_rows(flat, rows, better).matrix_transpose().reshape({B, P_, K_});
}

std::vector<int64_t> ConZonotopeBounding::aux_near(const std::vector<int64_t> &open,
                                                   const Tensor &gap) const {
    // the open sets whose gap is at most optimize_gap (all without a gap)
    if (!gap.defined()) {
        return open;
    }
    const std::vector<double> g = gap.data();
    std::vector<int64_t> near;
    for (const int64_t i : open) {
        if (g[std::size_t(i)] <= o_.optimize_gap) {
            near.push_back(i);
        }
    }
    return near;
}

Tensor ConZonotopeBounding::aux_gap(const ZonoPropagation &out, const Tensor &lower,
                                    const Tensor &excluded) const {
    // a row's gap: how far its lower bound is below 0, a share of the row's width (B, P, K)
    const int64_t B = out.c.shape()[0];
    Tensor radius = out.G.matmul(AT_).abs().sum(1);
    if (out.dr.defined()) {
        radius = radius + out.dr.matmul(abs_at_);
    }
    const Tensor share =
        lower.negative().divide(radius.reshape({B, P_, K_}).maximum(numerics::kTiny) * 2.0);
    // per open polytope its best row's, per set the largest of them
    const Tensor best = share.min(2);
    return Tensor::where(excluded.greater(excluded.zeros_like()), best.full_like({1}, -kInf), best)
        .max(1);
}


// The optimized slopes ----------------------------------------------------------------------------

Tensor ConZonotopeBounding::aux_alpha_excluded(const Tensor &xi_, const Tensor &ri_,
                                               const Tensor &ci_, const Tensor &si_,
                                               const Tensor &excluded_, std::vector<Tensor> *slopes,
                                               int64_t steps, const ZonoBounds *bounds) const {
    const ZonoNet &net = *net_;
    const Tensor A = A_.reshape({P_ * K_, A_.shape()[2]}), abs_a = A.abs();
    // the open sets; a set leaves the loop once every polytope of its case is excluded
    Tensor ci = ci_, si = si_, excluded = excluded_;
    std::vector<int64_t> rows(static_cast<std::size_t>(xi_.shape()[0]));
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] = int64_t(i);
    }
    Tensor result = excluded_;
    ZonoInput in = net.input_zonotope(xi_, ri_);
    // given bounds: one set (relu-bab's root), never dropped while it is open
    if (bounds && xi_.shape()[0] != 1) {
        CORA_FAIL(Error::wrong_value, "verify: given bounds of one set only");
    }
    ZonoPropagation out = net.forward(in.c, in.dr, in.G, si, nullptr, true, nullptr, bounds);
    std::vector<Tensor> alpha = priv_alpha_start(out, net, si), m1(alpha.size()), m2(alpha.size());
    // the slopes asked for (one set): the best step's, by the weakest open polytope's best row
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
    consider();
    // the steps stop after alpha_patience of them without a newly excluded polytope
    double count = excluded.sum().item();
    int64_t gained = 0;
    // steps >= 0: that many, without patience
    const int64_t iterations = steps >= 0 ? steps : o_.alpha_iterations;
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
    // the slopes of the best step (several sets: the last step's)
    if (slopes && (best_score == -kInf || in.c.shape()[0] != 1)) {
        *slopes = alpha;
    }
    return result;
}


// The branch and bound of ReLU splits on a frozen zonotope ----------------------------------------

// sound: a split only intersects with true facts of its phase (nn_verification.md, relu-bab)

std::string ConZonotopeBounding::aux_relu_bab(NnProblem &problem,
                                              std::map<std::string, double> &stats) {
    const int64_t boxes = problem.outer_lo.shape()[0];
    std::string status = "unsat";
    for (int64_t i = 0; i < boxes; ++i) {
        const auto [xi, ri, ci] = aux_box(problem, i);
        const Tensor si = xi.zeros_like({1, 0});
        // 0. a slot for every crossing neuron's error, as the root's budget allows (a new net_)
        if (i == 0) {
            aux_relu_bab_slots(problem, xi, ri, stats);
        }
        const ZonoNet &net = *net_;
        // 1. the root once: the zonotope, its ReLU slopes optimized ("zonotope-alpha")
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
        // 2. the crossing neurons, split in the order of their lines' errors (largest first)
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
        // 3. every open polytope on its own frontier, the weakest first (one open: unknown)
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
    return status;
}


// The branch and bound of ReLU splits with the CROWN node bound -----------------------------------

// sound: each node's bound is weak duality over its inputs (nn_verification.md, crown-bab)

std::string ConZonotopeBounding::aux_crown_bab(NnProblem &problem,
                                               std::map<std::string, double> &stats) {
    const int64_t boxes = problem.outer_lo.shape()[0];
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
    return "unsat";
}


// The slopes of the affine forms ------------------------------------------------------------------

bool ConZonotopeBounding::aux_affine_slopes(const ZonoPropagation &out, const ZonoBounds &bounds,
                                            const Tensor &xi, const Tensor &ri,
                                            const std::vector<int64_t> &open,
                                            const CrownBabOptions &co, const CrownBabSearch *search,
                                            std::map<std::string, double> &stats,
                                            AffineSlopes &lines) const {
    const StepTimer timer(&stats, "affine_bab_slopes_seconds", xi.device_id());
    // ReLU layers only
    for (const Activation a : net_->activations) {
        if (a != Activation::relu && a != Activation::identity) {
            return false;
        }
    }
    // the open polytopes of one real row
    std::vector<int64_t> rows;
    const std::vector<double> real = real_row_.data();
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
    if (rows.empty() || o_.affine_bab_slopes != "crown") {
        return !rows.empty();
    }
    // the rows' optimized slopes at the root, in chunks of the passes' budget
    int64_t width = net_->n0;
    for (const int64_t w : net_->widths) {
        width += w;
    }
    for (const NeuralNetwork::Layer &layer : net_->maps) {
        width += layer.work();
    }
    const auto chunk =
        std::size_t(std::max<int64_t>(1, co.max_bytes / std::max<int64_t>(1, 8 * 32 * width)));
    const Tensor Aall = A_.reshape({P_ * K_, A_.shape()[2]}), ball = b_.reshape({P_ * K_});
    std::vector<std::vector<Tensor>> parts(net_->W.size());
    // the slopes chunk by chunk, one pass each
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
    lines.slopes.assign(net_->W.size(), Tensor());
    for (std::size_t k = 0; k < parts.size(); ++k) {
        if (!parts[k].empty()) {
            lines.slopes[k] = Tensor::concat(parts[k], 0);
        }
    }
    return true;
}


// The options of the CROWN search -----------------------------------------------------------------

CrownBabOptions ConZonotopeBounding::aux_crown_bab_options(const NnProblem &problem) const {
    CrownBabOptions co;
    co.steps = o_.crown_bab_steps;
    co.root_steps = o_.crown_bab_root_steps;
    co.batch = o_.crown_bab_batch;
    co.witnesses = o_.crown_bab_witnesses;
    co.fsb = o_.crown_bab_fsb;
    co.alpha_step = o_.crown_bab_alpha_step;
    co.beta_step = o_.crown_bab_beta_step;
    co.margin = o_.verified_margin;
    // the budgets: half the batch's for the passes, a quarter for the open nodes
    co.max_bytes = o_.crown_bab_memory_budget > 0 ? o_.crown_bab_memory_budget
                                                  : problem.batch_memory_budget / 2;
    co.frontier_bytes = o_.relu_bab_frontier_bytes > 0 ? o_.relu_bab_frontier_bytes
                                                       : problem.batch_memory_budget / 4;
    co.softmax_lse = o_.crown_softmax_lse;
    co.product_steps = planes_ ? o_.crown_product_steps : 0;
    co.product_step = o_.crown_product_step;
    co.product_start = o_.crown_product_start;
    co.deadline = deadline_;
    return co;
}


// The intervals and the open polytopes ------------------------------------------------------------

std::tuple<Tensor, Tensor, Tensor> ConZonotopeBounding::aux_box(const NnProblem &problem,
                                                                int64_t i) const {
    // the interval's center and radius, its case
    const Tensor lo = problem.outer_lo.slice(0, i, i + 1), hi = problem.outer_hi.slice(0, i, i + 1);
    return {(lo + hi) * 0.5, (hi - lo) * 0.5, problem.box_case.slice(0, i, i + 1)};
}

std::vector<int64_t> ConZonotopeBounding::aux_open_polytopes(const ZonoPropagation &out,
                                                             const Tensor &excluded) const {
    // the polytopes the root leaves open, the weakest by the zonotope's margin first
    const std::vector<double> ex = excluded.data();
    const std::vector<double> root = aux_margins(out).max(2).squeeze(0).data();
    std::vector<int64_t> open;
    for (int64_t p = 0; p < P_; ++p) {
        if (ex[std::size_t(p)] == 0) {
            open.push_back(p);
        }
    }
    std::stable_sort(open.begin(), open.end(), [&](int64_t a, int64_t b) {
        return root[std::size_t(a)] < root[std::size_t(b)];
    });
    return open;
}


// The roots of the CROWN search -------------------------------------------------------------------

std::vector<int64_t> ConZonotopeBounding::aux_crown_bab_roots(
    const ZonoPropagation &out, const ZonoBounds &bounds, const Tensor &xi, const Tensor &ri,
    const std::vector<int64_t> &open, const CrownBabOptions &co, const CrownBabSearch *search,
    std::map<std::string, double> &stats) const {
    const StepTimer timer(&stats, "crown_bab_roots_seconds", xi.device_id());
    // the open polytopes' real rows and their polytopes
    std::vector<int64_t> rows, owner;
    const std::vector<double> real = real_row_.data();
    for (const int64_t p : open) {
        for (int64_t k = 0; k < K_; ++k) {
            if (real[std::size_t(p * K_ + k)] > 0) {
                rows.push_back(p * K_ + k);
                owner.push_back(p);
            }
        }
    }
    // in chunks of the passes' budget: per row Lambda and its lines on every layer
    int64_t width = net_->n0;
    for (const int64_t w : net_->widths) {
        width += w;
    }
    for (const NeuralNetwork::Layer &layer : net_->maps) {
        width += layer.work();
    }
    int64_t chunk = std::max<int64_t>(1, co.max_bytes / std::max<int64_t>(1, 8 * 32 * width));
    const Tensor Aall = A_.reshape({P_ * K_, A_.shape()[2]}), ball = b_.reshape({P_ * K_});
    std::vector<double> low;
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
    // the polytopes none of whose rows is verified stay open
    std::vector<int64_t> still;
    for (const int64_t p : open) {
        bool done = false;
        for (std::size_t j = 0; j < owner.size(); ++j) {
            done = done || (owner[j] == p && low[j] > o_.verified_margin);
        }
        if (!done) {
            still.push_back(p);
        }
    }
    stats["crown_bab_roots_verified"] += double(open.size() - still.size());
    stats["crown_bab_polytopes_verified"] += double(open.size() - still.size());
    return still;
}


// The root of the ReLU splits ---------------------------------------------------------------------

void ConZonotopeBounding::aux_relu_bab_slots(NnProblem &problem, const Tensor &xi, const Tensor &ri,
                                             std::map<std::string, double> &stats) {
    const StepTimer timer(&stats, "relu_bab_slots_seconds", xi.device_id());
    // the crossing neurons per layer of the first interval's zonotope by a net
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
    // a net of gens input generators and per[k] slots in layer k (the largest errors: the crossing)
    const auto make = [&](double gens, const std::vector<int64_t> &per) {
        return aux_root_net(gens, per);
    };
    int64_t elements = net_->n0, work = 0;
    for (const int64_t w : net_->widths) {
        elements += w;
    }
    for (const NeuralNetwork::Layer &layer : net_->maps) {
        work = std::max(work, layer.work());
    }
    elements += work;
    // the budgets of the root set and of one pass, each at most what the device has free now
    const int64_t budget =
        aux_free_share(o_.relu_bab_memory_budget > 0 ? o_.relu_bab_memory_budget
                                                     : problem.batch_memory_budget / 4 * 3);
    const int64_t pass = aux_free_share(problem.batch_memory_budget);
    const auto fits = [&](const ZonoNet &net) { return 8 * 4 * net.q * elements <= budget; };
    // a pass: twice its record and patches, 8 bytes per generator and element (measured 1 to 1.7)
    const auto passes = [&](const ZonoNet &net) { return 8 * 2 * net.q * elements <= pass; };
    stats["relu_bab_root_elements"] = double(elements);
    // the batch net's crossing neurons, then fewer slots for them, then fewer input generators
    std::vector<int64_t> per = crossing(*net_);
    double gens = std::max(o_.relu_bab_init_gens, double(net_->q0));
    auto net = make(gens, per);
    while (!passes(*net) && net->q > net->q0) {
        for (int64_t &v : per) {
            v /= 2;
        }
        net = make(gens, per);
    }
    while (!passes(*net) && net->q0 > net_->q0) {
        gens = std::max(double(net_->q0), std::floor(double(net->q0) / 2));
        net = make(gens, per);
    }
    // the crossing neurons of that net; out of memory: half its input generators, then its slots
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
    net = make(gens, per);
    // fewer slots first (halved per layer), then fewer input generators, down to the batch's net
    while (!fits(*net) && net->q > net->q0) {
        for (int64_t &v : per) {
            v /= 2;
        }
        net = make(gens, per);
    }
    while (!fits(*net) && net->q0 > net_->q0) {
        gens = std::max(double(net_->q0), std::floor(double(net->q0) / 2));
        net = make(gens, per);
    }
    double slots = 0;
    for (const int64_t v : per) {
        slots += double(v);
    }
    stats["relu_bab_slots"] = slots;
    stats["relu_bab_init_gens"] = double(net->q0);
    stats["relu_bab_root_budget_mib"] = double(budget) / kMiB;
    if (fits(*net) || net->q > net_->q) {
        // the root's net, and what aux_shrink_root halves
        root_floor_ = 1; // out of memory any fewer (the rest goes in the interval center)
        root_gens_ = double(net->q0);
        root_per_ = per;
        net_ = std::move(net);
    }
    net_->deadline = std::min(deadline_, problem.deadline);
}

std::unique_ptr<ZonoNet> ConZonotopeBounding::aux_root_net(double gens,
                                                           const std::vector<int64_t> &per) const {
    // gens input generators and per[k] slots in layer k (the largest errors: the crossing)
    auto net = std::make_unique<ZonoNet>(problem_->net(), gens, kInf, o_.poly_method, "length");
    net->q = net->q0;
    for (std::size_t k = 0; k < per.size(); ++k) {
        net->slots[k] = std::min(net->slots[k], per[k]);
        net->q += net->slots[k];
    }
    return net;
}

bool ConZonotopeBounding::aux_lean_root(const NnProblem &problem,
                                        std::map<std::string, double> &stats) const {
    const StepTimer timer(&stats, "lean_root_seconds", problem.outer_lo.device_id());
    const int64_t boxes = problem.outer_lo.shape()[0];
    const int64_t budget = aux_free_share(problem.batch_memory_budget / 4);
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
    stats["lean_root_verified"] = 1;
    return true;
}

bool ConZonotopeBounding::aux_shrink_root() {
    // half the input generators (down to one), then half the slots; none left: false
    if (root_gens_ < 0) {
        return false;
    }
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
    // the smaller net, its deadline and its counts
    const double deadline = net_->deadline;
    net_ = aux_root_net(root_gens_, root_per_);
    net_->deadline = deadline;
    if (stats_) {
        (*stats_)["relu_bab_init_gens"] = double(net_->q0);
        double slots = 0;
        for (const int64_t v : root_per_) {
            slots += double(v);
        }
        (*stats_)["relu_bab_slots"] = slots;
    }
    return true;
}


// CROWN bounds at the root ------------------------------------------------------------------------

void ConZonotopeBounding::aux_relu_bab_crown(const Tensor &xi, const Tensor &ri, const Tensor &si,
                                             ZonoPropagation &out, ZonoBounds &bounds,
                                             std::map<std::string, double> &stats) const {
    const StepTimer timer(&stats, "relu_bab_crown_seconds", xi.device_id());
    const ZonoNet &net = *net_;
    // per ReLU layer: its crossing neurons and their widths, before and after (the same neurons)
    std::vector<Tensor> masks;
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
    // rounds: CROWN over the bounds so far, then the zonotope with its lines at the intersection
    const ZonoInput in = net.input_zonotope(xi, ri);
    const int64_t chunk = problem_->batch_memory_budget / 8;
    int64_t backoffs = 0;
    // the slope steps' share of the time left: after it the rows' plain passes
    const double began = now_seconds();
    const double steps_until = began + o_.relu_bab_crown_time_share * (deadline_ - began);
    planes_ = false;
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
    stats["crown_product_planes"] = planes_ ? 1.0 : 0.0;
    if (backoffs > 0) {
        stats["relu_bab_crown_oom"] += double(backoffs);
    }
    tally(out, "after");
}


// The nodes of the ReLU splits --------------------------------------------------------------------

int ConZonotopeBounding::aux_relu_bab_polytope(NnProblem &problem, int64_t p,
                                               const ZonoPropagation &out, const ZonoInput &in,
                                               const PrivSplitTable &table,
                                               const std::vector<int64_t> &order_, const Tensor &ci,
                                               std::map<std::string, double> &stats) {
    const DType dtype = problem.options().dtype;
    const int64_t q = net_->q, U = int64_t(order_.size()), n0 = in.c.shape()[1];
    // the polytope's rows a_k y - b_k as base_k + w_k beta, beta in [-1, 1]^q, y's dr at its worst
    const Tensor A = A_.slice(0, p, p + 1).squeeze(0), b = b_.slice(0, p, p + 1).squeeze(0);
    const Tensor real = real_row_.slice(0, p, p + 1).squeeze(0);
    const Tensor w = out.G.squeeze(0).matmul(A.matrix_transpose()).matrix_transpose(); // (K, q)
    Tensor base = out.c.matmul(A.matrix_transpose()).squeeze(0) - b;
    if (out.dr.defined()) {
        base = base - out.dr.matmul(A.abs().matrix_transpose()).squeeze(0);
    }
    base = Tensor::where(real, base, base.full_like({1}, -kInf)); // a padding row decides nothing
    const Tensor zero_w = w.zeros_like({1, q});
    // "output": the largest slack of an error factor in a row first, |w_k| at its slot
    std::vector<int64_t> order = order_;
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
    // the root's bound: the best row's, the weakest open polytope's (below 0: open)
    const double root = (base - w.abs().sum(-1)).max().item();
    stats["relu_bab_root_margin"] =
        std::min(stats.count("relu_bab_root_margin") ? stats["relu_bab_root_margin"] : kInf, root);
    // the rows of a node of depth d: its d splits, then the faces of the next M(d) neurons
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
    // the nodes' signs, 0 for the faces' neurons
    const auto signs = [&](const Tensor &sg, int64_t m) {
        return m == 0 ? sg : Tensor::concat({sg, sg.zeros_like({sg.shape()[0], m})}, 1);
    };
    // the bound of the nodes of signs sg (N, d) from multipliers l0 (N, K, 3 (d + M)); 1: verified
    const auto bound = [&](const PrivSplitTable &sub, const Tensor &sg, int64_t m, const Tensor &l0,
                           Tensor *best, int64_t steps) {
        const StepTimer timer(&stats, "relu_bab_bound_seconds");
        return base.expand_dims(0) + priv_dual_lower_phases(w, sub, signs(sg, m), steps,
                                                            o_.dual_step_size, dtype, l0, best);
    };
    // the root: no split, the faces only, with more steps (the multipliers in the search dtype)
    Tensor L;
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
    // the open nodes in parts, the last part's children first (breadth first while they fit)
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
    const int64_t part_cap = std::max<int64_t>(1, cap / 16);
    std::vector<Part> parts{{w.zeros_like({1, 0}), L, 0}};
    int64_t held = bytes(parts.back());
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
    stats["relu_bab_polytopes_verified"] += 1;
    return 1;
}


// The lookahead of the neuron splits -------------------------------------------------------------

Tensor ConZonotopeBounding::aux_look_ahead(const Tensor &xi, const Tensor &ri, const Tensor &ci,
                                           const Tensor &si, const Artifacts &art,
                                           const Tensor &score, int64_t k) const {
    const int64_t B = xi.shape()[0], cols = score.shape()[1];
    const int64_t C = std::min(std::max(k, o_.look_ahead_candidates), cols);
    const Tensor cand = score.topk(C, 1).second;
    // the neuron id of every column of the scores (0 for the padding columns)
    std::vector<Tensor> id_cols;
    id_cols.reserve(art.out.layers.size() + 1);
    for (const ZonoLayerRecord &rec : art.out.layers) {
        id_cols.push_back(rec.l.arange_like(rec.l.shape()[1]) + double(rec.first_id));
    }
    id_cols.push_back(xi.zeros_like({k}));
    const Tensor all_ids = Tensor::concat(id_cols, 0).reshape({1, cols}).broadcast_to({B, cols});
    const Tensor ids = all_ids.take_along_axis(cand, 1);
    // each candidate's children, at least 0 (-id) and at most 0 (+id), other bounds held (FSB)
    const Tensor sides = Tensor::concat({ids.negative(), ids}, 1).reshape({B * 2 * C, 1});
    std::vector<int64_t> each;
    for (int64_t i = 0; i < B; ++i) {
        for (int64_t j = 0; j < 2 * C; ++j) {
            each.push_back(i);
        }
    }
    ZonoPropagation light;
    for (const ZonoLayerRecord &rec : art.out.layers) {
        ZonoLayerRecord r;
        r.index = rec.index;
        r.first_id = rec.first_id;
        r.l = rec.l.take(each, 0);
        r.u = rec.u.take(each, 0);
        light.layers.push_back(r);
    }
    const Tensor child_splits = Tensor::concat({si.take(each, 0), sides}, 1);
    const Tensor lower = (priv_backward_lower(light, *net_, child_splits, xi.take(each, 0),
                                              ri.take(each, 0), AT_.matrix_transpose()) -
                          b_.reshape({P_ * K_}))
                             .reshape({B, 2 * C, P_, K_});
    // a child's objective: its worst polytope of the case, by the polytope's best row
    const Tensor other = ci.expand_dims(1).not_equal(poly_case_.expand_dims(0)).expand_dims(1);
    const Tensor best = Tensor::where(other, lower.full_like({1}, kInf), lower.max(3));
    const Tensor child = best.min(2);
    Tensor value = child.slice(1, 0, C).minimum(child.slice(1, C, 2 * C));
    // a padding column or a neuron the filter ruled out is never preferred
    const Tensor allowed =
        score.take_along_axis(cand, 1).isfinite().multiply(ids.not_equal(ids.zeros_like()));
    value = Tensor::where(allowed, value, value.full_like({1}, -kInf));
    const Tensor order = value.argsort(1, true).slice(1, 0, k);
    return cand.take_along_axis(order, 1);
}


// The registry ------------------------------------------------------------------------------------

void priv_register_zonotope_alpha() {
    // the bounding "conzonotope" with zonotope-alpha's optimized slopes
    register_bounding("zonotope-alpha", [](const NnVerifyOptions &o) {
        return std::make_unique<ConZonotopeBounding>(o, true);
    });
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
