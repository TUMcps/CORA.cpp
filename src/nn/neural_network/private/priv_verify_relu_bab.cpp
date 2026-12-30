// priv_verify_relu_bab - relu-bab: the branch and bound of ReLU splits on a frozen zonotope
//
// The branch and bound of ReLU splits on a frozen root zonotope (refinement_method "relu-bab",
// docs/nn_verification.md) by the Lagrangian bound of priv_verify_dual_phases.cpp: unsat at any
// order, slopes and multipliers.
//
// See also: priv_verify_zonotack.h, priv_verify_dual_phases.cpp, priv_verify_phase2.cpp

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: the dual bound of the check and relu-bab (CORA has neither)
// CORA.cpp: coracpp/neuralNetwork/verify_relu_bab
// CORALean: NN/Theorems/VerifyReluBabVerified.lean (verifyReluBab_verified),
// CORALean: VerifyReluBabGraphVerified.lean, FrozenNetReluBabVerified.lean (networks of ReLU and
// CORALean: identity), at any order of the splits, slopes and multipliers

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_outward.h"
#include "nn/neural_network/private/priv_outward_rows.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn/neural_network/private/priv_verify_zonotack.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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


// The searches of the record ----------------------------------------------------------------------

/// A new search of the record: the neurons {l, i} and slopes of the splits in their order.
void aux_record_search(const ZonoPropagation &out, const ZonoNet &net, const PrivSplitTable &table,
                       const std::vector<int64_t> &order, int64_t box_case, int64_t polytope) {
    NnReluBabGuide g;
    g.box_case = box_case;
    g.polytope = polytope;
    const std::vector<double> ids = table.ids.data();
    const std::vector<double> slopes = priv_chord_slopes(table.l, table.u).data();
    for (const int64_t j : order) {
        // the ReLU layer and neuron of the table's row j
        int64_t layer = 0;
        for (const ZonoLayerRecord &rec : out.layers) {
            if (net.activations[std::size_t(rec.index)] != Activation::relu) {
                continue;
            }
            const int64_t k = int64_t(ids[std::size_t(j)]) - rec.first_id;
            if (k >= 0 && k < rec.l.shape()[1]) {
                g.order.push_back({layer, k});
            }
            ++layer;
        }
        g.slopes.push_back(slopes[std::size_t(j)]);
    }
    priv_relu_guide_trace()->push_back(std::move(g));
}


// The nodes of the record -------------------------------------------------------------------------

/// The nodes of signs s (N, d), their bounds low (N, K) and, of D > 0 neurons, the multipliers
/// mu (N, K, 3 D) block by block, into the last search of the record.
void aux_record_nodes(const Tensor &s, const Tensor &low, const Tensor &mu, int64_t D) {
    const std::vector<double> sv = s.data(), lv = low.data(),
                              mv = D > 0 ? mu.data() : std::vector<double>{};
    const int64_t N = low.shape()[0], K = low.shape()[1], d = s.shape()[1];
    for (int64_t i = 0; i < N; ++i) {
        NnReluBabGuide::Node node;
        node.bound = -kInf;
        for (int64_t j = 0; j < d; ++j) {
            node.path.push_back(sv[std::size_t(i * d + j)] < 0);
        }
        for (int64_t k = 0; k < K; ++k) {
            node.bound = std::max(node.bound, lv[std::size_t(i * K + k)]);
            std::vector<double> row;
            for (int64_t j = 0; j < D; ++j) {
                for (int64_t b = 0; b < 3; ++b) {
                    row.push_back(mv[std::size_t((i * K + k) * 3 * D + b * D + j)]);
                }
            }
            node.rows.push_back(std::move(row));
        }
        priv_relu_guide_trace()->back().nodes.push_back(std::move(node));
    }
}
} // namespace


// ===========================================  MAIN  =========================================== //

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
            priv_record_layer_bounds(ci, out, net);
            // CROWN's bounds of the layers' inputs at the zonotope's (nn_verification.md, relu-bab)
            if (o_.relu_bab_crown_rounds > 0) {
                aux_relu_bab_crown(xi, ri, si, out, bounds, stats);
            }
            priv_record_layer_bounds(ci, out, net, &bounds);
            const ZonoBounds *given = o_.relu_bab_crown_rounds > 0 ? &bounds : nullptr;
            excluded = aux_excluded(out, ci);
            // CROWN's backward bound of the rows the zonotope left open, as the check's
            if (o_.backward_bound && excluded.min().item() == 0) {
                excluded = aux_excluded_lower(
                    aux_crown_lower(out, xi, ri, si, aux_margins(out), excluded, false), ci);
            }
            // the optional slope steps at the root (off in the preset, not proven)
            aux_relu_bab_alpha(xi, ri, ci, si, in, given, excluded, out);
        }
        // 2.c the crossing neurons, split in the order of their lines' errors (largest first)
        PrivSplitTable table = priv_split_table(out, net);
        if (net.outward) {
            table.size = priv_split_sizes(table);
        } else {
            table.rounding = priv_table_rounding(problem, i, out, net, table);
        }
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


// The nodes of the ReLU splits --------------------------------------------------------------------

// NOLINT(length): the branch and bound over one polytope, which holds its frontier across steps
int ConZonotopeBounding::aux_relu_bab_polytope(NnProblem &problem, int64_t p,
                                               const ZonoPropagation &out, const ZonoInput &in,
                                               const PrivSplitTable &table,
                                               const std::vector<int64_t> &order_, const Tensor &ci,
                                               std::map<std::string, double> &stats) {
    // 1. the search's dtype, the numbers of factors and splittable neurons, the input's size
    const DType dtype = problem.search_dtype();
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

    // 5. with outward rounding also less what the rows round
    if (net_->outward) {
        const Tensor abs_at = A.abs().matrix_transpose();
        base = base - priv_output_rounding(out.c, out.G, out.dr, abs_at, b).squeeze(0);
    }

    // 6. a row of padding or beyond the float range decides nothing; the order is the table's
    base = priv_sure_lower(Tensor::where(real, base, base.full_like({1}, -kInf)));
    const Tensor zero_w = w.zeros_like({1, q});
    std::vector<int64_t> order = order_;

    // 7. order "output": the neurons with the largest |w_k| at their slot first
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

    // 8. the search in the tests' record
    if (priv_relu_guide_trace()) {
        aux_record_search(out, *net_, table, order, int64_t(ci.item()), p);
    }

    // 9. the root's bound: the best row's, the weakest open polytope's (below 0: open)
    const double root = (base - w.abs().sum(-1)).max().item();
    stats["relu_bab_root_margin"] =
        std::min(stats.count("relu_bab_root_margin") ? stats["relu_bab_root_margin"] : kInf, root);

    // 10. a node of depth d: its d splits, then the faces of the next min(relu_bab_faces, U - d)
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
        t.rounding = table.rounding.defined() ? table.rounding.take(j, 0) : Tensor();
        t.size = table.size.defined() ? table.size.take(j, 0) : Tensor();
        return t;
    };

    // 11. the nodes' signs (0 for the faces), their dual bound less the rounding of its rows
    const auto signs = [&](const Tensor &sg, int64_t m) {
        return m == 0 ? sg : Tensor::concat({sg, sg.zeros_like({sg.shape()[0], m})}, 1);
    };
    const auto bound = [&](const PrivSplitTable &sub, const Tensor &sg, int64_t m, const Tensor &l0,
                           Tensor *best, int64_t steps) {
        const StepTimer timer(&stats, "relu_bab_bound_seconds");
        Tensor mu;
        const Tensor low =
            priv_sure_lower(base.expand_dims(0) +
                            priv_dual_lower_phases(w, sub, signs(sg, m), steps, o_.dual_step_size,
                                                   dtype, l0, best, nullptr, &mu));
        if (priv_relu_guide_trace()) {
            aux_record_nodes(sg, low, mu, sg.shape()[1] + m);
        }
        return priv_sure_lower(low - (sub.size.defined() ? priv_dual_rounding(w, base, sub.size, mu)
                                                         : priv_rows_rounding(sub, mu)));
    };
    Tensor L;

    // 12. the root: no split, the faces only, more steps; above the margin it is decided
    {
        const int64_t m = faces(0);
        Tensor lows;
        if (m > 0) {
            lows = bound(subset(m), w.zeros_like({1, 0}), m, w.zeros_like({1, K_, 3 * m}), &L,
                         o_.relu_bab_root_steps);
        } else {
            lows = base - w.abs().sum(-1);
            if (net_->outward) {
                const auto n = double(q) + 2.0;
                lows = lows - priv_rounding(n, n, base.abs() + w.abs().sum(-1));
            }
            lows = priv_sure_lower(lows).expand_dims(0);
            L = w.zeros_like({1, K_, 0}).to(dtype);
            if (priv_relu_guide_trace()) {
                aux_record_nodes(w.zeros_like({1, 0}), lows, Tensor(), 0);
            }
        }
        // decided at the root: no split
        stats["relu_bab_root_faces_margin"] = lows.max(1).min().item();
        if (lows.max(1).min().item() > o_.verified_margin) {
            stats["relu_bab_polytopes_verified"] += 1;
            return 1;
        }
    }

    // 13. the open nodes in parts of one depth, the last part's children first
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

    // 14. the largest part, the first part (no split, the root's multipliers) and the bytes held
    const int64_t part_cap = std::max<int64_t>(1, cap / 16);
    std::vector<Part> parts{{w.zeros_like({1, 0}), L, 0}};
    int64_t held = bytes(parts.back());

    // 15. the parts: split the next neuron of the last part, bound the children, keep the open ones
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
                open = priv_farkas_open(zero_w, sub, signs(s.take(kept, 0), m1), kept,
                                        o_.relu_bab_farkas_steps, o_.dual_step_size,
                                        o_.verified_margin, dtype);
                stats["relu_bab_infeasible_nodes"] += double(kept.size() - open.size());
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

    // 16. no node is left open: the polytope is verified
    stats["relu_bab_polytopes_verified"] += 1;
    return 1;
}


} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
