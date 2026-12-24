// priv_verify_zonotack - verification by latent-space zonotopes, batched (ICLR 2026, Algorithm 1)
//
// The bounding "conzonotope". Per batch of intervals: 1. the output zonotope excludes a polytope
// when a row's lower bound exceeds verified_margin (Eq. 8); 2. bab_falsification_method: per row
// of each open polytope the input point of the output's vertex least in it, beta = -sign(A_i G_y)
// on the input factors ("zonotack", Eq. 9), "center" or "fgsm"; 3. input splits, neuron splits and
// the ReLU rows ReLU(x) >= 0, ReLU(x) >= x on the factors, chosen by the heuristics, every
// combination of pieces a child; 4. Prop. 2 per child: the unsafe outputs and the child's rows as
// factor constraints, bounded by Fourier-Motzkin, the hull over the polytopes, the input rescaled
// to that interval and propagated again (refinement_max_iter - 1 times). An empty child is
// verified, a point child queued; the rows keep the input factors after every pass. A dummy split
// drops its duplicate child only. A child remembers its neuron's side at a point center, or with
// its rows raised (remember_point_splits_only); a set beyond a side it holds is dropped as empty.
// Out of memory: fewer ReLU rows, then half the batch. Phase 2: optimized slopes, CROWN, dual.
//
// See also: priv_zono_batch.h, priv_verify.h, docs/nn_verification.md
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the loop of CORA's verify, apart from its entry and its problem
// CORA.cpp: coracpp/neuralNetwork/verify_loop
// CORALean: NN/Theorems/VerifyFloatVerified.lean (verify_verified), with the bounding of
// CORALean: VerifyFloatEncloseChainVerified.lean, VerifyFloatCrownBoundingVerified.lean (ReLU and
// CORALean: identity), VerifyFloatChildrenCover.lean, SetBasedNetExcludedEqFalse.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/neural_network/private/priv_verify_zonotack.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "global/tensor/device_memory.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "sets/con_zonotope/private/priv.h"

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

using namespace cora::sets;

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
/// The interval gradient's smallest input of 1 / x (a heuristic: 1 / x^2 stays finite in float32).
constexpr double kInversePositive = numerics::kInverseFloor;

/// The tests' record of the batches (priv_trace_zonotack), none by default.
ZonotackTrace *&aux_trace() {
    static ZonotackTrace *trace = nullptr;
    return trace;
}


// The tests' record of the choices ----------------------------------------------------------------

/// Appends to the last batch of `record` the choices (B, k) of each of the B sets: input factors
/// {g}, or, with the layers' widths, neurons {l, i} of the flat indices (past them: none).
void aux_record(std::vector<std::vector<std::vector<std::vector<int64_t>>>> &record,
                const Tensor &top, const std::vector<int64_t> &widths) {
    const std::vector<double> at = top.data();
    const int64_t B = top.shape()[0], k = top.shape()[1];
    record.back().resize(std::size_t(B));
    for (int64_t j = 0; j < B * k; ++j) {
        std::vector<std::vector<int64_t>> &set = record.back()[std::size_t(j / k)];
        auto i = int64_t(at[std::size_t(j)]);
        if (widths.empty()) {
            set.push_back({i});
            continue;
        }
        // the layer of the flat index, and the neuron within it
        for (std::size_t l = 0; l < widths.size(); ++l) {
            if (i < widths[l]) {
                set.push_back({int64_t(l), i});
                break;
            }
            i -= widths[l];
        }
    }
}


// Indices and rows --------------------------------------------------------------------------------

/// Host indices 0..n-1 not in `taken` (which is sorted).
std::vector<int64_t> aux_rest(int64_t n, const std::vector<int64_t> &taken) {
    std::vector<int64_t> rest;
    std::size_t j = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (j < taken.size() && taken[j] == i) {
            ++j;
            continue;
        }
        rest.push_back(i);
    }
    return rest;
}


/// The rows (..., k) of a (..., n) tensor at the indices (..., k), and the columns j of the
/// generator rows (B, q, n) as rows (B, k, q).
Tensor aux_at(const Tensor &x, const Tensor &j) { return x.take_along_axis(j, 1); }
Tensor aux_columns(const Tensor &G, const Tensor &j) {
    return G.take_along_axis(j.expand_dims(1), 2).permute_dims({0, 2, 1});
}

/// The rows (B, k, qi) padded with zero columns to q.
Tensor aux_pad(const Tensor &R, int64_t q) {
    const int64_t extra = q - R.shape()[2];
    if (extra == 0) {
        return R;
    }
    return Tensor::concat({R, R.zeros_like({R.shape()[0], R.shape()[1], extra})}, 2);
}


/// The rows A (B, p, q) <= b, per member its nonzero rows first, cut to the largest count of them
/// (a zero row bounds no factor); undefined if no row is left.
std::pair<Tensor, Tensor> aux_compact(const Tensor &A, const Tensor &b) {
    const Tensor nonzero = A.not_equal(A.zeros_like()).any(2);
    const int64_t keep = int64_t(nonzero.sum(1).max().item());
    if (keep == 0) {
        return {};
    }
    const Tensor order = (1.0 - nonzero).argsort(1, false).slice(1, 0, keep);
    return {A.take_along_axis(order.expand_dims(-1), 1), b.take_along_axis(order, 1)};
}


// Split ids and pieces ----------------------------------------------------------------------------

/// Split-id rows: b's rows below a's, or (side_by_side) b's columns after a's; nonzero ids first in
/// each row and the columns that are zero everywhere dropped.
Tensor aux_cat_splits(const Tensor &a, const Tensor &b, bool side_by_side) {
    Tensor joined;
    if (side_by_side) {
        joined = Tensor::concat({a, b}, 1);
    } else {
        const int64_t width = std::max(a.shape()[1], b.shape()[1]);
        const auto pad = [&](const Tensor &t) {
            if (t.shape()[1] == width) {
                return t;
            }
            return Tensor::concat({t, t.zeros_like({t.shape()[0], width - t.shape()[1]})}, 1);
        };
        joined = Tensor::concat({pad(a), pad(b)}, 0);
    }
    // nonzero ids first, then the columns that hold one
    if (joined.shape()[0] == 0 || joined.shape()[1] == 0) {
        return joined.zeros_like({joined.shape()[0], 0});
    }
    const Tensor zero = joined.equal(joined.zeros_like());
    joined = joined.take_along_axis(zero.argsort(1, false), 1);
    const std::vector<double> used = joined.not_equal(joined.zeros_like()).any(0).data();
    int64_t width = 0;
    for (std::size_t i = 0; i < used.size(); ++i) {
        if (used[i] > 0) {
            width = int64_t(i) + 1;
        }
    }
    return joined.slice(1, 0, width);
}

/// The offsets (..., pieces - 1), relative to the center, of a
/// neuron split into pieces, around zero ("zero") or the middle of [lo, hi] ("middle").
Tensor aux_pieces_offsets(const Tensor &lo, const Tensor &hi, const Tensor &center, int64_t n,
                          const std::string &position) {
    std::vector<double> enumerated;
    if (position == "middle") {
        for (int64_t i = 1; i < n; ++i) {
            enumerated.push_back(-1.0 + 2.0 * double(i) / double(n));
        }
        const Tensor e = Tensor::like(lo, enumerated, {1, 1, n - 1});
        return e.multiply(((hi - lo) * 0.5).expand_dims(-1));
    }
    // "zero" (validate admits no other): the pieces of [lo, 0] and of [0, hi], zero for even n
    const int64_t half = (n - 1) / 2;
    std::vector<Tensor> parts;
    for (int64_t i = half; i >= 1; --i) {
        parts.push_back(lo.expand_dims(-1) * (double(i) / double(half + 1)));
    }
    if (n % 2 == 0) {
        parts.push_back(lo.zeros_like().expand_dims(-1));
    }
    for (int64_t i = 1; i <= half; ++i) {
        parts.push_back(hi.expand_dims(-1) * (double(i) / double(half + 1)));
    }
    return Tensor::concat(parts, -1) - center.expand_dims(-1);
}


// The interval gradient ---------------------------------------------------------------------------

/// The gradient of the output interval's F-radius with respect to the input radius r (B, n0),
/// through the interval propagation of the network.
Tensor aux_interval_gradient(const ZonoNet &net, const Tensor &x, const Tensor &r) {
    // the intervals' centers and radii of each output (mids[j + 1]; 0: the input)
    std::vector<Tensor> lo{x - r}, hi{x + r}, plo, phi, mids, rads;
    for (std::size_t k = 0; k < net.W.size(); ++k) {
        check_deadline(net.deadline);
        mids.push_back((lo.back() + hi.back()) * 0.5);
        rads.push_back((hi.back() - lo.back()) * 0.5);
        const Tensor mid = net.linear(k, mids);
        const Tensor rad = net.linear(k, rads, true);
        plo.push_back(mid - rad);
        phi.push_back(mid + rad);
        // the interval after the activation (x^2: 0 where it crosses 0, else the nearer end's)
        const Activation a = net.activations[k];
        if (a == Activation::square) {
            const Tensor sl = plo.back().square(), su = phi.back().square();
            const Tensor zero = sl.zeros_like();
            const Tensor cross = plo.back().less(zero).multiply(phi.back().greater(zero));
            lo.push_back(Tensor::where(cross, sl.zeros_like(), sl.minimum(su)));
            hi.push_back(sl.maximum(su));
            continue;
        }
        if (a == Activation::product) {
            // a b in a_m b_m +- (|a_m| r_b + |b_m| r_a + r_a r_b), then zeros
            const Tensor pm = (plo.back() + phi.back()) * 0.5, pr = (phi.back() - plo.back()) * 0.5;
            const auto [am, bm] = priv_halves(pm);
            const auto [ar, br] = priv_halves(pr);
            const Tensor ab = am.multiply(bm);
            const Tensor ab_rad = am.abs().multiply(br) + bm.abs().multiply(ar) + ar.multiply(br);
            lo.push_back(Tensor::concat({ab - ab_rad, ab.zeros_like()}, -1));
            hi.push_back(Tensor::concat({ab + ab_rad, ab.zeros_like()}, -1));
            continue;
        }
        if (a == Activation::reciprocal) {
            // 1 / max(x, 1) falls: lo is the upper end's, hi the lower end's
            lo.push_back(phi.back().ones_like().divide(phi.back().maximum(1.0)));
            hi.push_back(plo.back().ones_like().divide(plo.back().maximum(1.0)));
            continue;
        }
        if (a == Activation::inverse) {
            // 1 / x falls (a heuristic's interval: an end below kInversePositive taken there)
            lo.push_back(phi.back().ones_like().divide(phi.back().maximum(kInversePositive)));
            hi.push_back(plo.back().ones_like().divide(plo.back().maximum(kInversePositive)));
            continue;
        }
        if (a == Activation::sin || a == Activation::cos) {
            // the range of the interval (a heuristic's: its gradient is the ends' derivatives)
            const auto [blo, bhi] = priv_trig_box(plo.back(), phi.back(), a == Activation::cos);
            lo.push_back(blo);
            hi.push_back(bhi);
            continue;
        }
        if (a == Activation::cube) {
            // x^3 rises
            lo.push_back(plo.back().square().multiply(plo.back()));
            hi.push_back(phi.back().square().multiply(phi.back()));
            continue;
        }
        lo.push_back(a == Activation::identity  ? plo.back()
                     : a == Activation::exp     ? plo.back().exp()
                     : a == Activation::sign    ? plo.back().sign()
                     : a == Activation::floor   ? plo.back().floor()
                     : a == Activation::relu    ? plo.back().maximum(0.0)
                     : a == Activation::sigmoid ? plo.back().sigmoid()
                                                : plo.back().tanh());
        hi.push_back(a == Activation::identity  ? phi.back()
                     : a == Activation::exp     ? phi.back().exp()
                     : a == Activation::sign    ? phi.back().sign()
                     : a == Activation::floor   ? phi.back().floor()
                     : a == Activation::relu    ? phi.back().maximum(0.0)
                     : a == Activation::sigmoid ? phi.back().sigmoid()
                                                : phi.back().tanh());
    }
    // the F-radius of the output interval, back through the layers
    const Tensor width = hi.back() - lo.back();
    const Tensor frad = (width.square().sum(1, true) + numerics::kFradSmoothing).sqrt();
    Tensor g_hi = width.divide(frad), g_lo = g_hi.negative();
    // the gradients of each output's center and radius, summed over the layers that read it
    std::vector<Tensor> g_mids(net.W.size() + 1), g_rads(net.W.size() + 1);
    for (std::size_t k = net.W.size(); k-- > 0;) {
        check_deadline(net.deadline);
        // the bounds' gradients of output k (the last one's: the seeds)
        if (k + 1 < net.W.size()) {
            const Tensor g_mid = g_mids[k + 1] * 0.5, g_rad = g_rads[k + 1] * 0.5;
            g_lo = g_mid - g_rad;
            g_hi = g_mid + g_rad;
        }
        // the activation's derivative at the input interval's ends
        const auto slope = [&](const Tensor &z) {
            switch (net.activations[k]) {
            case Activation::identity:
                return z.ones_like();
            case Activation::relu:
                return z.greater(z.zeros_like());
            case Activation::sigmoid:
                return z.sigmoid().multiply(1.0 - z.sigmoid());
            case Activation::tanh:
                return 1.0 - z.tanh().square();
            case Activation::square:
                return z + z;
            case Activation::sign:
            case Activation::floor:
                return z.zeros_like();
            // a softmax's parts: exp, and -1 / x^2 above 1
            case Activation::exp:
                return z.exp();
            case Activation::reciprocal: {
                const Tensor y = z.ones_like().divide(z.maximum(1.0));
                return Tensor::where(z.greater(z.ones_like()), y.square().negative(),
                                     z.zeros_like());
            }
            case Activation::cube:
                return z.square() * 3.0;
            // sin's and cos' derivatives (the heuristic's)
            case Activation::sin:
                return z.cos();
            case Activation::cos:
                return z.sin().negative();
            case Activation::inverse:
                return z.ones_like().divide(z.maximum(kInversePositive)).square().negative();
            // verify rejects the layers beyond its own up front
            case Activation::softplus:
            case Activation::root:
            case Activation::inv_sqrt_root:
            case Activation::group_sort:
            case Activation::product:
                break;
            }
            CORA_FAIL(Error::wrong_value, "an unknown activation");
        };
        if (net.activations[k] == Activation::square) {
            // x^2 is not monotone: hi is the larger end's square, lo the smaller's (0 across 0)
            const Tensor left = plo[k].square().greater(phi[k].square());
            const Tensor zero = plo[k].zeros_like();
            const Tensor open = 1.0 - plo[k].less(zero).multiply(phi[k].greater(zero));
            const Tensor d_lo = slope(plo[k]), d_hi = slope(phi[k]);
            const Tensor g_l = g_hi.multiply(left).multiply(d_lo) +
                               g_lo.multiply(open).multiply(1.0 - left).multiply(d_lo);
            g_hi = g_hi.multiply(1.0 - left).multiply(d_hi) +
                   g_lo.multiply(open).multiply(left).multiply(d_hi);
            g_lo = g_l;
        } else if (net.activations[k] == Activation::product) {
            // differentiated: the interval's middle a_m b_m, radius |a_m| r_b + |b_m| r_a + r_a r_b
            const Tensor pm = (plo[k] + phi[k]) * 0.5, pr = (phi[k] - plo[k]) * 0.5;
            const Activation p = Activation::product;
            const Tensor g_pm = priv_slope_times_t(p, priv_derivative(p, pm), g_lo + g_hi);
            const auto [am, bm] = priv_halves(pm);
            const auto [ar, br] = priv_halves(pr);
            const Tensor d_r = Tensor::concat({bm.abs() + br, am.abs() + ar}, -1);
            const Tensor g_pr = priv_slope_times_t(p, d_r, g_hi - g_lo);
            g_lo = (g_pm - g_pr) * 0.5;
            g_hi = (g_pm + g_pr) * 0.5;
        } else if (net.activations[k] == Activation::reciprocal ||
                   net.activations[k] == Activation::inverse) {
            // falling: the output's lo is the input's hi, and back
            const Tensor g_l = g_hi.multiply(slope(plo[k]));
            g_hi = g_lo.multiply(slope(phi[k]));
            g_lo = g_l;
        } else {
            g_hi = g_hi.multiply(slope(phi[k]));
            g_lo = g_lo.multiply(slope(plo[k]));
        }
        // lo = mid - rad, hi = mid + rad, mid and rad of the layer's input interval
        net.linear_t(k, g_lo + g_hi, g_mids);
        net.linear_t(k, g_hi - g_lo, g_rads, true);
    }
    const Tensor g_mid = g_mids[0] * 0.5, g_rad = g_rads[0] * 0.5;
    return (g_mid + g_rad) - (g_mid - g_rad);
}


} // namespace


// The bounding ------------------------------------------------------------------------------------

bool ConZonotopeBounding::prepare(NnProblem &problem) {
    problem_ = &problem;
    net_ = std::make_unique<ZonoNet>(problem.net(), o_.num_init_gens, o_.num_approx_err,
                                     o_.poly_method, o_.approx_error_order);
    A_ = problem.A;
    b_ = problem.b;
    P_ = A_.shape()[0];
    K_ = A_.shape()[1];
    abs_a_ = A_.abs();
    // the rows as one axis (P K), transposed for the rows of the sets
    AT_ = A_.reshape({P_ * K_, A_.shape()[2]}).matrix_transpose();
    abs_at_ = AT_.abs();
    poly_case_ = problem.poly_case;
    real_row_ = b_.isfinite();
    // the ReLU rows: every ReLU neuron for inf
    n_relu_ = 0;
    if (std::isinf(o_.num_relu_constraints)) {
        for (std::size_t k = 0; k < net_->W.size(); ++k) {
            if (net_->activations[k] == Activation::relu) {
                n_relu_ += net_->widths[k];
            }
        }
    } else {
        n_relu_ = int64_t(o_.num_relu_constraints);
    }
    if (ZonotackTrace *trace = aux_trace()) {
        trace->relu_rows = n_relu_;
    }
    // the entries of one set per generator: every layer's values, and a convolution's patches
    int64_t elements = net_->n0, work = 0;
    for (const int64_t w : net_->widths) {
        elements += w;
    }
    for (const Layer &layer : net_->maps) {
        work = std::max(work, layer.work());
    }
    // and the rows of every polytope (G A^T: lindex's thousands of cases), each set's own
    elements += work + P_ * K_;
    // the memory budget: fewer error slots, then fewer input generators (CORA.cpp's)
    aux_fit_memory(problem, elements);
    const auto bytes = [&](const ZonoNet &net) { return 8 * 4 * net.q * elements; };
    // CORA's batch size, at most what the batch's memory budget holds
    batch_ = std::min(o_.mini_batch_size,
                      std::max<int64_t>(1, problem.batch_memory_budget / bytes(*net_)));
    return true;
}


// The check ---------------------------------------------------------------------------------------

Tensor ConZonotopeBounding::aux_margins(const ZonoPropagation &out) const {
    const int64_t B = out.c.shape()[0];
    // the lower bounds of A y - b over the zonotope (CORA's logit difference)
    const Tensor Ac = out.c.matmul(AT_);
    const Tensor AG = out.G.matmul(AT_).abs().sum(1);
    Tensor lower = Ac - AG - b_.reshape({P_ * K_});
    if (out.dr.defined()) {
        lower = lower - out.dr.matmul(abs_at_);
    }
    return priv_sure_lower(lower).reshape({B, P_, K_});
}

Tensor ConZonotopeBounding::aux_excluded(const ZonoPropagation &out, const Tensor &cases) const {
    return aux_excluded_lower(aux_margins(out), cases);
}

Tensor ConZonotopeBounding::aux_excluded_lower(const Tensor &lower, const Tensor &cases) const {
    const Tensor decided = lower.greater(lower.full_like({1}, o_.verified_margin)).any(2);
    const Tensor other = cases.expand_dims(1).not_equal(poly_case_.expand_dims(0));
    return decided.maximum(other);
}


// The queue ---------------------------------------------------------------------------------------

std::vector<int64_t> ConZonotopeBounding::aux_pop(int64_t size) const {
    const int64_t take = std::min(batch_, size);
    std::vector<int64_t> idx(static_cast<std::size_t>(take));
    for (int64_t i = 0; i < take; ++i) {
        idx[std::size_t(i)] = i;
    }
    // half from the front and half from the back
    if (o_.verify_dequeue_type == "half-half") {
        const int64_t start = (take + 1) / 2;
        for (int64_t i = start; i < take; ++i) {
            idx[std::size_t(i)] += size - take;
        }
    } else if (o_.verify_dequeue_type != "front") {
        CORA_FAIL(Error::wrong_field_value, "the verify_dequeue_type '" + o_.verify_dequeue_type +
                                                "' is unknown; use 'front' or 'half-half'");
    }
    return idx;
}

bool ConZonotopeBounding::aux_back_off() {
    // CORA's answer to running out of memory: fewer ReLU rows, then half the batch
    if (n_relu_ > 0) {
        n_relu_ = n_relu_ > 100 ? 100 : n_relu_ / 10;
        if (stats_) {
            (*stats_)["fallback_relu_rows"] += 1;
        }
        return true;
    }
    if (batch_ > 1) {
        batch_ = (batch_ + 1) / 2;
        return true;
    }
    return false;
}


// The branch and bound ----------------------------------------------------------------------------

std::string ConZonotopeBounding::branch_and_bound(NnProblem &problem, double deadline,
                                                  std::map<std::string, double> &stats,
                                                  AttackResult &found) {
    deadline_ = deadline;
    net_->deadline = std::min(deadline, problem.deadline);
    found_ = &found;
    stats_ = &stats;
    if (ZonotackTrace *trace = aux_trace()) {
        trace->choices = NnVerifyChoices();
    }
    // the memory budgets, where they are set
    if (slot_budget_ >= 0) {
        stats["slot_budget"] = slot_budget_;
    }
    if (init_gen_budget_ >= 0) {
        stats["init_gen_budget"] = init_gen_budget_;
    }
    if (o_.refinement_method == "relu-bab") {
        return aux_relu_bab(problem, stats);
    }
    if (o_.refinement_method == "crown-bab") {
        return aux_crown_bab(problem, stats);
    }
    if (o_.lean_root_check && aux_lean_root(problem, stats)) {
        return "unsat";
    }
    Tensor xs = (problem.outer_lo + problem.outer_hi) * 0.5;
    Tensor rs = (problem.outer_hi - problem.outer_lo) * 0.5;
    Tensor cases = problem.box_case;
    Tensor splits = xs.zeros_like({xs.shape()[0], 0});
    int64_t iteration = 0, verified = 0, unresolved = 0, nonfinite = 0, queue_peak = xs.shape()[0];
    stats["batch_size"] = double(batch_);
    double last = 0;
    while (xs.shape()[0] > 0) {
        // a batch starts only if the last one's time still fits before the deadline
        if (iteration >= o_.max_verif_iter || now_seconds() + last >= net_->deadline) {
            break;
        }
        const double started = now_seconds();
        // the next batch out of the queue
        const std::vector<int64_t> take = aux_pop(xs.shape()[0]);
        const std::vector<int64_t> keep = aux_rest(xs.shape()[0], take);
        const Tensor xi = xs.take(take, 0), ri = rs.take(take, 0), ci = cases.take(take, 0),
                     si = splits.take(take, 0);
        xs = xs.take(keep, 0);
        rs = rs.take(keep, 0);
        cases = cases.take(keep, 0);
        splits = splits.take(keep, 0);
        // one batch; out of memory (fewer ReLU rows, a smaller batch) or late, back into the queue
        Step step;
        try {
            step = aux_iteration(xi, ri, ci, si);
        } catch (const std::exception &error) {
            if (priv_is_out_of_range(error)) {
                // a bound beyond the float range (an exp): the batch stays open, the rest goes on
                unresolved += xi.shape()[0];
                continue;
            }
            if (!is_deadline(error) && (!priv_is_oom(error) || !aux_back_off())) {
                std::rethrow_exception(std::current_exception());
            }
            if (priv_is_oom(error)) {
                free_device_cache(xi.device_id());
            }
            xs = Tensor::concat({xi, xs}, 0);
            rs = Tensor::concat({ri, rs}, 0);
            cases = Tensor::concat({ci, cases}, 0);
            splits = aux_cat_splits(si, splits, false);
            continue;
        }
        if (timed_out_) {
            xs = Tensor::concat({xi, xs}, 0); // the batch stays open: unknown
            break;
        }
        stats["boxes"] += double(xi.shape()[0]);
        verified += step.verified;
        stats["check_verified"] += double(step.check_verified);
        stats["empty_children"] += double(step.empty_children);
        stats["point_children"] += double(step.point_children);
        stats["beyond_side_sets"] += double(step.beyond_side);
        nonfinite += step.nonfinite_children;
        ++iteration;
        last = now_seconds() - started;
        if (step.found) {
            stats["iterations"] = double(iteration);
            return "sat";
        }
        // the children before (prepend) or after (append) the queue
        const Children &c = step.children;
        if (o_.verify_enqueue_type == "append") {
            xs = Tensor::concat({xs, c.x}, 0);
            rs = Tensor::concat({rs, c.r}, 0);
            cases = Tensor::concat({cases, c.cases}, 0);
            splits = aux_cat_splits(splits, c.splits, false);
        } else {
            // "prepend" (validate admits no other)
            xs = Tensor::concat({c.x, xs}, 0);
            rs = Tensor::concat({c.r, rs}, 0);
            cases = Tensor::concat({c.cases, cases}, 0);
            splits = aux_cat_splits(c.splits, splits, false);
        }
        queue_peak = std::max(queue_peak, xs.shape()[0]);
    }
    stats["queue_peak"] = double(queue_peak);
    stats["iterations"] = double(iteration);
    // the verdict: no set left (nor one beyond the float range, dropped unresolved) is unsat
    stats["verified_sets"] = double(verified);
    if (unresolved > 0) {
        stats["out_of_range_sets"] = double(unresolved);
    }
    stats["nonfinite_children"] = double(nonfinite);
    return xs.shape()[0] == 0 && unresolved == 0 && nonfinite == 0 ? "unsat" : "unknown";
}


// One batch ---------------------------------------------------------------------------------------

ConZonotopeBounding::Step ConZonotopeBounding::aux_iteration(const Tensor &xi_, const Tensor &ri_,
                                                             const Tensor &ci_, const Tensor &si_) {
    const ZonoNet &net = *net_;
    Step step;
    priv_oom_site("zonotack_batch");
    if (ZonotackTrace *trace = aux_trace()) {
        trace->choices.splits.emplace_back();
        trace->choices.relu_neurons.emplace_back();
    }
    // 1. the check on the whole batch
    Tensor excluded_all, gap;
    std::vector<int64_t> open;
    {
        const StepTimer timer(stats_, "check_seconds");
        // the output zonotope, recorded for the backward bound
        const ZonoInput in = net.input_zonotope(xi_, ri_);
        const bool crown = o_.check_crown_rounds > 0;
        const bool sides = si_.defined() && si_.shape()[1] > 0;
        ZonoPropagation out =
            net.forward(in.c, in.dr, in.G, si_, nullptr, o_.backward_bound || crown || sides);
        // the sets without an input on the sides they hold
        const Tensor beyond = sides ? priv_sides_empty(out.layers, si_) : Tensor();
        // CROWN's bounds of the layers' inputs, the zonotope's lines at the intersection
        if (crown) {
            aux_check_crown(in, xi_, ri_, si_, out);
        }
        Tensor lower = aux_margins(out);
        // the better of the zonotope's and CROWN's lower bound of the rows the zonotope left open
        if (o_.backward_bound) {
            aux_backward_lower(out, xi_, ri_, ci_, si_, lower);
        }
        excluded_all = aux_excluded_lower(lower, ci_);
        // the tests' record of the batch
        if (ZonotackTrace *trace = aux_trace()) {
            trace->x.push_back(xi_);
            trace->r.push_back(ri_);
            trace->cases.push_back(ci_);
            trace->lower.push_back(lower);
            trace->excluded.push_back(excluded_all);
        }
        // such a set excludes every polytope that is left, its bounds stay
        if (sides) {
            const Tensor dropped = beyond.multiply(1.0 - excluded_all.min(1, true));
            step.beyond_side = int64_t(dropped.sum().item());
            excluded_all = excluded_all.maximum(dropped);
        }
        open = priv_where(1.0 - excluded_all.min(1));
        // the first batch's margin: its weakest polytope of its case, by the best row
        if (!stats_->count("check_root_margin")) {
            const Tensor other = ci_.expand_dims(1).not_equal(poly_case_.expand_dims(0));
            const Tensor best = lower.max(2);
            (*stats_)["check_root_margin"] =
                Tensor::where(other, best.full_like({1}, kInf), best).min().item();
        }
        if ((alpha_ || o_.dual_certificate) && std::isfinite(o_.optimize_gap)) {
            gap = aux_gap(out, lower, excluded_all);
        }
    }
    // 1b, 1c. the open sets again with optimized ReLU slopes, then the dual certificate
    if (alpha_ || o_.dual_certificate) {
        aux_optimize(xi_, ri_, ci_, si_, gap, excluded_all, open);
    }
    step.check_verified = xi_.shape()[0] - int64_t(open.size());
    step.verified = step.check_verified;
    const auto empty = [&] {
        return Children{xi_.slice(0, 0, 0), ri_.slice(0, 0, 0), ci_.slice(0, 0, 0),
                        si_.slice(0, 0, 0)};
    };
    if (open.empty()) {
        step.children = empty();
        return step;
    }
    const Tensor xi = xi_.take(open, 0), ri = ri_.take(open, 0), ci = ci_.take(open, 0),
                 si = si_.take(open, 0), excluded = excluded_all.take(open, 0);
    // the artifacts of the open sets, then 2. falsification
    Artifacts art;
    {
        const StepTimer timer(stats_, "artifacts_seconds");
        art = aux_artifacts(xi, ri, si);
    }
    // 2. falsification at the candidates of the sets
    bool falsified = false;
    {
        const StepTimer timer(stats_, "falsify_seconds");
        falsified = aux_falsify(xi, ri, ci, art, excluded);
    }
    if (falsified) {
        step.found = true;
        return step;
    }
    if (aux_late()) {
        return step;
    }
    if (o_.refinement_method == "naive") {
        step.children = aux_naive_children(xi, ri, ci, si, art);
        return step;
    }
    // 3. the split and ReLU constraints, 4. the refinement of every child
    SplitRows split;
    std::pair<Tensor, Tensor> relu_rows;
    {
        const StepTimer timer(stats_, "constraints_seconds");
        split = aux_split_constraints(xi, ri, ci, si, art);
        relu_rows = aux_relu_constraints(si, art);
    }
    auto [children, n_empty, n_nonfinite] =
        aux_refine(ci, si, art, excluded, split, relu_rows.first, relu_rows.second);
    if (timed_out_) {
        return step;
    }
    step.empty_children = n_empty;
    step.verified += n_empty;
    step.nonfinite_children = n_nonfinite;
    // the point sets are checked and stay in the queue (a point not confirmed is not verified)
    const std::vector<int64_t> point = priv_where(children.r.equal(children.r.zeros_like()).all(1));
    if (!point.empty()) {
        if (priv_check_points(*problem_, children.x.take(point, 0), children.cases.take(point, 0),
                              *found_)) {
            step.found = true;
            return step;
        }
        step.point_children = int64_t(point.size());
    }
    step.children = children;
    return step;
}


// The artifacts -----------------------------------------------------------------------------------

Artifacts ConZonotopeBounding::aux_artifacts(const Tensor &xi, const Tensor &ri,
                                             const Tensor &si) const {
    const ZonoNet &net = *net_;
    // which heuristics run, and what they read
    std::vector<std::string> names = {
        aux_heuristic_or_none(o_.input_split_heuristic, o_.num_dimensions > 0),
        aux_heuristic_or_none(o_.neuron_split_heuristic, o_.num_neuron_splits > 0),
        aux_heuristic_or_none(o_.relu_constraint_heuristic, n_relu_ > 0),
        aux_heuristic_or_none(o_.input_generator_heuristic, net.q0 < net.n0)};
    // the sensitivity orders the slots of a layer with some but not all neurons in one
    bool orders = false;
    for (std::size_t k = 0; k < net.slots.size(); ++k) {
        orders = orders || (net.slots[k] > 0 && net.slots[k] < net.widths[k]);
    }
    bool need_sens =
        o_.bab_falsification_method == "fgsm" ||
        (o_.approx_error_order == "sensitivity*length" && net.interval_center && orders);
    bool need_grad = false;
    for (const std::string &name : names) {
        if (name.empty()) {
            continue;
        }
        need_sens = need_sens || heuristic(name).sens;
        need_grad = need_grad || heuristic(name).grad;
    }
    // the sensitivity, the input zonotope, the recorded propagation, the gradients
    Artifacts art;
    if (need_sens) {
        art.sens = net.sensitivity(xi);
        art.has_sens = true;
    }
    const Tensor dims = net.q0 < net.n0 ? aux_input_dims(xi, ri, art) : Tensor();
    art.in = net.input_zonotope(xi, ri, dims);
    art.out = net.forward(art.in.c, art.in.dr, art.in.G, si,
                          art.has_sens ? &art.sens.layer_sum : nullptr, true);
    if (need_grad) {
        const StepTimer timer(stats_, "gradient_seconds");
        art.input_grad = priv_frad_gradients(art.out, art.in, net, si, o_.exact_backprop);
    }
    return art;
}

Tensor ConZonotopeBounding::aux_input_dims(const Tensor &xi, const Tensor &ri,
                                           const Artifacts &art) const {
    // CORA's input_generator_heuristic: the q0 input dimensions that get a generator
    const std::string &name = o_.input_generator_heuristic;
    HeuristicInputs in{xi - ri, xi + ri, ri, art.has_sens ? art.sens.input : Tensor(), Tensor()};
    if (heuristic(name).grad) {
        in.grad = aux_interval_gradient(*net_, xi, ri);
    }
    const Tensor h = priv_compute_heuristic(name, in, Tensor(), 0, false);
    return h.argsort(1, true).slice(1, 0, net_->q0);
}

std::pair<Tensor, Tensor>
ConZonotopeBounding::aux_zonotack_candidates(const Tensor &cx, const Tensor &Gx,
                                             const ZonoPropagation &out, const Tensor &cases,
                                             const Tensor &excluded) const {
    const int64_t B = cx.shape()[0], q0 = net_->q0, n0 = net_->n0;
    // beta = -sign(A_i G_y) on the input factors, the input point c_x + G_x beta per row
    const Tensor AG = out.G.slice(1, 0, q0).matmul(AT_).permute_dims({0, 2, 1});
    const Tensor x = cx.expand_dims(1) + AG.sign().negative().matmul(Gx);
    const Tensor use = (1.0 - excluded).expand_dims(-1).multiply(real_row_.expand_dims(0));
    const std::vector<int64_t> rows = priv_where(use);
    return {x.reshape({B * P_ * K_, n0}).take(rows, 0), cases.take(priv_rows_of(rows, P_ * K_), 0)};
}


// Falsification -----------------------------------------------------------------------------------

bool ConZonotopeBounding::aux_falsify(const Tensor &xi, const Tensor &ri, const Tensor &ci,
                                      const Artifacts &art, const Tensor &excluded) {
    const std::string &method = o_.bab_falsification_method;
    if (method == "zonotack") {
        const auto [x, cases] = aux_zonotack_candidates(art.in.c, art.in.G, art.out, ci, excluded);
        return priv_check_points(*problem_, x, cases, *found_);
    }
    if (method == "center") {
        return priv_check_points(*problem_, xi, ci, *found_);
    }
    {
        // "fgsm" (validate admits no other): per row of the case's polytopes, xi + ri sign(-A_i S)
        const int64_t B = xi.shape()[0], n0 = net_->n0;
        const Tensor dy = AT_.matrix_transpose().matmul(art.sens.jacobian).negative();
        const Tensor x = xi.expand_dims(1) + ri.expand_dims(1).multiply(dy.sign());
        const Tensor mine = ci.expand_dims(1).equal(poly_case_.expand_dims(0));
        const std::vector<int64_t> rows =
            priv_where(mine.expand_dims(-1).multiply(real_row_.expand_dims(0)));
        return priv_check_points(*problem_, x.reshape({B * P_ * K_, n0}).take(rows, 0),
                                 ci.take(priv_rows_of(rows, P_ * K_), 0), *found_);
    }
}


// The constraints ---------------------------------------------------------------------------------

SplitRows ConZonotopeBounding::aux_split_constraints(const Tensor &xi, const Tensor &ri,
                                                     const Tensor &ci, const Tensor &si,
                                                     const Artifacts &art) const {
    const ZonoNet &net = *net_;
    const int64_t B = xi.shape()[0], q = net.q, pieces = o_.num_splits;
    std::vector<Tensor> rows, offsets, ids, dummy, raises;
    // the neuron splits: the best k neurons of all layers by the heuristic
    if (o_.num_neuron_splits > 0 && pieces > 1) {
        const int64_t k = o_.num_neuron_splits;
        std::vector<Tensor> scores;
        for (const ZonoLayerRecord &rec : art.out.layers) {
            const HeuristicInputs in{
                rec.l, rec.u, rec.er,
                art.has_sens ? art.sens.layer_max[std::size_t(rec.index)] : Tensor(), rec.grad};
            scores.push_back(
                priv_compute_heuristic(o_.neuron_split_heuristic, in, si, rec.first_id, true));
        }
        scores.push_back(xi.full_like({B, k}, -1.0));
        const Tensor all = Tensor::concat(scores, 1);
        const Tensor top = heuristic(o_.neuron_split_heuristic).look_ahead
                               ? aux_look_ahead(xi, ri, ci, si, art, all, k)
                               : all.topk(k, 1).second;
        // the chosen neurons in the tests' record
        if (ZonotackTrace *trace = aux_trace()) {
            std::vector<int64_t> widths;
            widths.reserve(art.out.layers.size());
            for (const ZonoLayerRecord &rec : art.out.layers) {
                widths.push_back(rec.l.shape()[1]);
            }
            aux_record(trace->choices.splits, top, widths);
        }
        // the generator column, the pieces and the id of each chosen neuron, layer by layer
        Tensor R = xi.zeros_like({B, k, q}), off = xi.zeros_like({B, k, pieces - 1});
        Tensor nid = xi.zeros_like({B, k}), raise = nid;
        // each layer's share of the chosen neurons
        int64_t start = 0;
        for (const ZonoLayerRecord &rec : art.out.layers) {
            const int64_t n = rec.l.shape()[1];
            const Tensor inside = top.greater_equal(top.full_like({1}, double(start)))
                                      .multiply(top.less(top.full_like({1}, double(start + n))));
            const Tensor j = (top - double(start)).clip(0.0, double(n - 1));
            R = Tensor::where(inside.expand_dims(-1), aux_pad(aux_columns(rec.G_in, j), q), R);
            const Tensor pieces_at =
                aux_pieces_offsets(aux_at(rec.l, j), aux_at(rec.u, j), aux_at(rec.c_in, j), pieces,
                                   o_.neuron_split_position);
            off = Tensor::where(inside.expand_dims(-1), pieces_at, off);
            std::tie(nid, raise) =
                priv_remember_splits(nid, raise, inside, j, rec.dr_in, rec.first_id, pieces,
                                     o_.remember_point_splits_only);
            start += n;
        }
        rows.push_back(R);
        offsets.push_back(off);
        ids.push_back(nid);
        raises.push_back(raise);
        dummy.push_back(top.greater_equal(top.full_like({1}, double(start))));
    }
    // the input splits: the best input generators, cut at equal distances in [-1, 1]
    if (o_.num_dimensions > 0 && pieces > 1) {
        const int64_t nd = std::min(o_.num_dimensions, net.q0);
        const Tensor &dims = art.in.dims;
        const Tensor x = aux_at(xi, dims), r = aux_at(ri, dims);
        const HeuristicInputs in{x - r, x + r, r,
                                 art.has_sens ? aux_at(art.sens.input, dims) : Tensor(),
                                 art.input_grad};
        const Tensor top = priv_compute_heuristic(o_.input_split_heuristic, in, Tensor(), 0, false)
                               .topk(nd, 1)
                               .second;
        if (ZonotackTrace *trace = aux_trace()) {
            aux_record(trace->choices.splits, top, {});
        }
        // the cuts of [-1, 1] into equal pieces
        std::vector<double> cuts;
        for (int64_t i = 1; i < pieces; ++i) {
            cuts.push_back(-1.0 + double(i) * (2.0 / double(pieces)));
        }
        rows.push_back(priv_onehot(top, q));
        offsets.push_back(
            Tensor::like(xi, cuts, {1, 1, pieces - 1}).broadcast_to({B, nd, pieces - 1}));
        ids.push_back(xi.zeros_like({B, nd}));
        raises.push_back(xi.zeros_like({B, nd}));
        dummy.push_back(xi.zeros_like({B, nd}));
    }
    // no split: no rows
    if (rows.empty()) {
        return {xi.zeros_like({B, 0, q}), xi.zeros_like({B, 0, std::max<int64_t>(pieces - 1, 1)}),
                xi.zeros_like({B, 0}), xi.zeros_like({B, 0}), xi.zeros_like({B, 0})};
    }
    return {Tensor::concat(rows, 1), Tensor::concat(offsets, 1), Tensor::concat(ids, 1),
            Tensor::concat(dummy, 1), Tensor::concat(raises, 1)};
}


std::pair<Tensor, Tensor> ConZonotopeBounding::aux_relu_constraints(const Tensor &si,
                                                                    const Artifacts &art) const {
    const ZonoNet &net = *net_;
    std::vector<const ZonoLayerRecord *> recs;
    for (const ZonoLayerRecord &rec : art.out.layers) {
        if (net.activations[std::size_t(rec.index)] == Activation::relu) {
            recs.push_back(&rec);
        }
    }
    if (n_relu_ == 0 || recs.empty()) {
        return {};
    }
    const int64_t B = art.out.c.shape()[0], q = net.q;
    // the top neurons of the heuristic over all ReLU layers
    std::vector<Tensor> scores;
    for (const ZonoLayerRecord *rec : recs) {
        const HeuristicInputs in{
            rec->l, rec->u, rec->er,
            art.has_sens ? art.sens.layer_max[std::size_t(rec->index)] : Tensor(), rec->grad};
        scores.push_back(
            priv_compute_heuristic(o_.relu_constraint_heuristic, in, si, rec->first_id, true));
    }
    scores.push_back(art.out.c.full_like({B, n_relu_}, -1.0));
    const Tensor score = Tensor::concat(scores, 1);
    const int64_t k = std::min(n_relu_, score.shape()[1]);
    const Tensor top = score.topk(k, 1).second;
    if (ZonotackTrace *trace = aux_trace()) {
        std::vector<int64_t> widths;
        widths.reserve(recs.size());
        for (const ZonoLayerRecord *rec : recs) {
            widths.push_back(rec->l.shape()[1]);
        }
        aux_record(trace->choices.relu_neurons, top, widths);
    }
    Tensor A1 = top.zeros_like({B, k, q}), A2 = A1, b1 = top.zeros_like({B, k}), b2 = b1;
    // relu_constraint_faces "triangle" adds the chord above each crossing neuron
    const bool triangle = o_.relu_constraint_faces == "triangle";
    Tensor A3 = A1, b3 = b1;
    int64_t start = 0;
    for (const ZonoLayerRecord *rec : recs) {
        const int64_t n = rec->l.shape()[1];
        const Tensor inside = top.greater_equal(top.full_like({1}, double(start)))
                                  .multiply(top.less(top.full_like({1}, double(start + n))));
        const Tensor j = (top - double(start)).clip(0.0, double(n - 1));
        // ReLU(x) >= 0 and ReLU(x) >= x as rows on the factors of the output and the input
        const Tensor go = aux_pad(aux_columns(rec->G_out, j).negative(), q);
        const Tensor gi = aux_pad(aux_columns(rec->G_in, j), q);
        const Tensor co_u = rec->dr_out.defined() ? aux_at(rec->c_out, j) + aux_at(rec->dr_out, j)
                                                  : aux_at(rec->c_out, j);
        const Tensor ci_l = rec->dr_in.defined() ? aux_at(rec->c_in, j) - aux_at(rec->dr_in, j)
                                                 : aux_at(rec->c_in, j);
        const Tensor hit = inside.expand_dims(-1);
        A1 = Tensor::where(hit, go, A1);
        A2 = Tensor::where(hit, go + gi, A2);
        b1 = Tensor::where(inside, co_u, b1);
        b2 = Tensor::where(inside, co_u - ci_l, b2);
        if (triangle) {
            // ReLU(x) <= s x + o on a crossing neuron, s = u / (u - l), o priv_relu_chord_offset
            const auto [lc, uc] = net.clamp(rec->first_id, rec->l, rec->u, si);
            const Tensor l = aux_at(lc, j), u = aux_at(uc, j);
            const Tensor cross =
                inside.multiply(l.less(l.zeros_like())).multiply(u.greater(u.zeros_like()));
            const Tensor slope = u.divide((u - l).maximum(numerics::kTiny));
            const Tensor gs = aux_pad(aux_columns(rec->G_in, j), q).multiply(slope.expand_dims(-1));
            Tensor b = slope.multiply(aux_at(rec->c_in, j)) + priv_relu_chord_offset(l, u, slope) -
                       aux_at(rec->c_out, j);
            if (rec->dr_out.defined()) {
                b = b + aux_at(rec->dr_out, j);
            }
            if (rec->dr_in.defined()) {
                b = b + slope.multiply(aux_at(rec->dr_in, j));
            }
            A3 = Tensor::where(cross.expand_dims(-1), go.negative() - gs, A3);
            b3 = Tensor::where(cross, b, b3);
        }
        start += n;
    }
    if (triangle) {
        return aux_compact(Tensor::concat({A1, A2, A3}, 1), Tensor::concat({b1, b2, b3}, 1));
    }
    return aux_compact(Tensor::concat({A1, A2}, 1), Tensor::concat({b1, b2}, 1));
}


// The refinement ----------------------------------------------------------------------------------

std::tuple<Children, int64_t, int64_t>
ConZonotopeBounding::aux_refine(const Tensor &ci, const Tensor &si, const Artifacts &art,
                                const Tensor &excluded, const SplitRows &split, const Tensor &At,
                                const Tensor &bt) {
    const ZonoNet &net = *net_;
    const int64_t B = ci.shape()[0], ps = split.rows.shape()[1], q = net.q, q0 = net.q0;
    const int64_t pieces = split.offsets.shape()[2] + 1;
    // every combination of pieces (the last split fastest): its rows, ids and duplicate flag
    int64_t H = 1;
    for (int64_t s = 0; s < ps; ++s) {
        H *= pieces;
    }
    const Tensor nan = split.offsets.full_like({B, ps, 1}, kNaN);
    const Tensor padded = Tensor::concat({nan, split.offsets, nan}, 2);
    std::vector<Tensor> Cs, ds, idss, dups;
    for (int64_t h = 0; h < H; ++h) {
        std::vector<double> t(static_cast<std::size_t>(ps), 0.0), t1 = t, side = t;
        for (int64_t s = ps - 1, rest = h; s >= 0; --s, rest /= pieces) {
            t[std::size_t(s)] = double(rest % pieces);
        }
        for (int64_t s = 0; s < ps; ++s) {
            t1[std::size_t(s)] = t[std::size_t(s)] + 1;
            side[std::size_t(s)] = t[std::size_t(s)] == 0 ? 1.0 : -1.0;
        }
        // the bounds of the piece: x >= lower and x <= upper (NaN: none)
        const Tensor lo = padded.take_along_axis(Tensor::like(padded, t, {1, ps, 1}), 2);
        const Tensor hi = padded.take_along_axis(Tensor::like(padded, t1, {1, ps, 1}), 2);
        // a row whose raise overflowed (or is NaN) bounds nothing
        const Tensor up = split.raise.expand_dims(-1);
        const Tensor lower = Tensor::where(up.isfinite(), lo, nan);
        const Tensor upper = Tensor::where(up.isfinite(), hi, nan);
        const Tensor zero = split.rows.zeros_like();
        const Tensor lo_row = Tensor::where(lower.isnan(), zero, split.rows.negative());
        const Tensor up_row = Tensor::where(upper.isnan(), zero, split.rows);
        Cs.push_back(Tensor::stack({lo_row, up_row}, 2).reshape({B, 2 * ps, q}));
        const Tensor none = lower.zeros_like();
        ds.push_back(
            Tensor::stack({Tensor::where(lower.isnan(), none, lower.negative() + up).squeeze(-1),
                           Tensor::where(upper.isnan(), none, upper + up).squeeze(-1)},
                          2)
                .reshape({B, 2 * ps}));
        // the signed ids of the two-piece splits, and the duplicates of dummy ones
        const Tensor sides = Tensor::like(split.ids, side, {1, ps});
        idss.push_back(split.ids.multiply(sides));
        const Tensor later =
            Tensor::like(split.dummy, t, {1, ps}).greater(split.dummy.zeros_like({1, ps}));
        dups.push_back(ps > 0 ? split.dummy.multiply(later).any(1) : split.dummy.zeros_like({B}));
    }
    const Tensor C_all = Tensor::stack(Cs, 1).reshape({B * H, 2 * ps, q});
    const Tensor d_all = Tensor::stack(ds, 1).reshape({B * H, 2 * ps});
    const Tensor ids_all = Tensor::stack(idss, 1).reshape({B * H, ps});
    // the children kept: all but a dummy split's duplicate
    const std::vector<int64_t> keep = priv_where((1.0 - Tensor::stack(dups, 1)).reshape({B * H}));
    const std::vector<int64_t> parent = priv_rows_of(keep, H);
    Tensor C = C_all.take(keep, 0), d = d_all.take(keep, 0);
    if (At.defined()) {
        C = Tensor::concat({C, At.take(parent, 0)}, 1);
        d = Tensor::concat({d, bt.take(parent, 0)}, 1);
    }
    // the input and output sets, cases, splits and sensitivities of the children
    const int64_t n_ch = int64_t(parent.size());
    Tensor cx = art.in.c.take(parent, 0), Gx = art.in.G.take(parent, 0);
    const Tensor drx = art.in.dr.defined() ? art.in.dr.take(parent, 0) : Tensor();
    const Tensor cases = ci.take(parent, 0);
    const Tensor splits = aux_cat_splits(si.take(parent, 0), ids_all.take(keep, 0), true);
    std::vector<Tensor> layer_sens;
    if (art.has_sens) {
        for (const Tensor &s : art.sens.layer_sum) {
            layer_sens.push_back(s.defined() ? s.take(parent, 0) : Tensor());
        }
    }
    Tensor cy = art.out.c.take(parent, 0), Gy = art.out.G.take(parent, 0);
    Tensor dry = art.out.dr.defined() ? art.out.dr.take(parent, 0) : Tensor();
    // the members: (child, polytope) for the polytopes the parent did not exclude
    std::vector<int64_t> member = priv_where(1.0 - excluded.take(parent, 0));
    // the children still refined (act, ascending) and the input sets of those that are done
    std::vector<int64_t> act(static_cast<std::size_t>(n_ch));
    for (int64_t i = 0; i < n_ch; ++i) {
        act[std::size_t(i)] = i;
    }
    // per child: 1 empty, 2 its bounds are not a number (aux_bound_children)
    std::vector<double> state(static_cast<std::size_t>(n_ch), 0.0);
    Tensor cx_all = cx, Gx_all = Gx;
    Tensor splits_a = splits, drx_a = drx;
    const bool has_rows = C.shape()[1] > 0;
    for (int64_t it = 1; it < o_.refinement_max_iter && !act.empty(); ++it) {
        if (aux_late()) {
            return {};
        }
        std::tuple<Tensor, Tensor, Tensor> bounds;
        {
            const StepTimer timer(stats_, "fourier_motzkin_seconds");
            bounds = aux_bound_children(cy, Gy, dry, C, d, member, int64_t(act.size()));
        }
        const auto &[bl, bu, child_state] = bounds;
        if (timed_out_) {
            return {};
        }
        const Tensor bc = (bu + bl) * 0.5, br = (bu - bl) * 0.5;
        // the input set and the rows to the new interval (aux_scaleAndOffsetZonotope)
        const Tensor bc0 = bc.slice(1, 0, q0), br0 = br.slice(1, 0, q0);
        cx = cx + bc0.expand_dims(1).matmul(Gx).squeeze(1);
        Gx = Gx.multiply(br0.expand_dims(-1));
        if (has_rows) {
            // d - C beta_c over all factors (the error factors' rows are real at the first pass)
            d = d - C.matmul(bc.expand_dims(-1)).squeeze(-1);
            C = C.multiply(br.expand_dims(1));
            if (q > q0) {
                // every pass: the rows keep the input factors, the error factors' share in d
                d = d + C.slice(2, q0, q).abs().sum(2);
                C = Tensor::concat({C.slice(2, 0, q0), C.slice(2, q0, q).zeros_like()}, 2);
            }
        }
        // an empty child is verified, one that is not a number stays open, whatever comes later
        const std::vector<double> gone = child_state.data();
        for (std::size_t i = 0; i < act.size(); ++i) {
            if (gone[i] > 0) {
                state[std::size_t(act[i])] = gone[i];
            }
        }
        if (it + 1 >= o_.refinement_max_iter) {
            break;
        }
        // done: a child with a state, or one moved by at most refinement_min_move (0: not)
        const double tol = o_.refinement_min_move;
        const std::vector<double> same =
            tol > 0
                ? bc0.abs()
                      .less_equal(bc0.full_like(bc0.shape(), tol))
                      .multiply(br0.greater_equal(br0.full_like(br0.shape(), 1.0 - tol)))
                      .all(1)
                      .data()
                : bc0.equal(bc0.zeros_like()).multiply(br0.equal(br0.ones_like())).all(1).data();
        std::vector<int64_t> stay, done;
        for (std::size_t i = 0; i < act.size(); ++i) {
            (gone[i] > 0 || same[i] > 0 ? done : stay).push_back(int64_t(i));
        }
        if (!done.empty()) {
            // their input sets are final
            std::vector<int64_t> at;
            at.reserve(done.size());
            for (const int64_t i : done) {
                at.push_back(act[std::size_t(i)]);
            }
            cx_all = priv_put_rows(cx_all, at, cx.take(done, 0));
            Gx_all = priv_put_rows(Gx_all, at, Gx.take(done, 0));
            if (stay.empty()) {
                act.clear();
                break;
            }
            // the rest only: their sets, rows, members, splits and sensitivities
            std::vector<int64_t> pos(act.size(), -1), next;
            for (std::size_t j = 0; j < stay.size(); ++j) {
                pos[std::size_t(stay[j])] = int64_t(j);
                next.push_back(act[std::size_t(stay[j])]);
            }
            // their members, renumbered, then their tensors
            std::vector<int64_t> kept;
            for (const int64_t m : member) {
                if (const int64_t j = pos[std::size_t(m / P_)]; j >= 0) {
                    kept.push_back(j * P_ + m % P_);
                }
            }
            member = kept;
            act = next;
            cx = cx.take(stay, 0);
            Gx = Gx.take(stay, 0);
            if (has_rows) {
                C = C.take(stay, 0);
                d = d.take(stay, 0);
            }
            splits_a = splits_a.take(stay, 0);
            if (drx_a.defined()) {
                drx_a = drx_a.take(stay, 0);
            }
            for (Tensor &s : layer_sens) {
                if (s.defined()) {
                    s = s.take(stay, 0);
                }
            }
        }
        // the refined input set through the network again
        const StepTimer timer(stats_, "refine_forward_seconds");
        const ZonoPropagation prop =
            net.forward(cx, drx_a, Gx, splits_a, art.has_sens ? &layer_sens : nullptr, false);
        cy = prop.c;
        Gy = prop.G;
        dry = prop.dr;
    }
    if (!act.empty()) {
        cx_all = priv_put_rows(cx_all, act, cx);
        Gx_all = priv_put_rows(Gx_all, act, Gx);
    }
    (*stats_)["refined_children"] += double(n_ch);
    // the intervals of the refined input sets
    Tensor rad = Gx_all.abs().sum(1);
    if (drx.defined()) {
        rad = rad + drx;
    }
    const Tensor lo = cx_all - rad, hi = cx_all + rad;
    const std::vector<double> crossed = lo.greater(hi).any(1).data(),
                              finite = lo.isfinite().multiply(hi.isfinite()).all(1).data();
    // empty or crossed: verified; not finite: open, and dropped, its parent would give it again
    std::vector<int64_t> live;
    int64_t n_empty = 0, n_nonfinite = 0;
    for (std::size_t i = 0; i < state.size(); ++i) {
        if (state[i] == 1 || crossed[i] > 0) {
            ++n_empty;
        } else if (state[i] > 0 || finite[i] == 0) {
            ++n_nonfinite;
        } else {
            live.push_back(int64_t(i));
        }
    }
    Children out{((hi + lo) * 0.5).take(live, 0), ((hi - lo) * 0.5).take(live, 0),
                 cases.take(live, 0), splits.take(live, 0)};
    return {out, n_empty, n_nonfinite};
}

std::tuple<Tensor, Tensor, Tensor>
ConZonotopeBounding::aux_bound_children(const Tensor &cy, const Tensor &Gy, const Tensor &dry,
                                        const Tensor &C, const Tensor &d,
                                        const std::vector<int64_t> &member, int64_t children) {
    const int64_t q = net_->q, rows = K_ + C.shape()[1], M = int64_t(member.size());
    const FmOrder order =
        o_.fourier_motzkin_order == "coralean" ? FmOrder::coralean : FmOrder::cora;
    // the members in chunks that the memory budget holds
    const int64_t chunk = std::max<int64_t>(1, problem_->memory_budget / (8 * 8 * rows * q));
    std::vector<Tensor> lows, ups;
    for (int64_t s = 0; s < M; s += chunk) {
        if (aux_late()) {
            return {};
        }
        std::vector<int64_t> mc, mp;
        for (int64_t i = s; i < std::min(M, s + chunk); ++i) {
            mc.push_back(member[std::size_t(i)] / P_);
            mp.push_back(member[std::size_t(i)] % P_);
        }
        // the unsafe outputs A y <= b of the polytope as rows on the factors (Prop. 2)
        const Tensor Ap = A_.take(mp, 0), cym = cy.take(mc, 0);
        const Tensor Cu = Ap.matmul(Gy.take(mc, 0).matrix_transpose());
        Tensor du =
            b_.take(mp, 0) - Ap.matmul(cym.expand_dims(-1)).squeeze(-1) + o_.verified_margin;
        if (dry.defined()) {
            du = du + abs_a_.take(mp, 0).matmul(dry.take(mc, 0).expand_dims(-1)).squeeze(-1);
        }
        du = Tensor::where(real_row_.take(mp, 0), du, du.full_like(du.shape(), kInf));
        const Tensor Am = Tensor::concat({Cu, C.take(mc, 0)}, 1);
        const Tensor bm = Tensor::concat({du, d.take(mc, 0)}, 1);
        const int64_t m = int64_t(mc.size());
        // a row beyond the float range bounds nothing: NaN, also the hull, so never empty
        const Tensor usable = Am.abs_sum()
                                  .squeeze(-1)
                                  .isfinite()
                                  .multiply(bm.greater(bm.full_like({1}, -kInf)))
                                  .all(1, true);
        auto [bl, bu] =
            priv_fourier_motzkin(Am, bm, Am.full_like({m, q}, -1.0), Am.full_like({m, q}, 1.0),
                                 o_.polytope_bound_approx_max_iter, order, 0.0);
        const Tensor crossed = bl.greater(bu).any(1, true);
        const Tensor nan = bl.full_like(bl.shape(), kNaN);
        lows.push_back(
            Tensor::where(usable, Tensor::where(crossed, bl.full_like(bl.shape(), kInf), bl), nan));
        ups.push_back(Tensor::where(
            usable, Tensor::where(crossed, bu.full_like(bu.shape(), -kInf), bu), nan));
    }
    // the hull of each child's members (min and max keep NaN), an absent one the empty interval
    const Tensor &like = cy;
    lows.push_back(like.full_like({1, q}, kInf));
    ups.push_back(like.full_like({1, q}, -kInf));
    std::vector<int64_t> slot(std::size_t(children * P_), M);
    for (int64_t i = 0; i < M; ++i) {
        slot[std::size_t(member[std::size_t(i)])] = i;
    }
    const Tensor bl = Tensor::concat(lows, 0).take(slot, 0).reshape({children, P_, q}).min(1);
    const Tensor bu = Tensor::concat(ups, 0).take(slot, 0).reshape({children, P_, q}).max(1);
    const Tensor empty = bl.greater(bu).any(1);
    const Tensor hit = empty.expand_dims(-1);
    const Tensor low = Tensor::where(hit, bl.zeros_like(), bl);
    const Tensor up = Tensor::where(hit, bu.zeros_like(), bu);
    // the state of each child: 1 empty, 2 not a number
    return {low, up, empty + (low + up).isnan().any(1) * 2.0};
}


// The naive refinement ----------------------------------------------------------------------------

Children ConZonotopeBounding::aux_naive_children(const Tensor &xi, const Tensor &ri,
                                                 const Tensor &ci, const Tensor &si,
                                                 const Artifacts &art) const {
    // CORA's 'naive': each interval split along num_dimensions dimensions into num_splits pieces
    Tensor x = xi, r = ri, cases = ci;
    Tensor sens = art.has_sens ? art.sens.input : Tensor(), grad;
    if (art.input_grad.defined()) {
        grad = priv_onehot(art.in.dims, net_->n0).multiply(art.input_grad.expand_dims(-1)).sum(1);
    }
    const int64_t k = o_.num_splits, n0 = net_->n0;
    for (int64_t step = 0; step < std::min(o_.num_dimensions, n0); ++step) {
        const HeuristicInputs in{x - r, x + r, r, sens, grad};
        const Tensor dim = priv_compute_heuristic(o_.input_split_heuristic, in, Tensor(), 0, false)
                               .argmax(1, true);
        const Tensor hot = priv_onehot(dim, n0).squeeze(1);
        const Tensor base = x - r, width = r / double(k);
        std::vector<Tensor> xs, rs;
        for (int64_t p = 0; p < k; ++p) {
            xs.push_back(Tensor::where(hot, base + width * double(2 * p + 1), x));
            rs.push_back(Tensor::where(hot, width, r));
        }
        // the pieces of each interval next to each other
        const int64_t N = x.shape()[0];
        std::vector<int64_t> each;
        for (int64_t i = 0; i < N; ++i) {
            for (int64_t p = 0; p < k; ++p) {
                each.push_back(i);
            }
        }
        x = Tensor::stack(xs, 1).reshape({N * k, n0});
        r = Tensor::stack(rs, 1).reshape({N * k, n0});
        cases = cases.take(each, 0);
        if (sens.defined()) {
            sens = sens.take(each, 0);
        }
        if (grad.defined()) {
            grad = grad.take(each, 0);
        }
    }
    const int64_t n = x.shape()[0] / std::max<int64_t>(1, xi.shape()[0]);
    std::vector<int64_t> each;
    for (int64_t i = 0; i < xi.shape()[0]; ++i) {
        for (int64_t p = 0; p < n; ++p) {
            each.push_back(i);
        }
    }
    return {x, r, cases, si.take(each, 0)};
}


// The attack --------------------------------------------------------------------------------------

bool ConZonotopeBounding::zonotack_attack(NnProblem &problem, AttackResult &found) {
    prepare(problem);
    net_->deadline = problem.deadline;
    found_ = &found;
    const Tensor x = (problem.outer_lo + problem.outer_hi) * 0.5;
    const Tensor r = (problem.outer_hi - problem.outer_lo) * 0.5;
    const Tensor cases = problem.box_case;
    const ZonoInput in = net_->input_zonotope(x, r);
    const ZonoPropagation out = net_->forward(in.c, in.dr, in.G, Tensor(), nullptr, false);
    const auto [cand, ccase] =
        aux_zonotack_candidates(in.c, in.G, out, cases, aux_excluded(out, cases));
    found.iterations = 1;
    found.evaluations = cand.shape()[0];
    return priv_check_points(problem, cand, ccase, found);
}

namespace {

/// The falsification method 'zonotack' as an attack: the unrefined candidates, one round.
class ZonotackAttack : public Attack {
  public:
    explicit ZonotackAttack(const NnVerifyOptions &o) : o_(o) {}
    AttackResult run(NnProblem &problem, double, int64_t) override {
        AttackResult result;
        ConZonotopeBounding(o_).zonotack_attack(problem, result);
        return result;
    }

  private:
    NnVerifyOptions o_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

// The parts the files of the bounding share -------------------------------------------------------

// the tensor x with its rows at the sorted indices `rows` replaced by those of v.
Tensor priv_put_rows(const Tensor &x, const std::vector<int64_t> &rows, const Tensor &v) {
    // 1. the rows not replaced
    const std::vector<int64_t> others = aux_rest(x.shape()[0], rows);
    // 2. the replaced rows first, then the others
    std::vector<int64_t> order = rows;
    order.insert(order.end(), others.begin(), others.end());
    // 3. where each row of that order goes back
    std::vector<int64_t> inverse(order.size());
    // 4. the position of each row in that order
    for (std::size_t i = 0; i < order.size(); ++i) {
        inverse[std::size_t(order[i])] = int64_t(i);
    }
    // 5. the replacement rows, then the others, put back in their places
    return Tensor::concat({v, x.take(others, 0)}, 0).take(inverse, 0);
}

// the flat indices of the set entries of a 0/1 tensor.
std::vector<int64_t> priv_where(const Tensor &mask) { return mask.nonzero(); }

// the one-hot rows (..., k, n) of the indices idx (..., k).
Tensor priv_onehot(const Tensor &idx, int64_t n) {
    // 1. the indices equal to each column index
    return idx.expand_dims(-1).equal(idx.arange_like(n).reshape({1, 1, n}));
}


// The tests' record and the registry -------------------------------------------------------------

void priv_trace_zonotack(ZonotackTrace *trace) { aux_trace() = trace; }

void priv_register_zonotack() {
    // 1. the bounding by a conzonotope
    register_bounding("conzonotope", [](const NnVerifyOptions &o) {
        return std::make_unique<ConZonotopeBounding>(o);
    });
    // 2. the zonotope bounding with slopes
    priv_register_zonotope_alpha();
    // 3. the attack by zonotopes
    register_attack("zonotack",
                    [](const NnVerifyOptions &o) { return std::make_unique<ZonotackAttack>(o); });
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
