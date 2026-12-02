// priv_verify_zonotack - CORA's verify (ICLR 2026, Algorithm 1): latent-space zonotopes, batched
//
// The bounding "conzonotope". Per batch of input boxes: 1. the output zonotope excludes a polytope
// when a row's lower bound exceeds verified_margin (Eq. 8); 2. bab_falsification_method: per row
// of each open polytope the input point of the output's vertex least in it, beta = -sign(A_i G_y)
// on the input factors ("zonotack", Eq. 9), "center" or "fgsm"; 3. input splits, neuron splits and
// the ReLU rows ReLU(x) >= 0, ReLU(x) >= x on the factors, chosen by the heuristics, every
// combination of pieces a child; 4. Prop. 2 per child: the unsafe outputs and the child's rows as
// factor constraints, bounded by Fourier-Motzkin, the hull over the polytopes, the input rescaled
// to that box and propagated again (refinement_max_iter - 1 times). An empty child is verified.
// The three repairs of CORA's unsound steps are options (on): project_stale_factors,
// drop_dummy_duplicates, remember_point_splits_only (docs/nn_verification.md). Out of memory:
// fewer ReLU rows, then half the batch (CORA's catch); the ReLU splits' root net, a smaller one.
// Phase 2 adds to the check zonotope-alpha's slopes, CROWN's bound and the dual certificate.
//
// See also: priv_zono_batch.h, priv_verify.h, docs/nn_verification.md
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/global/error.h"
#include "global/tensor/device_memory.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <tuple>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kMiB = 1048576.0;
/// The share of a device's free memory that a budget may take (the rest: the allocator's slack).
constexpr double kFreeShare = 0.9;
/// The interval gradient's smallest input of 1 / x (a heuristic: 1 / x^2 stays finite in float32).
constexpr double kInversePositive = numerics::kInverseFloor;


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

/// The tensor x with its rows at the sorted indices `rows` replaced by those of v.
Tensor aux_put_rows(const Tensor &x, const std::vector<int64_t> &rows, const Tensor &v) {
    const std::vector<int64_t> others = aux_rest(x.shape()[0], rows);
    std::vector<int64_t> order = rows;
    order.insert(order.end(), others.begin(), others.end());
    std::vector<int64_t> inverse(order.size());
    for (std::size_t i = 0; i < order.size(); ++i) inverse[std::size_t(order[i])] = int64_t(i);
    return Tensor::concat({v, x.take(others, 0)}, 0).take(inverse, 0);
}

/// The flat indices of the set entries of a 0/1 tensor.
std::vector<int64_t> aux_where(const Tensor &mask) { return mask.nonzero(); }

/// The rows (..., k) of a (..., n) tensor at the indices (..., k), and the columns j of the
/// generator rows (B, q, n) as rows (B, k, q).
Tensor aux_at(const Tensor &x, const Tensor &j) { return x.take_along_axis(j, 1); }
Tensor aux_columns(const Tensor &G, const Tensor &j) {
    return G.take_along_axis(j.expand_dims(1), 2).permute_dims({0, 2, 1});
}

/// The rows (B, k, qi) padded with zero columns to q.
Tensor aux_pad(const Tensor &R, int64_t q) {
    const int64_t extra = q - R.shape()[2];
    if (extra == 0) return R;
    return Tensor::concat({R, R.zeros_like({R.shape()[0], R.shape()[1], extra})}, 2);
}

/// The one-hot rows (..., k, n) of the indices idx (..., k).
Tensor aux_onehot(const Tensor &idx, int64_t n) {
    return idx.expand_dims(-1).equal(idx.arange_like(n).reshape({1, 1, n}));
}

/// The rows A (B, p, q) <= b, per member its nonzero rows first, cut to the largest count of them
/// (a zero row bounds no factor); undefined if no row is left.
std::pair<Tensor, Tensor> aux_compact(const Tensor &A, const Tensor &b) {
    const Tensor nonzero = A.not_equal(A.zeros_like()).any(2);
    const int64_t keep = int64_t(nonzero.sum(1).max().item());
    if (keep == 0) return {};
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
            if (t.shape()[1] == width) return t;
            return Tensor::concat({t, t.zeros_like({t.shape()[0], width - t.shape()[1]})}, 1);
        };
        joined = Tensor::concat({pad(a), pad(b)}, 0);
    }
    // nonzero ids first, then the columns that hold one
    if (joined.shape()[0] == 0 || joined.shape()[1] == 0)
        return joined.zeros_like({joined.shape()[0], 0});
    const Tensor zero = joined.equal(joined.zeros_like());
    joined = joined.take_along_axis(zero.argsort(1, false), 1);
    const std::vector<double> used = joined.not_equal(joined.zeros_like()).any(0).data();
    int64_t width = 0;
    for (std::size_t i = 0; i < used.size(); ++i)
        if (used[i] > 0) width = int64_t(i) + 1;
    return joined.slice(1, 0, width);
}

/// CORA's aux_neuronConstraints: the offsets (..., pieces - 1), relative to the center, of a
/// neuron split into pieces, around zero ("zero") or the middle of [lo, hi] ("middle").
Tensor aux_pieces_offsets(const Tensor &lo, const Tensor &hi, const Tensor &center, int64_t n,
                          const std::string &position) {
    std::vector<double> enumerated;
    if (position == "middle") {
        for (int64_t i = 1; i < n; ++i) enumerated.push_back(-1.0 + 2.0 * double(i) / double(n));
        const Tensor e = Tensor::like(lo, enumerated, {1, 1, n - 1});
        return e.multiply(((hi - lo) * 0.5).expand_dims(-1));
    }
    if (position != "zero")
        CORA_FAIL(Error::wrong_field_value, "verify: the neuron_split_position '" + position +
                                                "' is unknown; use 'zero' or 'middle'");
    // the pieces of [lo, 0] and of [0, hi], with zero itself for an even count
    const int64_t half = (n - 1) / 2;
    std::vector<Tensor> parts;
    for (int64_t i = half; i >= 1; --i)
        parts.push_back(lo.expand_dims(-1) * (double(i) / double(half + 1)));
    if (n % 2 == 0) parts.push_back(lo.zeros_like().expand_dims(-1));
    for (int64_t i = 1; i <= half; ++i)
        parts.push_back(hi.expand_dims(-1) * (double(i) / double(half + 1)));
    return Tensor::concat(parts, -1) - center.expand_dims(-1);
}


// The interval gradient ---------------------------------------------------------------------------

/// The gradient of the output box's F-radius with respect to the input radius r (B, n0), through
/// the interval propagation of the network (CORA's aux_updateGradients of an interval).
Tensor aux_interval_gradient(const ZonoNet &net, const Tensor &x, const Tensor &r) {
    // the boxes' centers and radii of each output (mids[j + 1]; 0: the input)
    std::vector<Tensor> lo{x - r}, hi{x + r}, plo, phi, mids, rads;
    for (std::size_t k = 0; k < net.W.size(); ++k) {
        check_deadline(net.deadline);
        mids.push_back((lo.back() + hi.back()) * 0.5);
        rads.push_back((hi.back() - lo.back()) * 0.5);
        const Tensor mid = net.linear(k, mids) + net.b[k];
        const Tensor rad = net.linear(k, rads, true);
        plo.push_back(mid - rad);
        phi.push_back(mid + rad);
        // the box after the activation (x^2: 0 where the box crosses 0, else the nearer end's)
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
            // 1 / x falls (a heuristic's box: an end below kInversePositive taken there)
            lo.push_back(phi.back().ones_like().divide(phi.back().maximum(kInversePositive)));
            hi.push_back(plo.back().ones_like().divide(plo.back().maximum(kInversePositive)));
            continue;
        }
        if (a == Activation::sin || a == Activation::cos) {
            // the range of the box (a heuristic's: its gradient is the ends' derivatives)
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
    // the F-radius of the output box, back through the layers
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
        // the activation's derivative at the input box's ends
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
            CORA_FAIL(Error::wrong_value, "verify: an unknown activation");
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
            // the box's middle a_m b_m and radius |a_m| r_b + |b_m| r_a + r_a r_b, differentiated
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
        // lo = mid - rad, hi = mid + rad, mid and rad of the layer's input box
        net.linear_t(k, g_lo + g_hi, g_mids);
        net.linear_t(k, g_hi - g_lo, g_rads, true);
    }
    const Tensor g_mid = g_mids[0] * 0.5, g_rad = g_rads[0] * 0.5;
    return (g_mid + g_rad) - (g_mid - g_rad);
}


// The parts of a batch ----------------------------------------------------------------------------

/// The children of a batch: the boxes, their cases and their split ids.
struct Children {
    Tensor x, r, cases, splits;
};

/// The constraints of the splits: rows (B, ps, q), offsets (B, ps, pieces - 1), the signed-to-be
/// neuron ids (B, ps; 0 for none) and the dummy flags (B, ps).
struct SplitRows {
    Tensor rows, offsets, ids, dummy;
};

/// What one batch needs: the sensitivity, the input zonotope, the recorded propagation.
struct Artifacts {
    bool has_sens = false;
    ZonoSensitivity sens;
    ZonoInput in;
    ZonoPropagation out;
    Tensor input_grad;
};

/// Adds the seconds of its scope to a stat (the time of each step of a batch).
class StepTimer {
  public:
    StepTimer(std::map<std::string, double> *stats, const char *name)
        : stats_(stats), name_(name), started_(now_seconds()) {}
    /// Also the device's peak so far at the step's end, as name's "_seconds" with "_peak_mib".
    StepTimer(std::map<std::string, double> *stats, const char *name, Device device)
        : stats_(stats), name_(name), started_(now_seconds()), device_(device), peak_(true) {}
    ~StepTimer() {
        if (!stats_) return;
        (*stats_)[name_] += now_seconds() - started_;
        const int64_t peak = peak_ ? device_memory(device_).peak : -1;
        if (peak < 0) return;
        std::string key = name_;
        key = key.substr(0, key.rfind("_seconds")) + "_peak_mib";
        (*stats_)[key] = std::max((*stats_)[key], double(peak) / kMiB);
    }
    StepTimer(const StepTimer &) = delete;
    StepTimer &operator=(const StepTimer &) = delete;

  private:
    std::map<std::string, double> *stats_;
    const char *name_;
    double started_;
    Device device_;
    bool peak_ = false;
};


// The bounding ------------------------------------------------------------------------------------

/// CORA's verify: the zonotopes of priv_zono_batch, refined in the latent space.
class ConZonotopeBounding : public Bounding {
  public:
    /// alpha: the check also optimizes the ReLU slopes (the bounding "zonotope-alpha").
    explicit ConZonotopeBounding(const NnVerifyOptions &o, bool alpha = false)
        : o_(o), alpha_(alpha) {}

    bool prepare(NnProblem &problem) override;
    std::string branch_and_bound(NnProblem &problem, double deadline,
                                 std::map<std::string, double> &stats,
                                 AttackResult &found) override;

    /// The zonotack candidates of the boxes (x, r) of the cases, unrefined (the attack).
    bool zonotack_attack(NnProblem &problem, AttackResult &found);

  private:
    struct Step {
        bool found = false;
        Children children;
        int64_t verified = 0;       ///< the sum of the next three
        int64_t check_verified = 0; ///< boxes of the batch the check decides
        int64_t empty_children = 0; ///< children the refinement leaves empty
        int64_t point_children = 0; ///< point children, checked and dropped
    };

    // the steps of one batch
    Step aux_iteration(const Tensor &xi, const Tensor &ri, const Tensor &ci, const Tensor &si);
    Tensor aux_margins(const ZonoPropagation &out) const;
    Tensor aux_excluded(const ZonoPropagation &out, const Tensor &cases) const;
    Tensor aux_excluded_lower(const Tensor &lower, const Tensor &cases) const;
    Tensor aux_dual_margins(const ZonoPropagation &out, const Tensor &si) const;
    Tensor aux_crown_alpha_excluded(const Tensor &xi, const Tensor &ri, const Tensor &ci,
                                    const Tensor &si, const Tensor &excluded) const;
    // CROWN's bound on the rows the zonotope left open
    std::vector<int64_t> aux_open_rows(const Tensor &excluded) const;
    Tensor aux_crown_lower(const ZonoPropagation &out, const Tensor &xi, const Tensor &ri,
                           const Tensor &si, const Tensor &lower, const Tensor &excluded,
                           bool alpha) const;
    std::vector<int64_t> aux_near(const std::vector<int64_t> &open, const Tensor &gap) const;
    Tensor aux_gap(const ZonoPropagation &out, const Tensor &lower, const Tensor &excluded) const;
    Tensor aux_alpha_excluded(const Tensor &xi, const Tensor &ri, const Tensor &ci,
                              const Tensor &si, const Tensor &excluded,
                              std::vector<Tensor> *slopes = nullptr, int64_t steps = -1,
                              const ZonoBounds *bounds = nullptr) const;
    // the ReLU-split branch and bound on a frozen zonotope (refinement_method "relu-bab")
    std::string aux_relu_bab(NnProblem &problem, std::map<std::string, double> &stats);
    // the ReLU-split branch and bound with CROWN's node bound (refinement_method "crown-bab")
    std::string aux_crown_bab(NnProblem &problem, std::map<std::string, double> &stats);
    // their parts: box i's center, radius and case; the options; the open polytopes; the roots
    std::tuple<Tensor, Tensor, Tensor> aux_box(const NnProblem &problem, int64_t i) const;
    CrownBabOptions aux_crown_bab_options(const NnProblem &problem) const;
    /// affine-bab's one-row polytopes (their place in the slopes' rows), their slopes per ReLU
    /// layer (rows, n) (empty: the chords') and the table of the last one.
    struct AffineSlopes {
        std::map<int64_t, int64_t> index;
        std::vector<Tensor> slopes;
        AffineTable table;
    };
    /// The slopes of the open one-row polytopes' affine forms; false: no affine form (another
    /// activation, no such polytope, out of memory).
    bool aux_affine_slopes(const ZonoPropagation &out, const ZonoBounds &bounds, const Tensor &xi,
                           const Tensor &ri, const std::vector<int64_t> &open,
                           const CrownBabOptions &co, const CrownBabSearch *search,
                           std::map<std::string, double> &stats, AffineSlopes &lines) const;
    std::vector<int64_t> aux_open_polytopes(const ZonoPropagation &out,
                                            const Tensor &excluded) const;
    std::vector<int64_t> aux_crown_bab_roots(const ZonoPropagation &out, const ZonoBounds &bounds,
                                             const Tensor &xi, const Tensor &ri,
                                             const std::vector<int64_t> &open,
                                             const CrownBabOptions &co,
                                             const CrownBabSearch *search,
                                             std::map<std::string, double> &stats) const;
    // relu-bab's root slots, its CROWN bounds and its nodes
    void aux_relu_bab_slots(NnProblem &problem, const Tensor &xi, const Tensor &ri,
                            std::map<std::string, double> &stats);
    std::unique_ptr<ZonoNet> aux_root_net(double gens, const std::vector<int64_t> &per) const;
    /// Every box by one unrecorded zonotope: a generator per moved input, a slot per neuron with
    /// an error (lean_root_check); true: every box's polytopes are excluded.
    bool aux_lean_root(const NnProblem &problem, std::map<std::string, double> &stats) const;
    bool aux_shrink_root();
    void aux_relu_bab_crown(const Tensor &xi, const Tensor &ri, const Tensor &si,
                            ZonoPropagation &out, ZonoBounds &bounds,
                            std::map<std::string, double> &stats) const;
    int aux_relu_bab_polytope(NnProblem &problem, int64_t p, const ZonoPropagation &out,
                              const ZonoInput &in, const PrivSplitTable &table,
                              const std::vector<int64_t> &order, const Tensor &ci,
                              std::map<std::string, double> &stats);
    Artifacts aux_artifacts(const Tensor &xi, const Tensor &ri, const Tensor &si) const;
    Tensor aux_input_dims(const Tensor &xi, const Tensor &ri, const Artifacts &art) const;
    std::pair<Tensor, Tensor> aux_zonotack_candidates(const Tensor &cx, const Tensor &Gx,
                                                      const ZonoPropagation &out,
                                                      const Tensor &cases,
                                                      const Tensor &excluded) const;
    bool aux_falsify(const Tensor &xi, const Tensor &ri, const Tensor &ci, const Artifacts &art,
                     const Tensor &excluded);
    // the constraints and the refinement
    SplitRows aux_split_constraints(const Tensor &xi, const Tensor &ri, const Tensor &ci,
                                    const Tensor &si, const Artifacts &art) const;
    Tensor aux_look_ahead(const Tensor &xi, const Tensor &ri, const Tensor &ci, const Tensor &si,
                          const Artifacts &art, const Tensor &score, int64_t k) const;
    std::pair<Tensor, Tensor> aux_relu_constraints(const Tensor &si, const Artifacts &art) const;
    std::pair<Children, int64_t> aux_refine(const Tensor &ci, const Tensor &si,
                                            const Artifacts &art, const Tensor &excluded,
                                            const SplitRows &split, const Tensor &At,
                                            const Tensor &bt);
    std::tuple<Tensor, Tensor, Tensor>
    aux_bound_children(const Tensor &cy, const Tensor &Gy, const Tensor &dry, const Tensor &C,
                       const Tensor &d, const std::vector<int64_t> &member, int64_t children);
    Children aux_naive_children(const Tensor &xi, const Tensor &ri, const Tensor &ci,
                                const Tensor &si, const Artifacts &art) const;
    std::vector<int64_t> aux_pop(int64_t size) const;
    bool aux_back_off();
    /// A budget at most kFreeShare of what the device has free now (on the CPU: the budget).
    int64_t aux_free_share(int64_t budget) const {
        const int64_t free = device_memory(A_.device_id()).free;
        return free < 0 ? budget : std::min(budget, int64_t(double(free) * kFreeShare));
    }
    /// Whether the deadline passed; it stays passed (the batch then stays open).
    bool aux_late() {
        timed_out_ = timed_out_ || now_seconds() >= deadline_;
        return timed_out_;
    }
    std::string aux_heuristic_or_none(const std::string &name, bool used) const {
        return used && name != "none" ? name : "";
    }

    NnVerifyOptions o_;
    bool alpha_ = false;
    // the problem, the network and the polytopes as rows
    NnProblem *problem_ = nullptr;
    std::unique_ptr<ZonoNet> net_;
    Tensor A_, b_, AT_, abs_at_, abs_a_, real_row_, poly_case_;
    int64_t P_ = 0, K_ = 0, n_relu_ = 0, batch_ = 1;
    double slot_budget_ = -1;     ///< the error slots per layer the memory budget left (-1: all)
    double init_gen_budget_ = -1; ///< the input generators it left (-1: as the options say)
    // the ReLU splits' root net: its input generators (-1: none), their least, its slots
    double root_gens_ = -1, root_floor_ = -1;
    std::vector<int64_t> root_per_;
    double deadline_ = kInf;
    mutable bool planes_ =
        false; ///< the root's layer bounds hold the products' operands (their planes)
    bool timed_out_ = false;
    AttackResult *found_ = nullptr;
    std::map<std::string, double> *stats_ = nullptr;
};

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
        for (std::size_t k = 0; k < net_->W.size(); ++k)
            if (net_->activations[k] == Activation::relu) n_relu_ += net_->widths[k];
    } else {
        n_relu_ = int64_t(o_.num_relu_constraints);
    }
    // the entries of one set per generator: every layer's values, and a convolution's patches
    int64_t elements = net_->n0, work = 0;
    for (const int64_t w : net_->widths) elements += w;
    for (const NeuralNetwork::Layer &layer : net_->maps) work = std::max(work, layer.work());
    // and the rows of every polytope (G A^T: lindex's thousands of cases), each set's own
    elements += work + P_ * K_;
    // the slot budget: fewer error slots per layer until one set fits (docs/nn_verification.md)
    double slots = o_.num_approx_err;
    const auto bytes = [&](const ZonoNet &net) { return 8 * 4 * net.q * elements; };
    while (bytes(*net_) > problem.memory_budget && net_->q > net_->q0) {
        int64_t widest = 0;
        for (const int64_t s : net_->slots) widest = std::max(widest, s);
        const int64_t half = widest / 2;
        slots = double(half);
        net_ = std::make_unique<ZonoNet>(problem.net(), o_.num_init_gens, slots, o_.poly_method,
                                         o_.approx_error_order);
    }
    // then fewer input generators, the rest of the input box in the interval center too
    double gens = o_.num_init_gens;
    while (bytes(*net_) > problem.memory_budget && net_->q0 > 1) {
        const int64_t half = net_->q0 / 2;
        gens = double(half);
        net_ = std::make_unique<ZonoNet>(problem.net(), gens, slots, o_.poly_method,
                                         o_.approx_error_order);
    }
    if (slots != o_.num_approx_err) slot_budget_ = slots;
    if (gens != o_.num_init_gens) init_gen_budget_ = gens;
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
    if (out.dr.defined()) lower = lower - out.dr.matmul(abs_at_);
    return lower.reshape({B, P_, K_});
}

Tensor ConZonotopeBounding::aux_excluded(const ZonoPropagation &out, const Tensor &cases) const {
    return aux_excluded_lower(aux_margins(out), cases);
}

Tensor ConZonotopeBounding::aux_excluded_lower(const Tensor &lower, const Tensor &cases) const {
    const Tensor decided = lower.greater(lower.full_like({1}, o_.verified_margin)).any(2);
    const Tensor other = cases.expand_dims(1).not_equal(poly_case_.expand_dims(0));
    return decided.maximum(other);
}

Tensor ConZonotopeBounding::aux_dual_margins(const ZonoPropagation &out, const Tensor &si) const {
    const int64_t B = out.c.shape()[0];
    const auto [C, d] = priv_dual_rows(out, *net_, si, o_.dual_relu_rows);
    if (!C.defined()) return aux_margins(out);
    // the rows' centers and radii of the interval center, and their generator coefficients w
    Tensor base = out.c.matmul(AT_) - b_.reshape({P_ * K_});
    if (out.dr.defined()) base = base - out.dr.matmul(abs_at_);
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
        if (open[std::size_t(p)] <= 0) continue;
        for (int64_t k = 0; k < K_; ++k)
            if (real[std::size_t(p * K_ + k)] > 0) rows.push_back(p * K_ + k);
    }
    return rows;
}

Tensor ConZonotopeBounding::aux_crown_lower(const ZonoPropagation &out, const Tensor &xi,
                                            const Tensor &ri, const Tensor &si, const Tensor &lower,
                                            const Tensor &excluded, bool alpha) const {
    // CROWN's bound (alpha: optimized slopes) of the open polytopes' rows only, each row on its own
    const std::vector<int64_t> rows = aux_open_rows(excluded);
    if (rows.empty()) return lower;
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
    return aux_put_rows(flat, rows, better).matrix_transpose().reshape({B, P_, K_});
}

std::vector<int64_t> ConZonotopeBounding::aux_near(const std::vector<int64_t> &open,
                                                   const Tensor &gap) const {
    // the open sets whose gap is at most optimize_gap (all without a gap)
    if (!gap.defined()) return open;
    const std::vector<double> g = gap.data();
    std::vector<int64_t> near;
    for (const int64_t i : open)
        if (g[std::size_t(i)] <= o_.optimize_gap) near.push_back(i);
    return near;
}

Tensor ConZonotopeBounding::aux_gap(const ZonoPropagation &out, const Tensor &lower,
                                    const Tensor &excluded) const {
    // a row's gap: how far its lower bound is below 0, a share of the row's width (B, P, K)
    const int64_t B = out.c.shape()[0];
    Tensor radius = out.G.matmul(AT_).abs().sum(1);
    if (out.dr.defined()) radius = radius + out.dr.matmul(abs_at_);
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
    for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = int64_t(i);
    Tensor result = excluded_;
    ZonoInput in = net.input_zonotope(xi_, ri_);
    // given bounds: one set (relu-bab's root), never dropped while it is open
    if (bounds && xi_.shape()[0] != 1)
        CORA_FAIL(Error::wrong_value, "verify: given bounds of one set only");
    ZonoPropagation out = net.forward(in.c, in.dr, in.G, si, nullptr, true, nullptr, bounds);
    std::vector<Tensor> alpha = priv_alpha_start(out, net, si), m1(alpha.size()), m2(alpha.size());
    // the slopes asked for (one set): the best step's, by the weakest open polytope's best row
    const Tensor open0 = 1.0 - excluded_;
    double best_score = -kInf;
    const auto consider = [&]() {
        if (!slopes || out.c.shape()[0] != 1) return;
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
        if (steps < 0 && t - gained > o_.alpha_patience) break;
        // the ascent of the sum over the open polytopes of their best row's lower bound
        const Tensor lower = aux_margins(out);
        const int64_t B = lower.shape()[0];
        const Tensor best =
            aux_onehot(lower.argmax(2), K_).multiply((1.0 - excluded).expand_dims(-1));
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
        result = aux_put_rows(result, rows, excluded);
        const double now = excluded.sum().item();
        if (now > count) gained = t;
        count = now;
        const std::vector<int64_t> open = aux_where(1.0 - excluded.min(1));
        if (open.empty()) break;
        if (int64_t(open.size()) == B) continue;
        // the open sets only, from here
        std::vector<int64_t> kept;
        kept.reserve(open.size());
        for (const int64_t i : open) kept.push_back(rows[std::size_t(i)]);
        rows = kept;
        excluded = excluded.take(open, 0);
        count = excluded.sum().item();
        ci = ci.take(open, 0);
        si = si.take(open, 0);
        in = {in.c.take(open, 0), in.dr.defined() ? in.dr.take(open, 0) : Tensor(),
              in.G.take(open, 0), in.dims.take(open, 0), in.values.take(open, 0)};
        for (std::size_t k = 0; k < alpha.size(); ++k) {
            if (!alpha[k].defined()) continue;
            alpha[k] = alpha[k].take(open, 0);
            if (m1[k].defined()) m1[k] = m1[k].take(open, 0);
            if (m2[k].defined()) m2[k] = m2[k].take(open, 0);
        }
        out = net.forward(in.c, in.dr, in.G, si, nullptr, true, &alpha, bounds);
    }
    // the slopes of the best step (several sets: the last step's)
    if (slopes && (best_score == -kInf || in.c.shape()[0] != 1)) *slopes = alpha;
    return result;
}


// The queue ---------------------------------------------------------------------------------------

std::vector<int64_t> ConZonotopeBounding::aux_pop(int64_t size) const {
    const int64_t take = std::min(batch_, size);
    std::vector<int64_t> idx(static_cast<std::size_t>(take));
    for (int64_t i = 0; i < take; ++i) idx[std::size_t(i)] = i;
    // half from the front and half from the back
    if (o_.verify_dequeue_type == "half-half") {
        const int64_t start = (take + 1) / 2;
        for (int64_t i = start; i < take; ++i) idx[std::size_t(i)] += size - take;
    } else if (o_.verify_dequeue_type != "front") {
        CORA_FAIL(Error::wrong_field_value, "verify: the verify_dequeue_type '" +
                                                o_.verify_dequeue_type +
                                                "' is unknown; use 'front' or 'half-half'");
    }
    return idx;
}

bool ConZonotopeBounding::aux_back_off() {
    // CORA's answer to running out of memory: fewer ReLU rows, then half the batch
    if (n_relu_ > 0) {
        n_relu_ = n_relu_ > 100 ? 100 : n_relu_ / 10;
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
    if (slot_budget_ >= 0) stats["slot_budget"] = slot_budget_;
    if (init_gen_budget_ >= 0) stats["init_gen_budget"] = init_gen_budget_;
    if (o_.refinement_method == "relu-bab") return aux_relu_bab(problem, stats);
    if (o_.refinement_method == "crown-bab") return aux_crown_bab(problem, stats);
    if (o_.lean_root_check && aux_lean_root(problem, stats)) return "unsat";
    Tensor xs = (problem.outer_lo + problem.outer_hi) * 0.5;
    Tensor rs = (problem.outer_hi - problem.outer_lo) * 0.5;
    Tensor cases = problem.box_case;
    Tensor splits = xs.zeros_like({xs.shape()[0], 0});
    int64_t iteration = 0, verified = 0, unresolved = 0, queue_peak = xs.shape()[0];
    stats["batch_size"] = double(batch_);
    double last = 0;
    while (xs.shape()[0] > 0) {
        // a batch starts only if the last one's time still fits before the deadline
        if (iteration >= o_.max_verif_iter || now_seconds() + last >= net_->deadline) break;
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
            if (!is_deadline(error) && (!priv_is_oom(error) || !aux_back_off()))
                std::rethrow_exception(std::current_exception());
            if (priv_is_oom(error)) free_device_cache(xi.device_id());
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
        } else if (o_.verify_enqueue_type == "prepend") {
            xs = Tensor::concat({c.x, xs}, 0);
            rs = Tensor::concat({c.r, rs}, 0);
            cases = Tensor::concat({c.cases, cases}, 0);
            splits = aux_cat_splits(c.splits, splits, false);
        } else {
            CORA_FAIL(Error::wrong_field_value, "verify: the verify_enqueue_type '" +
                                                    o_.verify_enqueue_type +
                                                    "' is unknown; use 'prepend' or 'append'");
        }
        queue_peak = std::max(queue_peak, xs.shape()[0]);
    }
    stats["queue_peak"] = double(queue_peak);
    stats["iterations"] = double(iteration);
    // the verdict: no set left (nor one beyond the float range) is unsat
    stats["verified_sets"] = double(verified);
    if (unresolved > 0) stats["out_of_range_sets"] = double(unresolved);
    return xs.shape()[0] == 0 && unresolved == 0 ? "unsat" : "unknown";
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
        if (i == 0) aux_relu_bab_slots(problem, xi, ri, stats);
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
            if (o_.relu_bab_crown_rounds > 0) aux_relu_bab_crown(xi, ri, si, out, bounds, stats);
            const ZonoBounds *given = o_.relu_bab_crown_rounds > 0 ? &bounds : nullptr;
            excluded = aux_excluded(out, ci);
            // CROWN's backward bound of the rows the zonotope left open, as the check's
            if (o_.backward_bound && excluded.min().item() == 0)
                excluded = aux_excluded_lower(
                    aux_crown_lower(out, xi, ri, si, aux_margins(out), excluded, false), ci);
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
        for (std::size_t j = 0; j < order.size(); ++j) order[j] = int64_t(j);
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
            if (res == 2) return "sat";
            if (res == 0 || aux_late()) return "unknown";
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
        if (i == 0) aux_relu_bab_slots(problem, xi, ri, stats);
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
                if (crown) aux_relu_bab_crown(xi, ri, si, out, bounds, stats);
                excluded = aux_excluded(out, ci);
                break;
            } catch (const std::exception &error) {
                // what the failed pass held freed, then the next smaller try
                if (!priv_is_oom(error)) std::rethrow_exception(std::current_exception());
                out = ZonoPropagation();
                bounds = ZonoBounds();
                free_device_cache(xi.device_id());
                stats["crown_bab_root_oom"] += 1;
                if (aux_shrink_root()) continue;
                if (!crown) return "unknown";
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
        if (open.size() > 1)
            open = aux_crown_bab_roots(out, bounds, xi, ri, open, co, search, stats);
        // affine-bab: the one-row polytopes' slopes and root bounds at once, in float64 (ReLU nets)
        AffineSlopes lines;
        bool affine = o_.affine_bab && !open.empty();
        if (affine)
            affine = aux_affine_slopes(out, bounds, xi, ri, open, co, nullptr, stats, lines);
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
                    for (const Tensor &t : lines.slopes)
                        slopes.push_back(t.defined() ? t.slice(0, at, at + 1) : t);
                    if (!lines.table.x.defined() || !slopes.empty())
                        lines.table =
                            priv_affine_table(out, net, bounds, xi, ri, slopes, co.max_bytes);
                    stats["affine_bab_crossing"] = double(lines.table.U);
                    affine = lines.table.applicable;
                    if (affine)
                        res = priv_affine_bab(lines.table, out, net, bounds, A, b, ao, stats);
                } catch (const std::exception &error) {
                    // out of memory: the polytope goes to the search below, no more tables
                    if (!priv_is_oom(error)) std::rethrow_exception(std::current_exception());
                    lines.table = AffineTable();
                    free_device_cache(xi.device_id());
                    stats["affine_bab_oom"] += 1;
                    affine = false;
                }
                if (res == 1) stats["affine_bab_verified"] += 1;
            }
            if (res == 0 && !aux_late()) {
                const StepTimer timer(&stats, "crown_bab_search_seconds", xi.device_id());
                res = priv_crown_bab(out, net, bounds, xi, ri, A, b, co, check, stats, search);
            }
            if (res == 2) return "sat";
            if (res == 0 || aux_late()) return "unknown";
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
    for (const Activation a : net_->activations)
        if (a != Activation::relu && a != Activation::identity) return false;
    // the open polytopes of one real row
    std::vector<int64_t> rows;
    const std::vector<double> real = real_row_.data();
    for (const int64_t p : open) {
        int64_t count = 0, row = 0;
        for (int64_t k = 0; k < K_; ++k)
            if (real[std::size_t(p * K_ + k)] > 0) {
                ++count;
                row = p * K_ + k;
            }
        if (count != 1) continue;
        lines.index[p] = int64_t(rows.size());
        rows.push_back(row);
    }
    if (rows.empty() || o_.affine_bab_slopes != "crown") return !rows.empty();
    // the rows' optimized slopes at the root, in chunks of the passes' budget
    int64_t width = net_->n0;
    for (const int64_t w : net_->widths) width += w;
    for (const NeuralNetwork::Layer &layer : net_->maps) width += layer.work();
    const auto chunk =
        std::size_t(std::max<int64_t>(1, co.max_bytes / std::max<int64_t>(1, 8 * 32 * width)));
    const Tensor Aall = A_.reshape({P_ * K_, A_.shape()[2]}), ball = b_.reshape({P_ * K_});
    std::vector<std::vector<Tensor>> parts(net_->W.size());
    try {
        priv_oom_site("affine_bab_slopes");
        for (std::size_t at = 0; at < rows.size(); at += chunk) {
            const std::size_t to = std::min(rows.size(), at + chunk);
            const std::vector<int64_t> part(rows.begin() + std::ptrdiff_t(at),
                                            rows.begin() + std::ptrdiff_t(to));
            const std::vector<Tensor> got =
                priv_crown_bab_slopes(out, *net_, bounds, xi, ri, Aall.take(part, 0),
                                      ball.take(part, 0), co, stats, search);
            for (std::size_t k = 0; k < got.size(); ++k)
                if (got[k].defined()) parts[k].push_back(got[k]);
        }
    } catch (const std::exception &error) {
        // out of memory: no affine forms, the search of every polytope as without them
        if (!priv_is_oom(error)) std::rethrow_exception(std::current_exception());
        free_device_cache(xi.device_id());
        stats["affine_bab_oom"] += 1;
        return false;
    }
    lines.slopes.assign(net_->W.size(), Tensor());
    for (std::size_t k = 0; k < parts.size(); ++k)
        if (!parts[k].empty()) lines.slopes[k] = Tensor::concat(parts[k], 0);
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


// The boxes and the open polytopes ----------------------------------------------------------------

std::tuple<Tensor, Tensor, Tensor> ConZonotopeBounding::aux_box(const NnProblem &problem,
                                                                int64_t i) const {
    // the box's center and radius, its case
    const Tensor lo = problem.outer_lo.slice(0, i, i + 1), hi = problem.outer_hi.slice(0, i, i + 1);
    return {(lo + hi) * 0.5, (hi - lo) * 0.5, problem.box_case.slice(0, i, i + 1)};
}

std::vector<int64_t> ConZonotopeBounding::aux_open_polytopes(const ZonoPropagation &out,
                                                             const Tensor &excluded) const {
    // the polytopes the root leaves open, the weakest by the zonotope's margin first
    const std::vector<double> ex = excluded.data();
    const std::vector<double> root = aux_margins(out).max(2).squeeze(0).data();
    std::vector<int64_t> open;
    for (int64_t p = 0; p < P_; ++p)
        if (ex[std::size_t(p)] == 0) open.push_back(p);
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
    for (const int64_t p : open)
        for (int64_t k = 0; k < K_; ++k)
            if (real[std::size_t(p * K_ + k)] > 0) {
                rows.push_back(p * K_ + k);
                owner.push_back(p);
            }
    // in chunks of the passes' budget: per row Lambda and its lines on every layer
    int64_t width = net_->n0;
    for (const int64_t w : net_->widths) width += w;
    for (const NeuralNetwork::Layer &layer : net_->maps) width += layer.work();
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
            if (!priv_is_oom(error)) std::rethrow_exception(std::current_exception());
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
        for (std::size_t j = 0; j < owner.size(); ++j)
            done = done || (owner[j] == p && low[j] > o_.verified_margin);
        if (!done) still.push_back(p);
    }
    stats["crown_bab_roots_verified"] += double(open.size() - still.size());
    stats["crown_bab_polytopes_verified"] += double(open.size() - still.size());
    return still;
}


// The root of the ReLU splits ---------------------------------------------------------------------

void ConZonotopeBounding::aux_relu_bab_slots(NnProblem &problem, const Tensor &xi, const Tensor &ri,
                                             std::map<std::string, double> &stats) {
    const StepTimer timer(&stats, "relu_bab_slots_seconds", xi.device_id());
    // the crossing neurons per layer of the first box's zonotope by a net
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
    for (const int64_t w : net_->widths) elements += w;
    for (const NeuralNetwork::Layer &layer : net_->maps) work = std::max(work, layer.work());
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
        for (int64_t &v : per) v /= 2;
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
            if (!priv_is_oom(error)) std::rethrow_exception(std::current_exception());
            free_device_cache(A_.device_id());
            stats["relu_bab_root_oom"] += 1;
            if (net->q0 > net_->q0) {
                gens = std::max(double(net_->q0), std::floor(double(net->q0) / 2));
            } else if (net->q > net->q0) {
                for (int64_t &v : per) v /= 2;
            } else {
                break; // the batch's net: its crossing neurons as counted
            }
            net = make(gens, per);
        }
    }
    net = make(gens, per);
    // fewer slots first (halved per layer), then fewer input generators, down to the batch's net
    while (!fits(*net) && net->q > net->q0) {
        for (int64_t &v : per) v /= 2;
        net = make(gens, per);
    }
    while (!fits(*net) && net->q0 > net_->q0) {
        gens = std::max(double(net_->q0), std::floor(double(net->q0) / 2));
        net = make(gens, per);
    }
    double slots = 0;
    for (const int64_t v : per) slots += double(v);
    stats["relu_bab_slots"] = slots;
    stats["relu_bab_init_gens"] = double(net->q0);
    stats["relu_bab_root_budget_mib"] = double(budget) / kMiB;
    if (fits(*net) || net->q > net_->q) {
        // the root's net, and what aux_shrink_root halves
        root_floor_ = 1; // out of memory any fewer (the rest of the box in the interval center)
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
            for (const int64_t w : net_->widths) widest = std::max(widest, w);
            const auto p = int64_t(moved.size());
            stats["lean_root_generators"] = double(p);
            if (p == 0 || 8 * 2 * p * widest > budget) return false;
            // the net: no record, a layer's slots where its errors are (the rest: the interval)
            ZonoNet net(problem.net(), double(p), kInf, o_.poly_method, "length");
            net.dynamic_slot_bytes = budget;
            net.deadline = net_->deadline;
            std::vector<double> ids;
            ids.reserve(moved.size());
            for (const int64_t d : moved) ids.push_back(double(d));
            const ZonoInput in = net.input_zonotope(xi, ri, Tensor::like(xi, ids, {1, p}));
            const ZonoPropagation out =
                net.forward(in.c, in.dr, in.G, xi.zeros_like({1, 0}), nullptr, false);
            stats["lean_root_factors"] = double(out.G.shape()[1]);
            // every polytope of the box's case excluded by the zonotope's margins
            const Tensor lower = aux_margins(out);
            stats["lean_root_margin"] = lower.max(2).min().item();
            if (aux_excluded_lower(lower, ci).min().item() <= 0) return false;
        }
    } catch (const std::exception &error) {
        // out of memory, or the deadline: the usual branch and bound
        if (!priv_is_oom(error) && !is_deadline(error))
            std::rethrow_exception(std::current_exception());
        free_device_cache(problem.outer_lo.device_id());
        stats["lean_root_oom"] += 1;
        return false;
    }
    stats["lean_root_verified"] = 1;
    return true;
}

bool ConZonotopeBounding::aux_shrink_root() {
    // half the input generators (down to one), then half the slots; none left: false
    if (root_gens_ < 0) return false;
    if (root_gens_ > root_floor_) {
        root_gens_ = std::max(root_floor_, std::floor(root_gens_ / 2));
    } else {
        bool any = false;
        for (int64_t &v : root_per_) {
            any = any || v > 0;
            v /= 2;
        }
        if (!any) return false;
    }
    // the smaller net, its deadline and its counts
    const double deadline = net_->deadline;
    net_ = aux_root_net(root_gens_, root_per_);
    net_->deadline = deadline;
    if (stats_) {
        (*stats_)["relu_bab_init_gens"] = double(net_->q0);
        double slots = 0;
        for (const int64_t v : root_per_) slots += double(v);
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
            if (net.activations[std::size_t(rec.index)] != Activation::relu) continue;
            const Tensor cross =
                rec.l.less(rec.l.zeros_like()).multiply(rec.u.greater(rec.u.zeros_like()));
            if (masks.size() <= r) masks.push_back(cross);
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
    if (backoffs > 0) stats["relu_bab_crown_oom"] += double(backoffs);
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
    if (out.dr.defined()) base = base - out.dr.matmul(A.abs().matrix_transpose()).squeeze(0);
    base = Tensor::where(real, base, base.full_like({1}, -kInf)); // a padding row decides nothing
    const Tensor zero_w = w.zeros_like({1, q});
    // "output": the largest slack of an error factor in a row first, |w_k| at its slot
    std::vector<int64_t> order = order_;
    if (o_.relu_bab_order == "output") {
        const std::vector<double> col = table.col.data(), wa = w.abs().max(0).data();
        std::vector<double> score(col.size(), -1); // no slot: after all, as the error orders
        for (std::size_t j = 0; j < col.size(); ++j)
            if (col[j] >= 0) score[j] = wa[std::size_t(col[j])];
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
        if (aux_late()) return 0;
        const Part x = parts.back();
        parts.pop_back();
        held -= bytes(x);
        const int64_t d = x.d;
        if (d >= U) return 0; // every crossing neuron split, still open: the lines cannot decide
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
            if (m0 > 1) blocks.push_back(x.L.slice(2, k * D0 + d + 1, (k + 1) * D0));
            const int64_t fresh = m1 - std::max<int64_t>(m0 - 1, 0);
            if (fresh > 0) blocks.push_back(x.L.zeros_like({F, K_, fresh}));
        }
        const Tensor L1 = Tensor::concat(blocks, 2);
        const Tensor L2 = Tensor::concat({L1, L1}, 0);
        // the children in chunks of a quarter of the batch's memory (the root holds the rest)
        const int64_t per_node = 8 * (4 * K_ * q + 30 * K_ * D1 + 2 * q);
        const int64_t chunk =
            std::max<int64_t>(1, problem.batch_memory_budget / 4 / std::max<int64_t>(1, per_node));
        std::vector<Tensor> keep_s, keep_l, keep_low;
        for (int64_t at = 0; at < 2 * F; at += chunk) {
            if (aux_late()) return 0;
            // one chunk of the children: their bounds from their parents' multipliers
            const int64_t to = std::min(2 * F, at + chunk);
            const Tensor s = S2.slice(0, at, to), l0 = L2.slice(0, at, to);
            Tensor best;
            const Tensor low = bound(sub, s, m1, l0, &best, o_.relu_bab_dual_steps);
            // verified: some row's float64 bound above the margin
            const Tensor margin = low.max(1); // (N)
            const Tensor done = margin.greater(margin.full_like({1}, o_.verified_margin));
            std::vector<int64_t> kept = aux_where(1.0 - done);
            stats["relu_bab_nodes"] += double(to - at);
            stats["relu_bab_verified_nodes"] += double((to - at) - int64_t(kept.size()));
            if (kept.empty()) continue;
            // infeasible (Farkas over the box) among the rest: min_beta mu^T (C beta - d) > 0
            std::vector<int64_t> open = kept;
            if (o_.relu_bab_farkas_steps > 0) {
                const Tensor farkas =
                    priv_dual_lower_phases(zero_w, sub, signs(s.take(kept, 0), m1),
                                           o_.relu_bab_farkas_steps, o_.dual_step_size, dtype)
                        .squeeze(1);
                const Tensor empty = farkas.greater(farkas.full_like({1}, o_.verified_margin));
                open = aux_where(1.0 - empty);
                stats["relu_bab_infeasible_nodes"] += double(kept.size() - open.size());
                for (int64_t &v : open) v = kept[std::size_t(v)];
            }
            if (open.empty()) continue;
            // the open children stay, with their multipliers and bounds
            keep_s.push_back(s.take(open, 0));
            keep_l.push_back(best.take(open, 0));
            keep_low.push_back(low.take(open, 0));
        }
        stats["relu_bab_depth"] = std::max(stats["relu_bab_depth"], double(d + 1));
        if (keep_s.empty()) continue;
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
            const Tensor hot = aux_onehot(lows.take(pick, 0).argmax(1, true), K_).squeeze(1);
            Tensor mins;
            priv_dual_lower_phases(w, sub, signs(sp, m1), 0, o_.dual_step_size, dtype, lp, nullptr,
                                   &mins);
            const Tensor beta = mins.multiply(hot.expand_dims(-1)).sum(1); // (M, q)
            const int64_t q0 = in.G.shape()[1];
            const Tensor xs = in.c + beta.slice(1, 0, q0).matmul(in.G.squeeze(0));
            if (priv_check_points(problem, xs.reshape({M, n0}), ci.broadcast_to({M}), *found_))
                return 2;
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
        for (const Part &y : parts) nodes += double(y.S.shape()[0]);
        stats["relu_bab_frontier_peak"] = std::max(stats["relu_bab_frontier_peak"], nodes);
        if (held > cap) {
            stats["relu_bab_frontier_cut"] = 1;
            return 0;
        }
    }
    stats["relu_bab_polytopes_verified"] += 1;
    return 1;
}


// One batch ---------------------------------------------------------------------------------------

ConZonotopeBounding::Step ConZonotopeBounding::aux_iteration(const Tensor &xi_, const Tensor &ri_,
                                                             const Tensor &ci_, const Tensor &si_) {
    const ZonoNet &net = *net_;
    Step step;
    // 1. the check on the whole batch
    Tensor excluded_all, gap;
    std::vector<int64_t> open;
    {
        const StepTimer timer(stats_, "check_seconds");
        // the output zonotope, recorded for the backward bound
        const ZonoInput in = net.input_zonotope(xi_, ri_);
        const bool crown = o_.check_crown_rounds > 0;
        ZonoPropagation out =
            net.forward(in.c, in.dr, in.G, si_, nullptr, o_.backward_bound || crown);
        // CROWN's bounds of the layers' inputs, the zonotope's lines at the intersection
        for (int64_t r = 0; r < o_.check_crown_rounds && !aux_late(); ++r) {
            const StepTimer crown_timer(stats_, "check_crown_seconds");
            const ZonoBounds bounds = priv_crown_bounds(
                out, net, xi_, ri_, o_.check_crown_iterations, o_.relu_bab_crown_step,
                problem_->batch_memory_budget / 8, deadline_, o_.crown_softmax_lse);
            out = net.forward(in.c, in.dr, in.G, si_, nullptr, true, nullptr, &bounds);
        }
        Tensor lower = aux_margins(out);
        // the better of the zonotope's and CROWN's lower bound of the rows the zonotope left open
        if (o_.backward_bound)
            lower =
                aux_crown_lower(out, xi_, ri_, si_, lower, aux_excluded_lower(lower, ci_), false);
        excluded_all = aux_excluded_lower(lower, ci_);
        open = aux_where(1.0 - excluded_all.min(1));
        // the first batch's margin: its weakest polytope of its case, by the best row
        if (!stats_->count("check_root_margin")) {
            const Tensor other = ci_.expand_dims(1).not_equal(poly_case_.expand_dims(0));
            const Tensor best = lower.max(2);
            (*stats_)["check_root_margin"] =
                Tensor::where(other, best.full_like({1}, kInf), best).min().item();
        }
        if ((alpha_ || o_.dual_certificate) && std::isfinite(o_.optimize_gap))
            gap = aux_gap(out, lower, excluded_all);
    }
    // 1b. the open sets again with optimized ReLU slopes ("zonotope-alpha")
    if (alpha_ && !open.empty() && o_.alpha_iterations > 0) {
        // the sets whose gap is at most optimize_gap (all for inf)
        const std::vector<int64_t> near = aux_near(open, gap);
        if (!near.empty()) {
            const StepTimer timer(stats_, "alpha_seconds");
            (*stats_)["alpha_sets"] += double(near.size());
            // the slopes of the zonotope's lines or CROWN's backward pass
            const Tensor xn = xi_.take(near, 0), rn = ri_.take(near, 0), cn = ci_.take(near, 0),
                         sn = si_.take(near, 0), en = excluded_all.take(near, 0);
            const Tensor ex = o_.alpha_method == "crown"
                                  ? aux_crown_alpha_excluded(xn, rn, cn, sn, en)
                                  : aux_alpha_excluded(xn, rn, cn, sn, en);
            excluded_all = aux_put_rows(excluded_all, near, ex);
            // the sets the slopes verified
            const std::size_t before = open.size();
            open = aux_where(1.0 - excluded_all.min(1));
            (*stats_)["alpha_verified"] += double(before - open.size());
        }
    }
    // 1c. the dual certificate on the open sets near enough
    if (o_.dual_certificate) {
        const std::vector<int64_t> near = aux_near(open, gap);
        if (!near.empty()) {
            // the propagation of these sets, recorded, and their rows' dual bounds
            const StepTimer timer(stats_, "dual_seconds");
            const Tensor ci = ci_.take(near, 0), si = si_.take(near, 0);
            const ZonoInput in = net.input_zonotope(xi_.take(near, 0), ri_.take(near, 0));
            const ZonoPropagation out = net.forward(in.c, in.dr, in.G, si, nullptr, true);
            const Tensor ex = aux_excluded_lower(aux_dual_margins(out, si), ci)
                                  .maximum(excluded_all.take(near, 0));
            excluded_all = aux_put_rows(excluded_all, near, ex);
            // the sets the dual bound verified
            const std::size_t before = open.size();
            open = aux_where(1.0 - excluded_all.min(1));
            (*stats_)["dual_verified"] += double(before - open.size());
        }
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
    if (aux_late()) return step;
    if (o_.refinement_method == "naive") {
        step.children = aux_naive_children(xi, ri, ci, si, art);
        return step;
    }
    if (o_.refinement_method != "zonotack")
        CORA_FAIL(Error::wrong_field_value, "verify: the refinement_method '" +
                                                o_.refinement_method +
                                                "' is unknown; use 'zonotack' or 'naive'");
    // 3. the split and ReLU constraints, 4. the refinement of every child
    SplitRows split;
    std::pair<Tensor, Tensor> relu_rows;
    {
        const StepTimer timer(stats_, "constraints_seconds");
        split = aux_split_constraints(xi, ri, ci, si, art);
        relu_rows = aux_relu_constraints(si, art);
    }
    auto [children, n_empty] =
        aux_refine(ci, si, art, excluded, split, relu_rows.first, relu_rows.second);
    if (timed_out_) return step;
    step.empty_children = n_empty;
    step.verified += n_empty;
    // the point sets are checked and dropped
    const std::vector<int64_t> point = aux_where(children.r.equal(children.r.zeros_like()).all(1));
    if (!point.empty()) {
        if (priv_check_points(*problem_, children.x.take(point, 0), children.cases.take(point, 0),
                              *found_)) {
            step.found = true;
            return step;
        }
        step.point_children = int64_t(point.size());
        step.verified += int64_t(point.size());
        const std::vector<int64_t> rest = aux_rest(children.x.shape()[0], point);
        children = {children.x.take(rest, 0), children.r.take(rest, 0),
                    children.cases.take(rest, 0), children.splits.take(rest, 0)};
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
    for (std::size_t k = 0; k < net.slots.size(); ++k)
        orders = orders || (net.slots[k] > 0 && net.slots[k] < net.widths[k]);
    bool need_sens =
        o_.bab_falsification_method == "fgsm" ||
        (o_.approx_error_order == "sensitivity*length" && net.interval_center && orders);
    bool need_grad = false;
    for (const std::string &name : names) {
        if (name.empty()) continue;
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
    if (heuristic(name).grad) in.grad = aux_interval_gradient(*net_, xi, ri);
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
    const std::vector<int64_t> rows = aux_where(use);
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
    if (method == "center") return priv_check_points(*problem_, xi, ci, *found_);
    if (method == "fgsm") {
        // CORA's 'fgsm': per row of the case's polytopes the corner xi + ri sign(-A_i S)
        const int64_t B = xi.shape()[0], n0 = net_->n0;
        const Tensor dy = AT_.matrix_transpose().matmul(art.sens.jacobian).negative();
        const Tensor x = xi.expand_dims(1) + ri.expand_dims(1).multiply(dy.sign());
        const Tensor mine = ci.expand_dims(1).equal(poly_case_.expand_dims(0));
        const std::vector<int64_t> rows =
            aux_where(mine.expand_dims(-1).multiply(real_row_.expand_dims(0)));
        return priv_check_points(*problem_, x.reshape({B * P_ * K_, n0}).take(rows, 0),
                                 ci.take(priv_rows_of(rows, P_ * K_), 0), *found_);
    }
    CORA_FAIL(Error::wrong_field_value, "verify: the bab_falsification_method '" + method +
                                            "' is unknown; use 'zonotack', 'center' or 'fgsm'");
}


// The constraints ---------------------------------------------------------------------------------

SplitRows ConZonotopeBounding::aux_split_constraints(const Tensor &xi, const Tensor &ri,
                                                     const Tensor &ci, const Tensor &si,
                                                     const Artifacts &art) const {
    const ZonoNet &net = *net_;
    const int64_t B = xi.shape()[0], q = net.q, pieces = o_.num_splits;
    std::vector<Tensor> rows, offsets, ids, dummy;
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
        // the generator column, the pieces and the id of each chosen neuron, layer by layer
        Tensor R = xi.zeros_like({B, k, q}), off = xi.zeros_like({B, k, pieces - 1});
        Tensor nid = xi.zeros_like({B, k});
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
            // the bound is remembered for two pieces, at a point center only (the repair)
            Tensor point = inside;
            if (rec.dr_in.defined() && o_.remember_point_splits_only)
                point = point.multiply(aux_at(rec.dr_in, j).equal(j.zeros_like()));
            if (pieces == 2) nid = Tensor::where(point, j + double(rec.first_id), nid);
            start += n;
        }
        rows.push_back(R);
        offsets.push_back(off);
        ids.push_back(nid);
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
        // the cuts of [-1, 1] into equal pieces
        std::vector<double> cuts;
        for (int64_t i = 1; i < pieces; ++i)
            cuts.push_back(-1.0 + double(i) * (2.0 / double(pieces)));
        rows.push_back(aux_onehot(top, q));
        offsets.push_back(
            Tensor::like(xi, cuts, {1, 1, pieces - 1}).broadcast_to({B, nd, pieces - 1}));
        ids.push_back(xi.zeros_like({B, nd}));
        dummy.push_back(xi.zeros_like({B, nd}));
    }
    // no split: no rows
    if (rows.empty())
        return {xi.zeros_like({B, 0, q}), xi.zeros_like({B, 0, std::max<int64_t>(pieces - 1, 1)}),
                xi.zeros_like({B, 0}), xi.zeros_like({B, 0})};
    return {Tensor::concat(rows, 1), Tensor::concat(offsets, 1), Tensor::concat(ids, 1),
            Tensor::concat(dummy, 1)};
}

Tensor ConZonotopeBounding::aux_look_ahead(const Tensor &xi, const Tensor &ri, const Tensor &ci,
                                           const Tensor &si, const Artifacts &art,
                                           const Tensor &score, int64_t k) const {
    const int64_t B = xi.shape()[0], cols = score.shape()[1];
    const int64_t C = std::min(std::max(k, o_.look_ahead_candidates), cols);
    const Tensor cand = score.topk(C, 1).second;
    // the neuron id of every column of the scores (0 for the padding columns)
    std::vector<Tensor> id_cols;
    id_cols.reserve(art.out.layers.size() + 1);
    for (const ZonoLayerRecord &rec : art.out.layers)
        id_cols.push_back(rec.l.arange_like(rec.l.shape()[1]) + double(rec.first_id));
    id_cols.push_back(xi.zeros_like({k}));
    const Tensor all_ids = Tensor::concat(id_cols, 0).reshape({1, cols}).broadcast_to({B, cols});
    const Tensor ids = all_ids.take_along_axis(cand, 1);
    // each candidate's children, at least 0 (-id) and at most 0 (+id), other bounds held (FSB)
    const Tensor sides = Tensor::concat({ids.negative(), ids}, 1).reshape({B * 2 * C, 1});
    std::vector<int64_t> each;
    for (int64_t i = 0; i < B; ++i)
        for (int64_t j = 0; j < 2 * C; ++j) each.push_back(i);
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

std::pair<Tensor, Tensor> ConZonotopeBounding::aux_relu_constraints(const Tensor &si,
                                                                    const Artifacts &art) const {
    const ZonoNet &net = *net_;
    std::vector<const ZonoLayerRecord *> recs;
    for (const ZonoLayerRecord &rec : art.out.layers)
        if (net.activations[std::size_t(rec.index)] == Activation::relu) recs.push_back(&rec);
    if (n_relu_ == 0 || recs.empty()) return {};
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
            if (rec->dr_out.defined()) b = b + aux_at(rec->dr_out, j);
            if (rec->dr_in.defined()) b = b + slope.multiply(aux_at(rec->dr_in, j));
            A3 = Tensor::where(cross.expand_dims(-1), go.negative() - gs, A3);
            b3 = Tensor::where(cross, b, b3);
        }
        start += n;
    }
    if (triangle)
        return aux_compact(Tensor::concat({A1, A2, A3}, 1), Tensor::concat({b1, b2, b3}, 1));
    return aux_compact(Tensor::concat({A1, A2}, 1), Tensor::concat({b1, b2}, 1));
}


// The refinement ----------------------------------------------------------------------------------

std::pair<Children, int64_t> ConZonotopeBounding::aux_refine(const Tensor &ci, const Tensor &si,
                                                             const Artifacts &art,
                                                             const Tensor &excluded,
                                                             const SplitRows &split,
                                                             const Tensor &At, const Tensor &bt) {
    const ZonoNet &net = *net_;
    const int64_t B = ci.shape()[0], ps = split.rows.shape()[1], q = net.q, q0 = net.q0;
    const int64_t pieces = split.offsets.shape()[2] + 1;
    // every combination of pieces (the last split fastest): its rows, ids and duplicate flag
    int64_t H = 1;
    for (int64_t s = 0; s < ps; ++s) H *= pieces;
    const Tensor nan = split.offsets.full_like({B, ps, 1}, kNaN);
    const Tensor padded = Tensor::concat({nan, split.offsets, nan}, 2);
    std::vector<Tensor> Cs, ds, idss, dups;
    for (int64_t h = 0; h < H; ++h) {
        std::vector<double> t(static_cast<std::size_t>(ps), 0.0), t1 = t, side = t;
        for (int64_t s = ps - 1, rest = h; s >= 0; --s, rest /= pieces)
            t[std::size_t(s)] = double(rest % pieces);
        for (int64_t s = 0; s < ps; ++s) {
            t1[std::size_t(s)] = t[std::size_t(s)] + 1;
            side[std::size_t(s)] = t[std::size_t(s)] == 0 ? 1.0 : -1.0;
        }
        // the bounds of the piece: x >= lower and x <= upper (NaN: none)
        const Tensor lower = padded.take_along_axis(Tensor::like(padded, t, {1, ps, 1}), 2);
        const Tensor upper = padded.take_along_axis(Tensor::like(padded, t1, {1, ps, 1}), 2);
        const Tensor zero = split.rows.zeros_like();
        const Tensor lo_row = Tensor::where(lower.isnan(), zero, split.rows.negative());
        const Tensor up_row = Tensor::where(upper.isnan(), zero, split.rows);
        Cs.push_back(Tensor::stack({lo_row, up_row}, 2).reshape({B, 2 * ps, q}));
        const Tensor none = lower.zeros_like();
        ds.push_back(
            Tensor::stack({Tensor::where(lower.isnan(), none, lower.negative()).squeeze(-1),
                           Tensor::where(upper.isnan(), none, upper).squeeze(-1)},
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
    // the children kept: all but a dummy split's duplicate (CORA: none of a dummy split's)
    const Tensor dropped = o_.drop_dummy_duplicates
                               ? Tensor::stack(dups, 1)
                               : (ps > 0 ? split.dummy.any(1) : split.dummy.zeros_like({B}))
                                     .expand_dims(1)
                                     .broadcast_to({B, H});
    const std::vector<int64_t> keep = aux_where((1.0 - dropped).reshape({B * H}));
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
    if (art.has_sens)
        for (const Tensor &s : art.sens.layer_sum)
            layer_sens.push_back(s.defined() ? s.take(parent, 0) : Tensor());
    Tensor cy = art.out.c.take(parent, 0), Gy = art.out.G.take(parent, 0);
    Tensor dry = art.out.dr.defined() ? art.out.dr.take(parent, 0) : Tensor();
    // the members: (child, polytope) for the polytopes the parent did not exclude
    std::vector<int64_t> member = aux_where(1.0 - excluded.take(parent, 0));
    // the children still refined (act, ascending) and the input sets of those that are done
    std::vector<int64_t> act(static_cast<std::size_t>(n_ch));
    for (int64_t i = 0; i < n_ch; ++i) act[std::size_t(i)] = i;
    std::vector<double> empty(static_cast<std::size_t>(n_ch), 0.0);
    Tensor cx_all = cx, Gx_all = Gx;
    Tensor splits_a = splits, drx_a = drx;
    const bool has_rows = C.shape()[1] > 0;
    for (int64_t it = 1; it < o_.refinement_max_iter && !act.empty(); ++it) {
        if (aux_late()) return {};
        std::tuple<Tensor, Tensor, Tensor> bounds;
        {
            const StepTimer timer(stats_, "fourier_motzkin_seconds");
            bounds = aux_bound_children(cy, Gy, dry, C, d, member, int64_t(act.size()));
        }
        const auto &[bl, bu, child_empty] = bounds;
        if (timed_out_) return {};
        const Tensor bc = (bu + bl) * 0.5, br = (bu - bl) * 0.5;
        // the input set and the rows to the new box (aux_scaleAndOffsetZonotope)
        const Tensor bc0 = bc.slice(1, 0, q0), br0 = br.slice(1, 0, q0);
        cx = cx + bc0.expand_dims(1).matmul(Gx).squeeze(1);
        Gx = Gx.multiply(br0.expand_dims(-1));
        if (has_rows) {
            d = d - C.matmul(bc.expand_dims(-1)).squeeze(-1);
            C = C.multiply(br.expand_dims(1));
            if (it == 1 && o_.project_stale_factors && q > q0) {
                // the repair: the rows keep the input factors, the error factors' share in d
                d = d + C.slice(2, q0, q).abs().sum(2);
                C = Tensor::concat({C.slice(2, 0, q0), C.slice(2, q0, q).zeros_like()}, 2);
            }
        }
        // the empty children are verified, whatever a later pass would give
        const std::vector<double> gone = child_empty.data();
        for (std::size_t i = 0; i < act.size(); ++i)
            if (gone[i] > 0) empty[std::size_t(act[i])] = 1.0;
        if (it + 1 >= o_.refinement_max_iter) break;
        // done: an empty child, or one whose box moved by at most refinement_min_move (0: not)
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
        for (std::size_t i = 0; i < act.size(); ++i)
            (gone[i] > 0 || same[i] > 0 ? done : stay).push_back(int64_t(i));
        if (!done.empty()) {
            // their input sets are final
            std::vector<int64_t> at;
            at.reserve(done.size());
            for (const int64_t i : done) at.push_back(act[std::size_t(i)]);
            cx_all = aux_put_rows(cx_all, at, cx.take(done, 0));
            Gx_all = aux_put_rows(Gx_all, at, Gx.take(done, 0));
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
            for (const int64_t m : member)
                if (const int64_t j = pos[std::size_t(m / P_)]; j >= 0)
                    kept.push_back(j * P_ + m % P_);
            member = kept;
            act = next;
            cx = cx.take(stay, 0);
            Gx = Gx.take(stay, 0);
            if (has_rows) {
                C = C.take(stay, 0);
                d = d.take(stay, 0);
            }
            splits_a = splits_a.take(stay, 0);
            if (drx_a.defined()) drx_a = drx_a.take(stay, 0);
            for (Tensor &s : layer_sens)
                if (s.defined()) s = s.take(stay, 0);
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
        cx_all = aux_put_rows(cx_all, act, cx);
        Gx_all = aux_put_rows(Gx_all, act, Gx);
    }
    (*stats_)["refined_children"] += double(n_ch);
    // the boxes of the refined input sets; an empty or crossed one is verified
    Tensor rad = Gx_all.abs().sum(1);
    if (drx.defined()) rad = rad + drx;
    const Tensor lo = cx_all - rad, hi = cx_all + rad;
    const Tensor empty_t = Tensor::like(lo, empty, {n_ch})
                               .maximum(lo.greater(hi).any(1))
                               .maximum(lo.isnan().any(1))
                               .maximum(hi.isnan().any(1));
    const std::vector<int64_t> live = aux_where(1.0 - empty_t);
    const int64_t n_empty = n_ch - int64_t(live.size());
    Children out{((hi + lo) * 0.5).take(live, 0), ((hi - lo) * 0.5).take(live, 0),
                 cases.take(live, 0), splits.take(live, 0)};
    return {out, n_empty};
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
        if (aux_late()) return {};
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
        if (dry.defined())
            du = du + abs_a_.take(mp, 0).matmul(dry.take(mc, 0).expand_dims(-1)).squeeze(-1);
        du = Tensor::where(real_row_.take(mp, 0), du, du.full_like(du.shape(), kInf));
        const Tensor Am = Tensor::concat({Cu, C.take(mc, 0)}, 1);
        const Tensor bm = Tensor::concat({du, d.take(mc, 0)}, 1);
        const int64_t m = int64_t(mc.size());
        auto [bl, bu] =
            priv_fourier_motzkin(Am, bm, Am.full_like({m, q}, -1.0), Am.full_like({m, q}, 1.0),
                                 o_.polytope_bound_approx_max_iter, order, 0.0);
        const Tensor crossed = bl.greater(bu).any(1, true);
        lows.push_back(Tensor::where(crossed, bl.full_like(bl.shape(), kInf), bl));
        ups.push_back(Tensor::where(crossed, bu.full_like(bu.shape(), -kInf), bu));
    }
    // the hull of each child's members, an absent member as the empty box
    const Tensor &like = cy;
    lows.push_back(like.full_like({1, q}, kInf));
    ups.push_back(like.full_like({1, q}, -kInf));
    std::vector<int64_t> slot(std::size_t(children * P_), M);
    for (int64_t i = 0; i < M; ++i) slot[std::size_t(member[std::size_t(i)])] = i;
    const Tensor bl = Tensor::concat(lows, 0).take(slot, 0).reshape({children, P_, q}).min(1);
    const Tensor bu = Tensor::concat(ups, 0).take(slot, 0).reshape({children, P_, q}).max(1);
    const Tensor empty = bl.greater(bu).any(1);
    const Tensor hit = empty.expand_dims(-1);
    return {Tensor::where(hit, bl.zeros_like(), bl), Tensor::where(hit, bu.zeros_like(), bu),
            empty};
}


// The naive refinement ----------------------------------------------------------------------------

Children ConZonotopeBounding::aux_naive_children(const Tensor &xi, const Tensor &ri,
                                                 const Tensor &ci, const Tensor &si,
                                                 const Artifacts &art) const {
    // CORA's 'naive': the boxes split along num_dimensions dimensions into num_splits pieces each
    Tensor x = xi, r = ri, cases = ci;
    Tensor sens = art.has_sens ? art.sens.input : Tensor(), grad;
    if (art.input_grad.defined())
        grad = aux_onehot(art.in.dims, net_->n0).multiply(art.input_grad.expand_dims(-1)).sum(1);
    const int64_t k = o_.num_splits, n0 = net_->n0;
    for (int64_t step = 0; step < std::min(o_.num_dimensions, n0); ++step) {
        const HeuristicInputs in{x - r, x + r, r, sens, grad};
        const Tensor dim = priv_compute_heuristic(o_.input_split_heuristic, in, Tensor(), 0, false)
                               .argmax(1, true);
        const Tensor hot = aux_onehot(dim, n0).squeeze(1);
        const Tensor base = x - r, width = r / double(k);
        std::vector<Tensor> xs, rs;
        for (int64_t p = 0; p < k; ++p) {
            xs.push_back(Tensor::where(hot, base + width * double(2 * p + 1), x));
            rs.push_back(Tensor::where(hot, width, r));
        }
        // the pieces of each box next to each other
        const int64_t N = x.shape()[0];
        std::vector<int64_t> each;
        for (int64_t i = 0; i < N; ++i)
            for (int64_t p = 0; p < k; ++p) each.push_back(i);
        x = Tensor::stack(xs, 1).reshape({N * k, n0});
        r = Tensor::stack(rs, 1).reshape({N * k, n0});
        cases = cases.take(each, 0);
        if (sens.defined()) sens = sens.take(each, 0);
        if (grad.defined()) grad = grad.take(each, 0);
    }
    const int64_t n = x.shape()[0] / std::max<int64_t>(1, xi.shape()[0]);
    std::vector<int64_t> each;
    for (int64_t i = 0; i < xi.shape()[0]; ++i)
        for (int64_t p = 0; p < n; ++p) each.push_back(i);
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

/// CORA's falsification_method 'zonotack' as an attack: the unrefined candidates, one round.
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

void priv_register_zonotack() {
    register_bounding("conzonotope", [](const NnVerifyOptions &o) {
        return std::make_unique<ConZonotopeBounding>(o);
    });
    register_bounding("zonotope-alpha", [](const NnVerifyOptions &o) {
        return std::make_unique<ConZonotopeBounding>(o, true);
    });
    register_attack("zonotack",
                    [](const NnVerifyOptions &o) { return std::make_unique<ZonotackAttack>(o); });
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
