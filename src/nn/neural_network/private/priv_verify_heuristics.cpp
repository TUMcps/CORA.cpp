// priv_verify_heuristics - the ten split heuristics, the look-ahead, the inputs with a generator
//
// A heuristic scores every neuron (or input dimension) from its bounds l, u, its approximation
// error er, its sensitivity and the gradient of the output's F-radius; verify splits or constrains
// the best ones; every split covers the set, so the choices only suggest and cannot change what a
// verdict means.
// The look-ahead split "fsb" (aux_look_ahead) scores by CROWN's bound of the children. The inputs
// that get a generator of their own (aux_input_dims) are chosen the same way; the others stay in
// the set as an error. The interval gradient (aux_interval_gradient) is a score as well. The
// registries of the strategies are priv_verify_registry.cpp's.
//
// Syntax:
//           Tensor h = priv_compute_heuristic("least-unstable", in, splits, first_id, true);
//
// See also: cora/nn/neural_network/verify.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: the split heuristics, suggestion code (from CORA's verify)
// CORA.cpp: coracpp/neuralNetwork/verify_split_heuristics

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn/neural_network/private/priv_verify_zonotack.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
/// The interval gradient's smallest input of 1 / x (a heuristic: 1 / x^2 stays finite in float32).
constexpr double kInversePositive = numerics::kInverseFloor;


// Heuristic parts ---------------------------------------------------------------------------------

/// The smaller distance of the bounds to zero, min(-l, u).
Tensor aux_unstable(const HeuristicInputs &in) { return in.l.negative().minimum(in.u); }

/// The magnitude of the gradient, kept off zero.
Tensor aux_grad(const HeuristicInputs &in) { return in.grad.abs() + numerics::kHeuristicGradient; }

/// The score where the neuron's range contains 0, else none (a stable neuron is no candidate).
Tensor aux_only_unstable(const HeuristicInputs &in, const Tensor &score, const Tensor &none) {
    const Tensor zero = in.l.zeros_like();
    return Tensor::where(in.l.less(zero).multiply(zero.less(in.u)), score, none);
}

/// The score where the neuron was not split before (splits hold the signed ids of the neurons
/// split), else none.
Tensor aux_not_split(const Tensor &score, const Tensor &splits, int64_t first_id,
                     const Tensor &none) {
    const int64_t n = score.shape()[1];
    const Tensor ids = (score.arange_like(n) + double(first_id)).reshape({1, 1, n});
    const Tensor was = splits.abs().expand_dims(-1).equal(ids).any(1);
    return Tensor::where(was, none, score);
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


// ===========================================  MAIN  =========================================== //

// The heuristics ----------------------------------------------------------------------------------

// NOLINT(length): one registration per heuristic
void priv_register_heuristics() {
    // 1. the registration of a heuristic by its name, its needs and its score
    const auto add = [](const std::string &name, bool sens, bool grad,
                        std::function<Tensor(const HeuristicInputs &)> f) {
        register_heuristic(name, {std::move(f), sens, grad});
    };
    // 2. the scores of the input radius and of the unstable neurons
    add("input-radius", false, false,
        [](const HeuristicInputs &in) { return (in.u - in.l) * 0.5; });
    add("least-unstable", true, false,
        [](const HeuristicInputs &in) { return in.sens.divide(aux_unstable(in)); });
    add("least-unstable-gradient", false, true,
        [](const HeuristicInputs &in) { return aux_grad(in).divide(aux_unstable(in)); });
    // 3. the most unstable neuron
    add("most-unstable", true, false,
        [](const HeuristicInputs &in) { return aux_unstable(in).multiply(in.sens); });
    // 4. the gap of the ReLU's triangle, zero for a point range
    add("gap-sensitivity", true, false, [](const HeuristicInputs &in) {
        const Tensor gap = in.l.negative().multiply(in.u).divide(in.u - in.l);
        return Tensor::where(gap.isnan(), gap.zeros_like(), gap).multiply(in.sens);
    });
    // 5. the products and quotients of the bounds, times the sensitivity
    add("product-sensitivity", true, false,
        [](const HeuristicInputs &in) { return in.l.negative().multiply(in.u).multiply(in.sens); });
    add("centered-sensitivity", true, false, [](const HeuristicInputs &in) {
        return (1.0 - (in.l + in.u).abs().divide(in.u - in.l)).multiply(in.sens);
    });
    // 6. the approximation error and the input radius, times the sensitivity
    add("most-sensitive-approx-error", true, false,
        [](const HeuristicInputs &in) { return in.er.multiply(in.sens); });
    add("most-sensitive-input-radius", true, false,
        [](const HeuristicInputs &in) { return ((in.u - in.l) * 0.5).multiply(in.sens); });
    // 7. the gradient of the F-radius times the error
    add("zono-norm-gradient", false, true,
        [](const HeuristicInputs &in) { return aux_grad(in).multiply(in.er); });
    // 8. FSB-like: zono-norm-gradient filters the candidates, a look-ahead bound picks among them
    Heuristic fsb{[](const HeuristicInputs &in) { return aux_grad(in).multiply(in.er); }, false,
                  true};
    // 9. the look-ahead, and the registration
    fsb.look_ahead = true;
    register_heuristic("fsb", std::move(fsb));
}

Tensor priv_compute_heuristic(const std::string &name, const HeuristicInputs &in,
                              const Tensor &splits, int64_t first_id, bool only_unstable) {
    // 1. the heuristic of the name
    const Heuristic &h = heuristic(name);
    // 2. refused: it needs the sensitivity or the gradient, which were not computed
    if ((h.sens && !in.sens.defined()) || (h.grad && !in.grad.defined())) {
        CORA_FAIL(Error::wrong_value, "the heuristic '" + name + "' needs what was not computed");
    }
    // 3. the score of every neuron, and the score of no candidate
    Tensor score = h.score(in);
    const Tensor none = score.full_like(score.shape(), -kInf);
    // 4. a stable neuron is not a candidate
    if (only_unstable) {
        score = aux_only_unstable(in, score, none);
    }
    // 5. a neuron split before is not a candidate
    if (splits.defined() && splits.shape()[1] > 0) {
        score = aux_not_split(score, splits, first_id, none);
    }
    // 6. the scores
    return score;
}


// The input generators ----------------------------------------------------------------------------

Tensor ConZonotopeBounding::aux_input_dims(const Tensor &xi, const Tensor &ri,
                                           const Artifacts &art) const {
    // 1. CORA's input_generator_heuristic and what it scores by
    const std::string &name = o_.input_generator_heuristic;
    HeuristicInputs in{xi - ri, xi + ri, ri, art.has_sens ? art.sens.input : Tensor(), Tensor()};

    // 2. the gradient of the intervals where the heuristic reads it
    if (heuristic(name).grad) {
        in.grad = aux_interval_gradient(*net_, xi, ri);
    }

    // 3. the q0 input dimensions of the largest scores: they get a generator
    const Tensor h = priv_compute_heuristic(name, in, Tensor(), 0, false);
    return h.argsort(1, true).slice(1, 0, net_->q0);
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


} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
