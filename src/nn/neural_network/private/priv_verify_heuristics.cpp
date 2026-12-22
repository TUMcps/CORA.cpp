// priv_verify_heuristics - the ten split heuristics, and the look-ahead of the neuron splits
//
// A heuristic scores every neuron (or input dimension) from its bounds l, u, its approximation
// error er, its sensitivity and the gradient of the output's F-radius; verify splits or constrains
// the best ones; every split covers the set, so the choices only suggest and cannot change what a
// verdict means.
// The look-ahead split "fsb" (aux_look_ahead) scores by CROWN's bound of the children. The
//// a registry is first read, so a program's own registration (register_attack, ...) may replace
///one.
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
// Last update:   22-November-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/verify.m
// CORA.cpp: coracpp/neuralNetwork/verify_split_heuristics

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn/neural_network/private/priv_verify_zonotack.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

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
