// priv_verify_rounding - how far the rounding of verify's bounds may reach, as a margin
//
// A safeguard, not a proof (that needs rounding outward): an estimate of the rounding, checked by a
// random search. A sum of K products and a bias is off by at most (K + 2) u (|W| m + |b|) (Higham
// [1], u = 2^-53) at values up to m, those that the relaxation reaches (a ReLU's lower line goes
// below 0). A bound is a few such passes (forward, refinement, backward, the check): kChains. What
// they make of a row A y - b must its lower bound exceed for "unsat" (docs/nn_verification.md).
//
// How the roundings reach the rows is taken as tightly as the margin asks for: by |W| over all
// layers; by the range of the rows' slopes with the weights' signs; the same within the bounds of a
// zonotope; by the slope of one line per neuron, where also counts what a neuron's error adds (from
// passes with random signs).
//
// A bound with multipliers of side conditions (relu-bab) also loses each multiplier times the error
// of its condition: conditions that contradict each other by their rounding alone make them grow
// without end (priv_rows_rounding).
//
// Syntax:
//           double e = priv_rounding_margin(problem);
//
// Inputs:
//           problem - the network in double precision, the intervals and the polytopes
//
// Outputs:
//           e - the largest error of a row on the intervals; inf where a value may overflow
//
// See also: priv_verify.h, priv_verify_problem.cpp
//
// References:
//    [1] N. J. Higham. "Accuracy and Stability of Numerical Algorithms", 2nd edition, SIAM, 2002.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's verify has no margin
// CORA.cpp: coracpp/neuralNetwork/rounding_margin

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "global/tensor/device_memory.h"
#include "nn/layer/private/priv_linear_plan.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Rounding and ranges -----------------------------------------------------------------------------

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The passes through the network behind one bound, each with its own rounding (ROUNDING_CHAINS of
/// cora.nn.verify).
constexpr double kChains = 8.0;

/// The sign patterns of the sampled errors, and how far beyond their largest an error may be.
constexpr int64_t kSamples = 16;
constexpr double kBeyond = 4.0;

/// The intervals per pass.
constexpr int64_t kIntervals = 256;

/// A layer's output on the intervals: the center and the radius of the values that verify's
/// relaxation reaches there, and the error of such a value; along one line per neuron also samples
/// (S, n) of that error, the roundings so far with random signs.
struct Range {
    Tensor c, r, e, samples;
};

/// What the backward pass needs of a layer: the rounding of its linear part and of its activation
/// alone, the range [low, high] of the activation's slopes (a product: [b; a] of its halves), and
/// the whole error of the activation's input.
struct Trace {
    Tensor linear, activation, low, high, input;
};

/// The rounding of a sum of `terms` products and a bias, relative to the sum of their magnitudes.
Tensor aux_relative(const Tensor &terms) { return (terms + 2.0) * (kChains * 0.5 * machine_eps()); }

/// The products in each entry of the layer's W x: a matrix' nonzero entries per row (out), a
/// convolution's window or a gather's one input (1); like: a tensor of its dtype and device (a
/// residual's map has no bias).
Tensor aux_terms(const Layer &layer, const Tensor &like) {
    if (!layer.plan) {
        return layer.W.not_equal(layer.W.zeros_like()).sum(1);
    }
    const LinearPlan &plan = *layer.plan;
    const int64_t window = plan.transposed ? plan.fold * plan.cout : plan.offsets * plan.cin;
    return like.full_like({1}, plan.conv ? double(window) : 1.0);
}

/// The magnitudes or errors x, inf where they left the float range.
Tensor aux_sure(const Tensor &x) {
    return Tensor::where(x.isfinite(), x, x.full_like(x.shape(), kInf));
}


// The activations ---------------------------------------------------------------------------------

/// The products of the ranges [al, ah] and [bl, bh].
std::pair<Tensor, Tensor> aux_times(const Tensor &al, const Tensor &ah, const Tensor &bl,
                                    const Tensor &bh) {
    const Tensor p = al.multiply(bl), q = al.multiply(bh), s = ah.multiply(bl), t = ah.multiply(bh);
    return {p.minimum(q).minimum(s.minimum(t)), p.maximum(q).maximum(s.maximum(t))};
}

/// The image of [l, u] under the activation; a product pairs its halves.
std::pair<Tensor, Tensor> aux_image(Activation activation, const Tensor &l, const Tensor &u) {
    if (activation != Activation::product) {
        return priv_activation_box(activation, l, u);
    }
    const auto [la, lb] = priv_halves(l);
    const auto [ua, ub] = priv_halves(u);
    const auto [low, high] = aux_times(la, ua, lb, ub);
    return {Tensor::concat({low, low.zeros_like()}, -1),
            Tensor::concat({high, high.zeros_like()}, -1)};
}

/// The values that a relaxation of the activation reaches on [l, u], with the image [lo, hi]: a
/// ReLU's lower line of a slope in [0, 1] goes down to l, and the upper one, moving, up to u - l.
std::pair<Tensor, Tensor> aux_relaxed(Activation activation, const Tensor &l, const Tensor &u,
                                      const Tensor &lo, const Tensor &hi, bool moving) {
    if (activation != Activation::relu) {
        return {lo, hi};
    }
    const Tensor on = u.greater(u.zeros_like());
    const Tensor crossing = on.multiply(l.less(l.zeros_like()));
    return {Tensor::where(on, l.minimum(lo), lo), moving ? Tensor::where(crossing, u - l, hi) : hi};
}

/// The errors e (1, n) of layer k with random signs, a row per sample (S, n).
Tensor aux_signed_samples(const Tensor &e, std::size_t k) {
    const int64_t n = e.shape()[1];
    const Tensor i = e.arange_like(n).reshape({1, n});
    const Tensor s = e.arange_like(kSamples).reshape({kSamples, 1});
    // the fractions of irrational multiples: 0 to 1, no pattern between neurons, samples and layers
    const Tensor x = (i * 12.9898 + s * 78.233 + double(k) * 37.719).sin() * 43758.5453;
    const Tensor up = (x - x.floor()).greater(e.full_like({1}, 0.5));
    return e.multiply(up * 2.0 - 1.0);
}

/// The slopes of the activation, and of its lines, on [l, u].
std::pair<Tensor, Tensor> aux_slopes(Activation activation, const Tensor &l, const Tensor &u) {
    const Tensor zero = l.zeros_like(), one = l.full_like(l.shape(), 1.0);
    switch (activation) {
    case Activation::relu:
        return {l.greater(zero) * 1.0, u.greater(zero) * 1.0};
    case Activation::product: {
        const auto [la, lb] = priv_halves(l);
        const auto [ua, ub] = priv_halves(u);
        return {Tensor::concat({lb, la}, -1), Tensor::concat({ub, ua}, -1)};
    }
    case Activation::sin:
    case Activation::cos:
        return {one.negative(), one};
    case Activation::reciprocal:
        // -1 / x^2 for x > 1, else 0
        return {Tensor::where(u.greater(one), one.divide(l.maximum(1.0).square()), zero).negative(),
                zero};
    case Activation::sign:
    case Activation::floor:
    case Activation::group_sort: {
        // no slope: that of the chord
        const auto [lo, hi] = priv_activation_box(activation, l, u);
        const Tensor rise = Tensor::where(hi.greater(lo), (hi - lo).divide(u - l), zero);
        return {zero, rise};
    }
    default: {
        // monotone but for a turn at 0
        const Tensor turn = l.maximum(0.0).minimum(u);
        const Tensor a = priv_derivative(activation, l), b = priv_derivative(activation, u),
                     c = priv_derivative(activation, turn);
        return {a.minimum(b).minimum(c), a.maximum(b).maximum(c)};
    }
    }
}

/// The slope of one line of the activation on [l, u]: its chord's, a product's at the center.
Tensor aux_line_slope(Activation activation, const Tensor &l, const Tensor &u) {
    if (activation == Activation::product) {
        const auto [a, b] = priv_halves((l + u) * 0.5);
        return Tensor::concat({b, a}, -1);
    }
    const Tensor left = priv_apply(activation, l), right = priv_apply(activation, u);
    const auto [low, high] = aux_slopes(activation, l, u);
    // a point, or one up to the rounding: the slope there
    const Tensor wide = (u - l).greater((l.abs() + u.abs()) * std::sqrt(machine_eps()));
    return Tensor::where(wide, (right - left).divide(u - l), (low + high) * 0.5);
}


// The layers in turn ------------------------------------------------------------------------------

/// The linear part of layer k on the outputs so far (outs[0]: the input), its rounding into trace.
Range aux_linear(const NeuralNetwork &net, std::size_t k, const std::vector<Range> &outs,
                 Trace &trace) {
    const Layer &layer = net.pairs().layers[k];
    const Range &x = outs[std::size_t(net.source(k) + 1)];
    Tensor c = layer.rows(x.c) + layer.b, r = layer.abs_rows(x.r), e = layer.abs_rows(x.e);
    Tensor size = layer.abs_rows(x.c.abs() + x.r) + layer.b.abs();
    Tensor terms = aux_terms(layer, layer.b);
    Tensor samples = x.samples.defined() ? layer.rows(x.samples) : Tensor();
    // the residuals: their maps, or the identity
    for (const Residual &residual : layer.residuals) {
        const Range &y = outs[std::size_t(residual.source + 1)];
        const auto mapped = [&](const Tensor &v) {
            return residual.map ? residual.map->abs_rows(v) : v;
        };
        c = c + (residual.map ? residual.map->rows(y.c) : y.c);
        r = r + mapped(y.r);
        e = e + mapped(y.e);
        size = size + mapped(y.c.abs() + y.r);
        if (samples.defined()) {
            samples = samples + (residual.map ? residual.map->rows(y.samples) : y.samples);
        }
        terms =
            terms + (residual.map ? aux_terms(*residual.map, layer.b) : terms.full_like({1}, 1.0));
    }
    trace.linear = aux_sure(size.multiply(aux_relative(terms)));
    if (samples.defined()) {
        samples = samples + aux_signed_samples(trace.linear, 2 * k);
    }
    return {c, r, aux_sure(e + trace.linear), samples};
}

/// The activation of layer k on its linear part z, whose values lie within [bl, bu] if given; with
/// samples of the error along one line per neuron, and what the image gains by a neuron's error (a
/// ReLU taken as off that it turns on) as an error of its own.
Range aux_activation(Activation activation, const Range &z, const Tensor &bl, const Tensor &bu,
                     std::size_t k, bool moving, Trace &trace) {
    Tensor l = priv_sure_lower(z.c - z.r), u = priv_sure_lower((z.c + z.r).negative()).negative();
    if (bl.defined()) {
        l = l.maximum(bl);
        u = u.minimum(bu).maximum(l);
    }
    const auto [image_lo, image_hi] = aux_image(activation, l, u);
    const auto [lo, hi] = aux_relaxed(activation, l, u, image_lo, image_hi, moving);
    std::tie(trace.low, trace.high) = aux_slopes(activation, l - z.e, u + z.e);
    // the rounding of the function or its line (a ReLU's: only where it crosses 0)
    trace.activation =
        aux_sure(lo.abs().maximum(hi.abs()).multiply(aux_relative(lo.full_like({1}, 2.0))));
    if (activation == Activation::relu) {
        const Tensor zero = l.zeros_like();
        const Tensor crossing = l.less(zero).multiply(u.greater(zero));
        trace.activation = Tensor::where(crossing, trace.activation, zero);
    }
    // the error through the slopes
    Tensor e = trace.low.abs().maximum(trace.high.abs()).multiply(z.e);
    if (activation == Activation::product) {
        const auto [a, b] = priv_halves(e);
        e = Tensor::concat({a + b, a.zeros_like()}, -1);
    }
    // along one line: its slope, the image's gain by the error, the samples behind the line
    Tensor samples;
    if (z.samples.defined()) {
        const Tensor slope = aux_line_slope(activation, l, u);
        trace.low = trace.high = slope;
        const Tensor d = z.samples.abs().max(0).reshape(z.e.shape()) * kBeyond;
        const auto [low, high] = aux_image(activation, l - d, u + d);
        Tensor gain = (image_lo - low).maximum(high - image_hi);
        if (activation == Activation::relu) {
            // on, also with the error: the line is the ReLU
            gain = Tensor::where((l - d).greater(l.zeros_like()), l.zeros_like(), gain);
        }
        trace.activation = aux_sure(trace.activation + gain);
        samples = slope.multiply(z.samples);
        if (activation == Activation::product) {
            const auto [a, b] = priv_halves(samples);
            samples = Tensor::concat({a + b, a.zeros_like()}, -1);
        }
        samples = samples + aux_signed_samples(trace.activation, 2 * k + 1);
    }
    return {(lo + hi) * 0.5, (hi - lo) * 0.5, aux_sure(e + trace.activation), samples};
}

/// The layers in turn on the intervals [l, u] (B, n): the ranges of their outputs (the first: the
/// input, exact) and their traces; the inputs of the activations lie within `bounds` if given.
std::pair<std::vector<Range>, std::vector<Trace>> aux_forward(const NnProblem &problem,
                                                              const Tensor &l, const Tensor &u,
                                                              const ZonoBounds *bounds, bool line) {
    const std::vector<Activation> &activations = problem.net().pairs().activations;
    const bool moving = priv_moving_slopes(problem.options());
    std::vector<Range> outs{{(l + u) * 0.5, (u - l) * 0.5, l.zeros_like(),
                             line ? l.zeros_like({kSamples, l.shape()[1]}) : Tensor()}};
    std::vector<Trace> traces(activations.size());
    for (std::size_t k = 0; k < activations.size(); ++k) {
        const Range z = aux_linear(problem.net(), k, outs, traces[k]);
        traces[k].input = z.e;
        outs.push_back(activations[k] == Activation::identity
                           ? z
                           : aux_activation(activations[k], z, bounds ? bounds->l[k] : Tensor(),
                                            bounds ? bounds->u[k] : Tensor(), k, moving,
                                            traces[k]));
    }
    return {outs, traces};
}


// The errors of the rows --------------------------------------------------------------------------

/// Per interval the largest error of the rows A y - b of its case (cases (B)) on the outputs y, |W|
/// over all layers.
std::vector<double> aux_rows(const NnProblem &problem, const Range &y, const Tensor &cases) {
    const Tensor &A = problem.A, &b = problem.b;
    const int64_t B = y.c.shape()[0], P = A.shape()[0], K = A.shape()[1];
    const Tensor rows = A.reshape({P * K, A.shape()[2]}).abs().matrix_transpose();
    const Tensor finite = b.isfinite();
    const Tensor terms = A.not_equal(A.zeros_like()).sum(2);
    const Tensor size = (y.c.abs() + y.r).matmul(rows).reshape({B, P, K}) +
                        Tensor::where(finite, b.abs(), b.zeros_like()).expand_dims(0);
    const Tensor e =
        aux_sure(y.e.matmul(rows).reshape({B, P, K}) + size.multiply(aux_relative(terms)));
    // the rows of the interval's own case, without the padding rows
    const Tensor own = cases.expand_dims(-1).equal(problem.poly_case.expand_dims(0));
    return Tensor::where(own.expand_dims(-1).multiply(finite.expand_dims(0)), e, e.zeros_like())
        .reshape({B, P * K})
        .max(1)
        .data();
}

/// The matrices of the rows' slopes in a layer's output (R, n): their center and radius.
struct Slopes {
    Tensor c, r;

    /// Adds the matrices c, r of one more reader of the output.
    void add(const Tensor &more_c, const Tensor &more_r) {
        c = c.defined() ? c + more_c : more_c;
        r = r.defined() ? r + more_r : more_r;
    }
};

/// The largest error of the rows A (R, m) of A y - b, |b| <= size_b (R), on one interval: the
/// rounding of every layer through the range of the rows' slopes in it, with the weights' signs.
double aux_backward(const NnProblem &problem, const std::vector<Range> &outs,
                    const std::vector<Trace> &traces, const Tensor &A, const Tensor &size_b) {
    const NeuralNetwork &net = problem.net();
    const std::vector<Activation> &activations = net.pairs().activations;
    // the rounding of the rows themselves
    const Tensor terms = A.not_equal(A.zeros_like()).sum(1);
    const Tensor y = outs.back().c.abs() + outs.back().r;
    Tensor error = (y.matmul(A.abs().matrix_transpose()).reshape({A.shape()[0]}) + size_b)
                       .multiply(aux_relative(terms));
    // the layers from the last to the first, slopes[k + 1] those in the output of layer k
    std::vector<Slopes> slopes(activations.size() + 1);
    slopes.back().add(A, A.zeros_like());
    for (std::size_t k = activations.size(); k-- > 0;) {
        Slopes out = std::move(slopes[k + 1]);
        slopes[k + 1] = {};
        if (!out.c.defined()) {
            continue;
        }
        // through the activation
        if (activations[k] != Activation::identity) {
            error = error + (out.c.abs() + out.r).multiply(traces[k].activation).sum(1);
            Tensor lo = out.c - out.r, hi = out.c + out.r;
            if (activations[k] == Activation::product) {
                lo = Tensor::concat({priv_halves(lo).first, priv_halves(lo).first}, -1);
                hi = Tensor::concat({priv_halves(hi).first, priv_halves(hi).first}, -1);
            }
            const auto [l, h] = aux_times(lo, hi, traces[k].low, traces[k].high);
            out = {(l + h) * 0.5, (h - l) * 0.5};
        }
        error = error + (out.c.abs() + out.r).multiply(traces[k].linear).sum(1);
        // through the linear maps to the layers that it reads
        const Layer &layer = net.pairs().layers[k];
        slopes[std::size_t(net.source(k) + 1)].add(layer.rows_t(out.c), layer.abs_rows_t(out.r));
        for (const Residual &residual : layer.residuals) {
            Slopes &to = slopes[std::size_t(residual.source + 1)];
            if (residual.map) {
                to.add(residual.map->rows_t(out.c), residual.map->abs_rows_t(out.r));
            } else {
                to.add(out.c, out.r);
            }
        }
    }
    return aux_sure(error).max(0).item();
}

/// The same for all rows of the interval's case, as many at once as the memory holds.
double aux_signed_rows(const NnProblem &problem, const Tensor &l, const Tensor &u, int64_t own_case,
                       const ZonoBounds *bounds, bool line) {
    const auto [outs, traces] = aux_forward(problem, l, u, bounds, line);
    // the real rows of the case
    const int64_t K = problem.A.shape()[1];
    const std::vector<double> cases = problem.poly_case.data();
    const std::vector<double> finite = (problem.b.isfinite() * 1.0).data();
    std::vector<int64_t> rows;
    for (std::size_t i = 0; i < finite.size(); ++i) {
        if (finite[i] != 0 && int64_t(cases[i / std::size_t(K)]) == own_case) {
            rows.push_back(int64_t(i));
        }
    }
    // the rows in chunks that the memory holds
    int64_t widest = l.shape()[1];
    for (const Layer &layer : problem.net().pairs().layers) {
        widest = std::max(widest, layer.work());
    }
    const int64_t chunk =
        std::max<int64_t>(1, problem.batch_memory_budget / (16 * int64_t(sizeof(double)) * widest));
    const auto all = int64_t(finite.size());
    const Tensor A = problem.A.reshape({all, problem.A.shape()[2]}), b = problem.b.reshape({all});
    double worst = 0.0;
    for (std::size_t s = 0; s < rows.size(); s += std::size_t(chunk)) {
        const std::size_t t = std::min(rows.size(), s + std::size_t(chunk));
        const std::vector<int64_t> at(rows.begin() + std::ptrdiff_t(s),
                                      rows.begin() + std::ptrdiff_t(t));
        worst = std::max(worst,
                         aux_backward(problem, outs, traces, A.take(at, 0), b.take(at, 0).abs()));
    }
    return worst;
}


// The steps ---------------------------------------------------------------------------------------

/// The bounds of the activations' inputs on the interval [l, u] (1, n) by a zonotope of its moved
/// inputs, as many as a quarter of the batch's memory budget holds, with a generator per activation
/// error as in the lean root (in the interval part they blow up over many layers).
ZonoBounds aux_zonotope_bounds(const NnProblem &problem, const Tensor &l, const Tensor &u) {
    const NnVerifyOptions &o = problem.options();
    const Tensor x = (l + u) * 0.5, r = (u - l) * 0.5;
    const int64_t free = device_memory(l.device_id()).free;
    const int64_t quarter = problem.batch_memory_budget / 4;
    const int64_t budget = free < 0 ? quarter : std::min(quarter, free / 2);
    int64_t widest = l.shape()[1];
    for (const Layer &layer : problem.net().pairs().layers) {
        widest = std::max(widest, layer.outputs());
    }
    const auto moved = int64_t(r.greater(r.zeros_like()).sum().item());
    const int64_t gens =
        std::max<int64_t>(1, std::min(moved, budget / (int64_t(sizeof(double)) * 2 * widest)));
    // the set through the layers
    ZonoNet net(problem.net(), double(gens), kInf, o.poly_method, "length");
    net.dynamic_slot_bytes = budget;
    net.record_bounds = true;
    const Tensor dims = r.argsort(1, true).slice(1, 0, net.q0);
    const ZonoInput in = net.input_zonotope(x, r, dims);
    return net.forward(in.c, in.dr, in.G, x.zeros_like({1, 0}), nullptr, false).bounds;
}

/// The error of the rows on the interval [l, u] (1, n) of the case, `error` by |W| over all layers,
/// step by step tighter while it is above the margin.
double aux_tighter(const NnProblem &problem, const Tensor &l, const Tensor &u, int64_t own_case,
                   double error) {
    const double margin = problem.options().verified_margin;
    try {
        // with the weights' signs
        if (error > margin) {
            error = std::min(error, aux_signed_rows(problem, l, u, own_case, nullptr, false));
        }
        // within a zonotope's bounds, then along one line per neuron (none that the search moves)
        if (error > margin && !priv_moving_slopes(problem.options())) {
            const ZonoBounds bounds = aux_zonotope_bounds(problem, l, u);
            error = std::min(error, aux_signed_rows(problem, l, u, own_case, &bounds, false));
            if (error > margin) {
                error = std::min(error, aux_signed_rows(problem, l, u, own_case, &bounds, true));
            }
        }
    } catch (const std::exception &failure) {
        // beyond the float range or the memory: the error so far
        if (!priv_is_out_of_range(failure) && !priv_is_oom(failure)) {
            std::rethrow_exception(std::current_exception());
        }
        free_device_cache(l.device_id());
    }
    return error;
}

/// The largest error of the rows on the intervals s to t of the problem.
double aux_intervals(const NnProblem &problem, int64_t s, int64_t t) {
    const Tensor l = problem.outer_lo.slice(0, s, t), u = problem.outer_hi.slice(0, s, t);
    const Tensor cases = problem.box_case.slice(0, s, t);
    const std::vector<double> own = cases.data();
    const std::vector<double> errors =
        aux_rows(problem, aux_forward(problem, l, u, nullptr, false).first.back(), cases);
    // the intervals above the margin one at a time
    double worst = 0.0;
    for (std::size_t i = 0; i < errors.size(); ++i) {
        double error = errors[i];
        if (error > problem.options().verified_margin) {
            const std::vector<int64_t> at{int64_t(i)};
            error = aux_tighter(problem, l.take(at, 0), u.take(at, 0), int64_t(own[i]), error);
        }
        worst = std::max(worst, error);
    }
    return worst;
}

/// The errors of the inputs of the ReLU layers' neurons of the ids, which run layer by layer.
std::vector<double> aux_table_errors(const std::vector<Trace> &traces, const ZonoPropagation &out,
                                     const ZonoNet &net, const std::vector<double> &ids) {
    std::vector<double> at;
    at.reserve(ids.size());
    for (const ZonoLayerRecord &rec : out.layers) {
        if (net.activations[std::size_t(rec.index)] != Activation::relu) {
            continue;
        }
        const std::vector<double> e = traces[std::size_t(rec.index)].input.data();
        for (std::size_t j = at.size(); j < ids.size(); ++j) {
            const int64_t k = int64_t(ids[j]) - rec.first_id;
            if (k < 0 || k >= int64_t(e.size())) {
                break;
            }
            at.push_back(e[std::size_t(k)]);
        }
    }
    return at;
}

} // namespace


// ===========================================  MAIN  =========================================== //

double priv_rounding_margin(const NnProblem &problem) {
    // 1. the largest error of a row so far
    double worst = 0.0;

    // 2. the intervals in chunks
    for (int64_t s = 0; s < problem.num_boxes(); s += kIntervals) {
        worst = std::max(worst,
                         aux_intervals(problem, s, std::min(problem.num_boxes(), s + kIntervals)));
    }

    // 3. that of all intervals
    return worst;
}

Tensor priv_table_rounding(const NnProblem &problem, int64_t i, const ZonoPropagation &out,
                           const ZonoNet &net, const PrivSplitTable &table) {
    // 1. the layers in turn on the interval
    const std::vector<Trace> traces =
        aux_forward(problem, problem.outer_lo.slice(0, i, i + 1),
                    problem.outer_hi.slice(0, i, i + 1), nullptr, false)
            .second;

    // 2. the errors of the activations' inputs at the table's neurons
    const std::vector<double> at = aux_table_errors(traces, out, net, table.ids.data());

    // 3. as the table's other columns
    return Tensor::like(table.c, at, {int64_t(at.size())});
}

Tensor priv_rows_rounding(const PrivSplitTable &table, const Tensor &multipliers) {
    // 1. the error of each block's rows
    const Tensor e = table.rounding * 4.0;
    const Tensor rows = Tensor::concat({e, e, e}, 0);
    const Tensor share = multipliers.abs().multiply(rows);

    // 2. a multiplier of 0 takes nothing, also of an infinite error
    return Tensor::where(multipliers.equal(multipliers.zeros_like()), share.zeros_like(), share)
        .sum(-1);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
