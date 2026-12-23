// priv_trig_lines - the range and the line of sin and cos over a range
//
// Syntax:
//           [lo, hi] = priv_trig_box(l, u, cosine);
//           PrivLine line = priv_trig_line(l, u, cosine);
//
// Inputs:
//           l - the lower bounds of the neurons (n)
//           u - the upper bounds (n)
//           cosine - cos (true) or sin
//
// Outputs:
//           lo - the least value of the function over [l, u]
//           hi - the greatest one
//           line - the function in slope x + offset +- radius for x in [l, u]
//
// See also: priv_layers.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/neuralNetwork/trig_lines

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "nn/neural_network/private/priv_layers.h"

#include <numbers>
#include <utility>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The range of sin (cos) over [l, u], widened by the rounding.
std::pair<Tensor, Tensor> aux_trig_box(const Tensor &l, const Tensor &u, bool cosine) {
    priv_check_finite(l, u);

    const double eps = machine_eps(l.dtype()), two_pi = 2.0 * std::numbers::pi;
    const auto f = [&](const Tensor &x) { return cosine ? x.cos() : x.sin(); };
    // the larger and smaller end, widened by 16 ulps of 1
    const Tensor fl = f(l), fu = f(u), w = l.ones_like() * (16.0 * eps);
    Tensor lo = fl.minimum(fu) - w, hi = fl.maximum(fu) + w;
    // an extremum a + 2 pi k in [l, u] iff ceil((l - a) / 2 pi) <= floor((u - a) / 2 pi), widened
    const auto inside = [&](double a) {
        const Tensor tl = (l - a) * (1.0 / two_pi), tu = (u - a) * (1.0 / two_pi);
        const Tensor sl = tl - (tl.abs() + 1.0) * (16.0 * eps),
                     su = tu + (tu.abs() + 1.0) * (16.0 * eps);
        return sl.ceil().less_equal(su.floor());
    };
    const double top = cosine ? 0.0 : std::numbers::pi / 2;
    hi = Tensor::where(inside(top), hi.ones_like(), hi.minimum(1.0));
    lo = Tensor::where(inside(top + std::numbers::pi), lo.full_like(lo.shape(), -1.0),
                       lo.maximum(-1.0));
    return {lo, hi};
}

/// The tangent at the middle or slope 0 over the range, the narrower.
PrivLine aux_trig_line(const Tensor &l, const Tensor &u, bool cosine) {
    const double eps = machine_eps(l.dtype());
    // slope 0 over the range's interval
    const auto [lo, hi] = aux_trig_box(l, u, cosine);
    const Tensor offset0 = (lo + hi) * 0.5, radius0 = (hi - lo) * 0.5 + (hi.abs() + lo.abs()) * eps;
    // the tangent at the middle c: |f(x) - f(c) - f'(c)(x - c)| <= (x - c)^2 / 2 (|f''| <= 1)
    const Tensor c = l * 0.5 + u * 0.5;
    const Tensor d = (u - c).maximum(c - l) * (1.0 + 4.0 * eps);
    const Tensor m = cosine ? c.sin().negative() : c.cos();
    const Tensor fc = cosine ? c.cos() : c.sin();
    const Tensor big = l.ones_like() + m.abs().multiply(l.abs().maximum(u.abs())) + d;
    const Tensor radius_t = d.square() * 0.5 + big * (16.0 * eps);
    const Tensor use = radius_t.less(radius0);
    return {Tensor::where(use, m, m.zeros_like()), Tensor::where(use, fc - m.multiply(c), offset0),
            Tensor::where(use, radius_t, radius0)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> priv_trig_box(const Tensor &l, const Tensor &u, bool cosine) {
    // 1. the range over [l, u]
    return aux_trig_box(l, u, cosine);
}

PrivLine priv_trig_line(const Tensor &l, const Tensor &u, bool cosine) {
    // 1. the line over [l, u]
    return aux_trig_line(l, u, cosine);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
