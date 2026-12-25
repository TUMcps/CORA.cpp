// test_bounds_line_torch - the sigmoid's and tanh's line by the secant holds and differentiates
//
// Random intervals (fixed seeds) of every scale, points, widths of a few ulps and around zero, and
// far tails, in float64 and float32 on every backend: the line at poly_method "bounds" is finite
// and holds the activation at sampled points of the interval; its slope lies in the derivative's
// range. Its hand-written derivatives are the central differences where the interval has a width,
// and autograd's gradient of slope, offset and radius is finite on every interval, also where the
// width is a subnormal number or exp overflows, and is the hand-written one. A second derivative
// through the line is refused.

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/neuralNetwork/zono_line_jacobians
// PROPERTY: coracpp/neuralNetwork/zono_bounds_line

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <torch/torch.h>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Intervals (1, n) in float32's numbers: centers up to `scale`, widths from 1e-8 to 10.
std::pair<Tensor, Tensor> aux_wide(Rng &rng, int64_t n, double scale) {
    std::vector<double> c(std::size_t(n), 0.0), e = c, l, u;
    rng.uniform(c.data(), c.size(), -scale, scale);
    rng.uniform(e.data(), e.size(), -8.0, 1.0);
    for (std::size_t i = 0; i < c.size(); ++i) {
        const double w = std::pow(10.0, e[i]);
        l.push_back(double(float(c[i] - w / 2)));
        u.push_back(double(float(c[i] + w / 2)));
    }
    return {Tensor::from_data(l, {1, n}), Tensor::from_data(u, {1, n})};
}

/// Points, widths of 1 to 4 ulps of the dtype, tiny intervals at zero, far tails.
std::pair<Tensor, Tensor> aux_narrow(DType dtype) {
    std::vector<double> l, u;
    const bool single = dtype == DType::float32;
    for (const double x :
         {-900.0, -90.0, -17.0, -3.0, -0.5, -1e-3, 0.0, 1e-3, 0.7, 2.0, 40.0, 90.0, 900.0}) {
        double up = single ? double(float(x)) : x;
        for (int ulps = 0; ulps <= 4; ++ulps) {
            l.push_back(single ? double(float(x)) : x);
            u.push_back(up);
            up = single ? double(std::nextafter(float(up), 1e9F)) : std::nextafter(up, 1e9);
        }
    }
    for (const double w : single ? std::vector<double>{1e-44, 1e-38, 1e-30, 1e-20, 1e-9}
                                 : std::vector<double>{5e-324, 1e-308, 1e-200, 1e-100, 1e-18}) {
        for (const auto &[a, b] : {std::pair{0.0, w}, std::pair{-w, 0.0}, std::pair{-w, w}}) {
            l.push_back(a);
            u.push_back(b);
        }
    }
    l.insert(l.end(), {-1000.0, -1000.0, 50.0, -1e8});
    u.insert(u.end(), {1000.0, -50.0, 1000.0, 1e8});
    const auto n = int64_t(l.size());
    return {Tensor::from_data(l, {1, n}), Tensor::from_data(u, {1, n})};
}

/// The line is finite and holds the activation at 33 points of each interval, the slope is in
/// [0, f'(0)].
bool aux_holds(Activation a, const Tensor &l, const Tensor &u) {
    const PrivLine line = priv_bounds_line(a, l, u);
    const double eps = machine_eps(l.dtype()), peak = a == Activation::sigmoid ? 0.25 : 1.0;
    bool ok = line.slope.isfinite().min().item() > 0 && line.offset.isfinite().min().item() > 0 &&
              line.radius.isfinite().min().item() > 0 && line.slope.min().item() >= 0 &&
              line.slope.max().item() <= peak * (1 + 8 * eps);
    const Tensor L = l.to(DType::float64), U = u.to(DType::float64);
    const Tensor m = line.slope.to(DType::float64), o = line.offset.to(DType::float64);
    const Tensor r = line.radius.to(DType::float64);
    for (int i = 0; i <= 32; ++i) {
        const Tensor x = (L + (U - L) * (double(i) / 32)).maximum(L).minimum(U);
        const Tensor f = a == Activation::sigmoid ? x.sigmoid() : x.tanh();
        ok = ok && (f - (m.multiply(x) + o)).abs().less_equal(r).min().item() > 0;
    }
    return ok;
}

/// The lines on every interval, the backend's dtypes.
void lines_hold(const std::string &b) {
    Rng rng(5);
    for (const DType dtype : {DType::float64, DType::float32}) {
        if (b == "lean" && dtype == DType::float32) {
            continue; // lean has no float32
        }
        for (const Activation a : {Activation::sigmoid, Activation::tanh}) {
            const std::string name = b + (a == Activation::tanh ? " tanh" : " sigmoid") +
                                     (dtype == DType::float32 ? " float32" : " float64");
            for (const double scale : {1.0, 10.0, 60.0}) {
                const auto [l, u] = aux_wide(rng, 400, scale);
                check(aux_holds(a, l.to(dtype), u.to(dtype)), name + ": the line holds");
            }
            const auto [l, u] = aux_narrow(dtype);
            check(aux_holds(a, l.to(dtype), u.to(dtype)), name + ": a narrow line holds");
        }
    }
}

/// The derivatives against central differences on intervals of a width of 0.05 and more.
void derivatives(const std::string &b) {
    Rng rng(6);
    const auto [c, r] = aux_wide(rng, 300, 4.0);
    const Tensor l = c - 0.05, u = c + 0.05 + r.abs();
    const double h = 1e-6;
    for (const Activation a : {Activation::sigmoid, Activation::tanh}) {
        const LineJacobian J = priv_bounds_jacobian(a, l, u);
        const PrivLine lp = priv_bounds_line(a, l + h, u), lm = priv_bounds_line(a, l - h, u);
        const PrivLine up = priv_bounds_line(a, l, u + h), um = priv_bounds_line(a, l, u - h);
        const auto near = [&](const Tensor &J_, const Tensor &p, const Tensor &m) {
            return (J_ - (p - m) * (0.5 / h)).abs().max().item() < 1e-6;
        };
        check(near(J.m_l, lp.slope, lm.slope) && near(J.m_u, up.slope, um.slope) &&
                  near(J.o_l, lp.offset, lm.offset) && near(J.o_u, up.offset, um.offset) &&
                  near(J.r_l, lp.radius, lm.radius) && near(J.r_u, up.radius, um.radius),
              b + ": the line's derivatives are the difference quotients");
    }
}

/// Autograd through the line: finite and bounded on every interval, the hand-written derivatives.
void autograd() {
    const BackendScope scope("torch");
    Rng rng(7);
    for (const DType dtype : {DType::float64, DType::float32}) {
        for (const Activation a : {Activation::sigmoid, Activation::tanh}) {
            for (const auto &[l0, u0] : {aux_wide(rng, 400, 10.0), aux_narrow(dtype)}) {
                const torch::Tensor l = to_torch(l0.to(dtype)).detach().requires_grad_(true);
                const torch::Tensor u = to_torch(u0.to(dtype)).detach().requires_grad_(true);
                const PrivLine line = priv_bounds_line(a, from_torch(l), from_torch(u));
                const LineJacobian J = priv_bounds_jacobian(a, l0.to(dtype), u0.to(dtype));
                const std::pair<Tensor, std::pair<Tensor, Tensor>> parts[] = {
                    {line.slope, {J.m_l, J.m_u}},
                    {line.offset, {J.o_l, J.o_u}},
                    {line.radius, {J.r_l, J.r_u}}};
                // the largest derivative, and how far the two ways differ
                double largest = 0, differ = 0;
                bool finite = true;
                for (const auto &[y, d] : parts) {
                    const auto g = torch::autograd::grad({to_torch(y).sum()}, {l, u}, {}, true);
                    const torch::Tensor by_hand[] = {to_torch(d.first), to_torch(d.second)};
                    for (int i = 0; i < 2; ++i) {
                        finite = finite && torch::isfinite(g[std::size_t(i)]).all().item<bool>() &&
                                 torch::isfinite(by_hand[i]).all().item<bool>();
                        differ = std::max(
                            differ, (g[std::size_t(i)] - by_hand[i]).abs().max().item<double>());
                        largest = std::max({largest, g[std::size_t(i)].abs().max().item<double>(),
                                            by_hand[i].abs().max().item<double>()});
                    }
                }
                check(finite, "autograd through a line is finite");
                check(largest < 1.5, "the derivatives of a line stay bounded");
                check(differ < (dtype == DType::float64 ? 1e-7 : 2e-3),
                      "autograd's derivatives are the hand-written ones");
            }
        }
    }
}

/// A second derivative through the line is an error, not a silent zero; create_graph alone is not.
void second_derivative() {
    const BackendScope scope("torch");
    for (const Activation a : {Activation::sigmoid, Activation::tanh}) {
        const torch::Tensor l = torch::full({1, 3}, -0.5, torch::kDouble).requires_grad_(true);
        const torch::Tensor u = torch::full({1, 3}, 0.75, torch::kDouble).requires_grad_(true);
        const PrivLine line = priv_bounds_line(a, from_torch(l), from_torch(u));
        const LineJacobian J =
            priv_bounds_jacobian(a, from_torch(l.detach()), from_torch(u.detach()));
        // a loss, its gradient with a graph, and that gradient once more
        const torch::Tensor y = to_torch(line.offset).sum() + to_torch(line.slope).square().sum();
        const auto g = torch::autograd::grad({y}, {l, u}, {}, true, true);
        const torch::Tensor by_hand =
            to_torch(J.o_l) + to_torch(line.slope).detach() * to_torch(J.m_l) * 2.0;
        check((g[0] - by_hand).abs().max().item<double>() < 1e-12,
              "the first derivative with create_graph is the hand-written one");
        for (const torch::Tensor &first : g) {
            bool refused = false;
            try {
                torch::autograd::grad({first.sum()}, {l}, {}, true, false, true);
            } catch (const std::exception &e) {
                refused = std::string(e.what()).find("second derivative") != std::string::npos;
            }
            check(refused, "a second derivative through the line is refused");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    for (const std::string b : {"lean", "eigen", "torch"}) {
        const BackendScope scope(b);
        lines_hold(b);
        derivatives(b);
    }
    autograd();
    second_derivative();
    return test::finish("the sigmoid's and tanh's line by the secant");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
