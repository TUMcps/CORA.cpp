// test_neural_network_poly_error - the error of a fitted polynomial of relu, sigmoid and tanh
//
// priv_poly_error without the oracle: the fit of a narrow range whose error an older computation
// put below the true one, random fits and ranges against the largest sampled difference (enclosed,
// and close to it), a range of one point, the ReLU on each side of 0, and a NaN, which is refused.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Niklas Kochdumper, Sebastian Sigl
// CORA: nn/layers/nonlinear/@nnActivationLayer/computeApproxPoly.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "nn/neural_network/private/priv_activation_poly.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The activation in long double, which the sampled error is measured against.
long double aux_f(Activation a, long double x) {
    if (a == Activation::relu) {
        return std::max(x, 0.0L);
    }
    return a == Activation::tanh ? std::tanh(x) : 1.0L / (1.0L + std::exp(-x));
}

/// The largest |f - p| at 2001 points of [l, u], and at 0 where the range holds it.
double aux_sampled(Activation a, const std::vector<double> &p, double l, double u) {
    std::vector<double> points{u};
    for (int j = 0; j < 2000; ++j) {
        points.push_back(l + (u - l) * double(j) / 2000.0);
    }
    if (l < 0 && 0 < u) {
        points.push_back(0.0);
    }
    long double worst = 0;
    for (const double x : points) {
        long double v = 0;
        for (const double c : p) {
            v = v * x + c;
        }
        worst = std::max(worst, std::abs(aux_f(a, x) - v));
    }
    return double(worst);
}

/// The narrow range whose line an error of grid and roots rounded down to 9.21111e-14.
void witness(const std::string &b) {
    const double l = 3.2336141667822007, u = 3.2336207709996807;
    const PrivApprox a = priv_approx_poly(Activation::sigmoid, l, u, 1, PolyMethod::regression);
    check(a.d >= aux_sampled(Activation::sigmoid, a.coeffs, l, u),
          b + ": the line of a narrow range holds the sigmoid");
    check(a.d < 9.22e-14, b + ": and its error is not above 9.22e-14");
}

/// Random ranges and orders: the error holds the sampled one and is within a twentieth of it.
void random_ranges(const std::string &b) {
    Rng rng(5);
    bool encloses = true, tight = true;
    for (const Activation a : {Activation::relu, Activation::sigmoid, Activation::tanh}) {
        for (int order = 1; order <= 5; ++order) {
            double middle = 0.0, half = 0.0;
            rng.uniform(&middle, 1, -1.0, 1.0);
            rng.uniform(&half, 1, 1.0, 3.0);
            const double l = middle - half, u = middle + half;
            const PrivApprox p = priv_approx_poly(a, l, u, order, PolyMethod::regression);
            const double sampled = aux_sampled(a, p.coeffs, l, u);
            // the rounding of the fit's evaluation at round to nearest
            encloses = encloses && sampled <= p.d + 1e-14;
            tight = tight && p.d <= 1.05 * sampled + 1e-10;
        }
    }
    check(encloses, b + ": random ranges, the error holds the sampled difference");
    check(tight, b + ": and is within a twentieth of it");
}

/// A range of one point, the pieces of the ReLU, the count of cells and the inputs refused.
void edges(const std::string &b) {
    const PrivApprox point =
        priv_approx_poly(Activation::sigmoid, 0.3, 0.3, 3, PolyMethod::regression);
    check(point.d <= 1e-15 && aux_sampled(Activation::sigmoid, point.coeffs, 0.3, 0.3) <= 1e-15,
          b + ": a range of one point is the tangent");
    // the ReLU on one side of 0 is a line, on both sides the larger of the two pieces
    const PrivApprox below = priv_poly_error(Activation::relu, {0.0, 0.0}, -2.0, -1.0);
    const PrivApprox above = priv_poly_error(Activation::relu, {1.0, 0.0}, 1.0, 2.0);
    check(below.d == 0.0 && above.d == 0.0, b + ": a ReLU on one side of 0 has no error");
    const PrivApprox both = priv_poly_error(Activation::relu, {0.0, 0.0}, -1.0, 2.0, 1);
    check(both.d == 1.0 && both.coeffs.back() == 1.0, b + ": the constant to 0, x in the middle");
    // the cells left out: 64 for the ReLU, 1024 for the smooth activations
    const std::vector<double> parabola{0.3, 0.4, 0.1};
    for (const auto &[a, cells] : {std::pair{Activation::relu, 64}, {Activation::tanh, 1024}}) {
        check(priv_poly_error(a, parabola, -1.0, 2.0).d ==
                  priv_poly_error(a, parabola, -1.0, 2.0, cells).d,
              b + ": the cells of the activation");
    }
    // more cells do not widen a smooth activation's error by more than rounding
    const PrivApprox coarse = priv_poly_error(Activation::tanh, {0.5, 0.0}, -2.0, 2.0, 16);
    const PrivApprox fine = priv_poly_error(Activation::tanh, {0.5, 0.0}, -2.0, 2.0, 4096);
    check(fine.d <= coarse.d + 1e-15, b + ": finer cells, no larger error");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    check(test::raises([&] { priv_poly_error(Activation::sigmoid, {nan, 0.0}, 0.0, 1.0); },
                       Error::out_of_float_range),
          b + ": a NaN coefficient is refused");
    check(test::raises([&] { priv_poly_error(Activation::relu, {1.0, 0.0}, -1.0, nan); },
                       Error::out_of_float_range),
          b + ": a NaN end is refused");
    // 0 x^2 is NaN at the far end, while the curvature of the fit stays finite
    check(
        test::raises([&] { priv_poly_error(Activation::sigmoid, {0.0, 1.0, 0.0}, -1e200, 1.0, 1); },
                     Error::out_of_float_range),
        b + ": a NaN value of the fit is refused");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        witness(b);
        random_ranges(b);
        edges(b);
    });
    return test::finish("neuralNetwork poly error");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
