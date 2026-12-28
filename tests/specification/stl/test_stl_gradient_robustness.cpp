// test_stl_gradient_robustness - the gradient against central differences
//
// For random traces and every temporal operator, the gradient of the smooth robustness
// equals the central difference of its value, and far from switching the value is the robustness.
//
// Syntax:
//           ctest -R test_stl_gradient_robustness

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@stl/gradientRobustness.m
// PROPERTY: specification/@stl/gradientRobustness.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Formulas of every operator over two variables, on the times 0, 0.1, ..., 0.8.
std::vector<Stl> aux_formulas() {
    const std::vector<StlExpr> x = StlExpr::variables("x", 2);
    const Stl a = x[0]<0.3, b = x[1]> - 0.2, c = x[0] + 2.0 * x[1] < 0.5;
    const StlInterval w(0.1, 0.4);
    return {a,
            a & b,
            a | b,
            (a & b) | (c & b),
            a.globally(w),
            c.finally(w),
            a.globally(w).finally(w),
            a.until(b, w),
            a.release(b, w),
            b.next(0.2),
            (a.until(c, w)) & b.finally(w)};
}

/// The times of the traces.
std::vector<double> aux_times() {
    std::vector<double> t;
    t.reserve(9);
    for (int k = 0; k < 9; ++k) {
        t.push_back(0.1 * k);
    }
    return t;
}


// The properties ----------------------------------------------------------------------------------

/// The gradient equals the central difference of the value.
void differences() {
    const std::vector<double> t = aux_times();
    Rng rng(5);
    int index = 0;
    // every entry of the trace moved up and down
    for (const Stl &phi : aux_formulas()) {
        const std::vector<double> data = rng.uniform(18, -1.0, 1.0);
        const Tensor x = Tensor::from_data(data, Shape{9, 2});
        const auto [value, grad] = phi.gradient_robustness(x, t);
        const std::vector<double> g = grad.data();
        double worst = 0;
        for (std::size_t i = 0; i < data.size(); ++i) {
            std::vector<double> up = data, down = data;
            up[i] += 1e-6, down[i] -= 1e-6;
            const double d =
                (phi.gradient_robustness(Tensor::from_data(up, Shape{9, 2}), t).first -
                 phi.gradient_robustness(Tensor::from_data(down, Shape{9, 2}), t).first) /
                2e-6;
            worst = std::max(worst, std::abs(d - g[i]));
        }
        check(std::isfinite(value) && worst < 1e-5, "formula " + std::to_string(index) +
                                                        ": the gradient, error " +
                                                        std::to_string(worst));
        ++index;
    }
}

/// Far apart values: the smooth value is the robustness.
void limit() {
    const std::vector<double> t = aux_times();
    Rng rng(9);
    for (const Stl &phi : aux_formulas()) {
        if (phi.to_string().find('&') != std::string::npos ||
            phi.to_string().find('|') != std::string::npos) {
            continue; // the predicates of several halfspaces are no distances
        }
        std::vector<double> data = rng.uniform(18, -1.0, 1.0);
        // far apart values
        for (double &v : data) {
            v *= 1e3;
        }
        const Tensor x = Tensor::from_data(data, Shape{9, 2});
        const double exact = phi.robustness(x, t);
        check(std::abs(phi.gradient_robustness(x, t).first - exact) < 1e-6 * (1 + std::abs(exact)),
              "the robustness in the limit: " + phi.to_string());
    }
}

/// Hand values, an empty window, and what is refused.
void values() {
    const std::vector<StlExpr> x = StlExpr::variables("x", 1);
    const Tensor trace({{1.0}, {3.0}});
    const auto [value, grad] = (x[0] < 2.0).gradient_robustness(trace, {0.0, 1.0});
    check(std::abs(value - 1.0) < 1e-12 && std::abs(grad.data()[0] + 1.0) < 1e-12 &&
              grad.data()[1] == 0,
          "a predicate is read at the first time");
    // no sample in the window
    const Stl never = (x[0] < 2.0).finally(StlInterval(5.0, 6.0));
    const auto [none, zero] = never.gradient_robustness(trace, {0.0, 1.0});
    check(std::isinf(none) && none < 0 && zero.data()[0] == 0, "an empty window");
    const std::vector<StlExpr> y = StlExpr::variables("x", 2);
    check(test::raises(
              [&] { (void)(y[0] * y[1] < 1.0).gradient_robustness(Tensor({{1.0, 1.0}}), {0.0}); },
              Error::not_supported),
          "a nonlinear predicate");
    ChecksScope off(false);
    check(std::abs((x[0] < 2.0).gradient_robustness(trace, {0.0, 1.0}).first - 1.0) < 1e-12,
          "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    differences();
    limit();
    values();
    return test::finish("gradient robustness");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
