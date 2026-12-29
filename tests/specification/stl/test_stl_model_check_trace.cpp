// test_stl_model_check_trace - whether a sampled trace satisfies a formula

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/modelCheckTrace.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/stl.h"
#include "stl_exact_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <math.h>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The trace (sin t, cos 3t) at the times 0, 0.1, ..., 2 (the cases were run in MATLAB's CORA).
void aux_trace(Tensor &x, std::vector<double> &t) {
    std::vector<double> d;
    for (int i = 0; i <= 20; ++i) {
        t.push_back(0.1 * i);
        d.push_back(std::sin(0.1 * i));
        d.push_back(std::cos(0.3 * i));
    }
    x = Tensor::from_data(d, {21, 2});
}

/// The formulas on traces, by the results of CORA.
void run(const std::string &b) {
    const auto v = StlExpr::variables("x", 2);
    const StlExpr &x1 = v[0], &x2 = v[1];
    Tensor x;
    std::vector<double> t;
    aux_trace(x, t);

    // the example of CORA's header: a quarter circle
    std::vector<double> d, tq;
    for (int i = 0; i <= 157; ++i) {
        const double phi = -M_PI / 2 + 0.01 * i;
        d.push_back(std::cos(phi)), d.push_back(std::sin(phi));
        tq.push_back(i / 157.0);
    }
    const Stl eq = (x2 < -0.5).until(x1 > 0.5, StlInterval(0, 1));
    check(eq.model_check_trace(Tensor::from_data(d, {158, 2}), tq), b + ": the header example");

    // the results MATLAB gives on the trace
    const Stl p = x1 > 0.8, q = x2 > -0.5;
    check((x1 < 0.5).model_check_trace(x, t), b + ": predicate");
    check(p.finally(StlInterval(0, 1)).model_check_trace(x, t), b + ": finally");
    check(!(x2 > -0.9).globally(StlInterval(0.5, 1.2)).model_check_trace(x, t), b + ": globally");
    check((x1 < 0.9).release(q, StlInterval(0, 1)).model_check_trace(x, t), b + ": release");
    check(!q.until(p, StlInterval(0.2, 1)).model_check_trace(x, t), b + ": until");
    check(!(x1 > 0.3).next(0.3).model_check_trace(x, t), b + ": next");
    check(((x1 + x2 > 0.0).globally(StlInterval(0, 0.3)))
              .finally(StlInterval(0, 1))
              .model_check_trace(x, t),
          b + ": nested");
    check(((x1 < 0.5) | (x2 < -0.8).finally(StlInterval(0, 0.5))).model_check_trace(x, t),
          b + ": or");
    check(((x1 < 0.5) | (x2 < 0.0)).globally(StlInterval(0, 1)).model_check_trace(x, t),
          b + ": globally of or");
    check((((x1 > 0.5) & (x2 > 0.0)) | (x1 < -0.2))
              .finally(StlInterval(0, 2))
              .model_check_trace(x, t),
          b + ": and, or");
    // a power, which CORA's own code cannot evaluate
    check((x1.power(2) < 0.7).globally(StlInterval(0, 1)).model_check_trace(x, t) == false,
          b + ": power");

    // a window that ends at the last sample is read in full, also under a negation (CORA: false)
    const std::vector<double> t3 = {0.0, 1.0, 2.0};
    const Tensor x3 = Tensor::from_data({1.0, 1.0, 1.0, 1.0, 1.0, 1.0}, {3, 2});
    const Stl r = (x1 < 0.0).release(x2 > 0.0, StlInterval(0, 2));
    check(r.model_check_trace(x3, t3), b + ": release up to the last sample");
    check(!r.not_().model_check_trace(x3, t3), b + ": not release");
    // the windows count from the first sample (CORA reads the absolute times)
    const Tensor step = Tensor::from_data({0.0, 0.0, 1.0, 0.0, 0.0, 0.0}, {3, 2});
    check((x1 > 0.5).finally(StlInterval(0, 1)).model_check_trace(step, {5.0, 6.0, 7.0}),
          b + ": a trace from time 5");
    check(test::raises([&] { p.model_check_trace(x3, {2.0, 1.0, 0.0}); }, Error::wrong_value),
          b + ": times that decrease");

    // invalid input and the checks off
    std::vector<double> bad = t;
    bad[3] += 0.01;
    check(test::raises([&] { p.model_check_trace(x, bad); }, Error::not_supported),
          b + ": not uniform");
    check(test::raises([&] { p.model_check_trace(x, {0.0, 1.0}); }, Error::wrong_value),
          b + ": sizes");
    {
        ChecksScope off(false);
        check(!Stl(false).model_check_trace(x, t), b + ": checks off");
    }
}

/// The verdict is the semantics on the samples of a trace long enough for the formula, with windows
/// between samples and of length 0, and traces that do not start at 0.
void run_random(const std::string &b) {
    Rng rng(37);
    for (int trial = 0; trial < 1500; ++trial) {
        const Stl phi = stl_exact::random_formula(rng, 1 + trial % 3);
        // samples every 1, 2 or 4 eighths, from a time on the grid of the samples
        const int64_t stride = int64_t{1} << (trial % 3);
        const int64_t m = stl_exact::units(phi.maximum_time()) / stride + 2 + 12;
        const stl_exact::Signal s = stl_exact::random_signal(rng, m);
        const int64_t first = stl_exact::pick(rng, 3) == 0 ? stl_exact::pick(rng, 40) : 0;
        std::vector<double> t, data;
        for (int64_t i = 0; i < m; ++i) {
            t.push_back(static_cast<double>((first + i) * stride) / stl_exact::kUnits);
            data.push_back(s[static_cast<std::size_t>(i)][0]);
            data.push_back(s[static_cast<std::size_t>(i)][1]);
        }
        // the columns are the variables of the formula: x1 alone or x1, x2
        const Tensor X = Tensor::from_data(data, {m, 2});
        check(phi.model_check_trace(X, t) == stl_exact::holds(phi, s, 0, stride),
              b + ": " + phi.to_string());
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    run_random("eigen");
    return test::finish("test_stl_model_check_trace");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
