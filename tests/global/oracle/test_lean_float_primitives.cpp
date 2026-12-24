// test_lean_float_primitives - the rounded scalars and boxes against CORALean
//
// CORA.cpp's copies of the float layer's primitives (priv_float_scalars.h, priv_krylov_rounding.h,
// scalar_interval.h) against CORALean's definitions (op floatPrimitives.calls), bit for bit at
// nearest, on seeded random finite inputs: factorialDown, powUp, taylorCoeffBounds,
// expRemainderBound, corrCoeffLowTight (and the Bernoulli bound past 1024), the halving,
// normUpperBound of interval and dense matrices, the box scaling (Interval.smul), the interval and
// the dense matrix products (Interval.matMul, matMulUp), absolute, maximum, minimum, half,
// maximumOver and sumUp, each inside the hypothesis of its bound theorem (the oracle refuses a
// call outside it), and the interval arithmetic of scalars (plus, minus, negation, meet, times
// with and without 0 * Inf taken as 0, square). The functions that compute on tensors
// (priv_float_smul) are compared on the lean pass; priv_lin_comb orders its generators as CORA
// does, and is compared through the closed-form step (test_lean_linear_sys_closed_form_step).

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: coracpp/global/float_primitives
// CORA.cpp: coracpp/global/scalar_interval

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "dynamics/linear_sys/private/priv_float_scalars.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "global/scalar_interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using cora::Json;
using cora::detail::ScalarInterval;
namespace dyn = cora::dynamics;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A scalar for the wire: NaN is null, the infinities "inf" and "-inf".
Json aux_scalar(double x) {
    if (std::isnan(x)) {
        return Json();
    }
    if (std::isinf(x)) {
        return Json(x > 0 ? "inf" : "-inf");
    }
    return Json(cora::lean::Tensor::encode(x));
}

/// A list of scalars for the wire.
Json aux_scalars(const std::vector<double> &v) {
    Json out = Json::array();
    for (double x : v) {
        out.push(aux_scalar(x));
    }
    return out;
}

/// A scalar of the wire.
double aux_read(const Json &j) {
    if (j.is_null()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (j.text == "inf" || j.text == "-inf") {
        return j.text == "inf" ? std::numeric_limits<double>::infinity()
                               : -std::numeric_limits<double>::infinity();
    }
    return cora::lean::Tensor::decode(j.text);
}

/// The calls of one request and CORA.cpp's values, flattened, with a name each.
struct Calls {
    Json calls = Json::array();
    std::vector<std::vector<double>> values;
    std::vector<std::string> names;

    /// A call {"f": f, ...} and CORA.cpp's value (one or more numbers, or two matrices).
    void add(Json call, std::vector<double> value, std::string name) {
        calls.push(std::move(call));
        values.push_back(std::move(value));
        names.push_back(std::move(name));
    }

    /// Every value the same as the oracle's, number by number (a list of lists flattened).
    void compare() const {
        Json request = Json::object();
        request.set("op", "floatPrimitives.calls")
            .set("dtype", cora::lean::dtype())
            .set("calls", calls);
        const Json reply = cora::lean::call(request);
        const Json &out = reply.at("values");
        test::check(out.size() == values.size(), "one value per call");
        for (std::size_t k = 0; k < values.size() && k < out.size(); ++k) {
            std::vector<double> lean;
            aux_flatten(out[k], lean);
            bool same = lean.size() == values[k].size();
            for (std::size_t i = 0; same && i < lean.size(); ++i) {
                same = lean[i] == values[k][i] || (std::isnan(lean[i]) && std::isnan(values[k][i]));
            }
            test::check(same, names[k]);
        }
    }

    /// The numbers of a value of the wire, in order.
    static void aux_flatten(const Json &j, std::vector<double> &out) {
        if (j.kind == Json::Kind::array) {
            for (std::size_t i = 0; i < j.size(); ++i) {
                aux_flatten(j[i], out);
            }
        } else {
            out.push_back(aux_read(j));
        }
    }
};

/// A call to f.
Json aux_call(const char *f) { return Json::object().set("f", f); }

/// n * n numbers in [lo, hi).
std::vector<double> aux_matrix(oracle::Random &rnd, std::size_t n, double lo, double hi) {
    std::vector<double> M(n * n);
    for (double &x : M) {
        x = rnd.uniform(lo, hi);
    }
    return M;
}

/// Two matrices, one after the other.
std::vector<double> aux_cat(std::vector<double> a, const std::vector<double> &b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

/// The interval matrix [inf, sup] of a random center and a nonnegative radius.
std::pair<std::vector<double>, std::vector<double>> aux_box(oracle::Random &rnd, std::size_t n) {
    std::vector<double> inf = aux_matrix(rnd, n, -2.0, 2.0), sup(n * n);
    for (std::size_t e = 0; e < n * n; ++e) {
        sup[e] = inf[e] + rnd.uniform(0.0, 0.5);
    }
    return {std::move(inf), std::move(sup)};
}

/// The scalars of the series and their bounds.
void aux_series(Calls &c, oracle::Random &rnd) {
    for (int k = 0; k <= 25; ++k) {
        c.add(aux_call("factorial").set("k", k), {dyn::priv_float_factorial(k)}, "factorial");
        const double a = rnd.uniform(0.0, 3.0), r = rnd.uniform(0.0, 2.0);
        c.add(aux_call("power").set("k", k).set("a", aux_scalar(a)), {dyn::priv_float_power(k, a)},
              "power");
        const auto [lo, hi] = dyn::priv_float_taylor_coeff(r, k);
        c.add(aux_call("taylorCoeff").set("r", aux_scalar(r)).set("k", k), {lo, hi}, "taylorCoeff");
        // the oracle answers only where the bound holds: nrm <= (eta + 2) / 2
        const double nrm = rnd.uniform(0.0, std::min(1.5, 0.5 * (k + 2)));
        c.add(aux_call("remainderBound").set("nrm", aux_scalar(nrm)).set("eta", k),
              {dyn::priv_float_remainder_bound(nrm, k)}, "remainderBound");
        const double dt = rnd.uniform(0.001, 10.0);
        c.add(aux_call("halved").set("a", aux_scalar(dt)).set("s", k),
              {dyn::priv_float_halved(dt, k)}, "halved");
    }
    // the tight correction coefficient, and the Bernoulli bound where it is the tight one
    for (int i : {2, 3, 4, 5, 7, 10, 16, 33, 100, 513, 1000, 1024, 1025, 2000}) {
        c.add(aux_call("corrCoeffLowTight").set("i", i), {dyn::priv_float_corr_coeff_low_tight(i)},
              "corrCoeffLowTight " + std::to_string(i));
        if (i > 1024) {
            c.add(aux_call("corrCoeffLowTight").set("i", i), {dyn::priv_float_corr_coeff_low(i)},
                  "corrCoeffLow " + std::to_string(i));
        }
    }
}

/// The matrices: norms, scalings and products.
void aux_matrices(Calls &c, oracle::Random &rnd, bool lean_pass) {
    for (std::size_t n : {1, 2, 3, 5}) {
        const auto [inf, sup] = aux_box(rnd, n);
        const auto [inf2, sup2] = aux_box(rnd, n);
        const dyn::DenseMat M = aux_matrix(rnd, n, -3.0, 3.0), L = aux_matrix(rnd, n, -1.0, 1.0);
        const std::string at = " n = " + std::to_string(n);
        // the norm of a dense matrix is that of its point interval
        c.add(aux_call("normUpperBound")
                  .set("n", n)
                  .set("inf", aux_scalars(M))
                  .set("sup", aux_scalars(M)),
              {dyn::priv_float_dense_norm(M, n)}, "dense norm" + at);
        // the scalings by a number within [lo, hi] and by one number
        const double lo = rnd.uniform(-1.0, 0.5), hi = lo + rnd.uniform(0.0, 1.0);
        const auto [b_inf, b_sup] = dyn::priv_float_dense_box_scale(lo, hi, M);
        c.add(aux_call("smul")
                  .set("n", n)
                  .set("lo", aux_scalar(lo))
                  .set("hi", aux_scalar(hi))
                  .set("inf", aux_scalars(M))
                  .set("sup", aux_scalars(M)),
              aux_cat(b_inf, b_sup), "box scale" + at);
        const dyn::DenseMat S = dyn::priv_float_dense_scale(lo, M);
        c.add(aux_call("smul")
                  .set("n", n)
                  .set("lo", aux_scalar(lo))
                  .set("hi", aux_scalar(lo))
                  .set("inf", aux_scalars(M))
                  .set("sup", aux_scalars(M)),
              aux_cat(S, S), "scale" + at);
        // the products
        c.add(aux_call("matMul").set("n", n).set("L", aux_scalars(L)).set("R", aux_scalars(M)),
              dyn::priv_float_dense_matmul(L, M, n), "dense product" + at);
        const auto [p_lo, p_hi] = dyn::priv_float_interval_matmul(inf, sup, inf2, sup2, n);
        c.add(aux_call("intervalMatMul")
                  .set("n", n)
                  .set("Ainf", aux_scalars(inf))
                  .set("Asup", aux_scalars(sup))
                  .set("Binf", aux_scalars(inf2))
                  .set("Bsup", aux_scalars(sup2)),
              aux_cat(p_lo, p_hi), "interval product" + at);
        // the interval matrices of the tensor backend: the norm and the scaling
        if (lean_pass) {
            const cora::Shape shape{int64_t(n), int64_t(n)};
            const cora::sets::Interval I = cora::sets::Interval::matrix(
                cora::Tensor::from_data(inf, shape), cora::Tensor::from_data(sup, shape));
            c.add(aux_call("normUpperBound")
                      .set("n", n)
                      .set("inf", aux_scalars(inf))
                      .set("sup", aux_scalars(sup)),
                  {dyn::priv_float_norm_upper_bound(I)}, "interval norm" + at);
            const cora::sets::Interval R = dyn::priv_float_smul(I, lo, hi);
            c.add(aux_call("smul")
                      .set("n", n)
                      .set("lo", aux_scalar(lo))
                      .set("hi", aux_scalar(hi))
                      .set("inf", aux_scalars(inf))
                      .set("sup", aux_scalars(sup)),
                  aux_cat(R.inf().data(), R.sup().data()), "interval scale" + at);
        }
    }
}

/// CORALean's exact choices, halving and sums (priv_krylov_rounding.h).
void aux_choices(Calls &c, oracle::Random &rnd) {
    // a NaN operand stays; the halves of the smallest normal and subnormal numbers underflow
    const double specials[] = {0.0,
                               1.0,
                               -2.5,
                               std::ldexp(1.0, -1022),
                               std::ldexp(1.0, -1074),
                               3e300,
                               std::numeric_limits<double>::quiet_NaN()};
    for (double a : specials) {
        c.add(aux_call("absolute").set("a", aux_scalar(a)), {dyn::lean_absolute(a)}, "absolute");
        c.add(aux_call("half").set("a", aux_scalar(a)), {dyn::lean_half(a)}, "half");
        for (double b : specials) {
            c.add(aux_call("maximum").set("a", aux_scalar(a)).set("b", aux_scalar(b)),
                  {dyn::lean_maximum(a, b)}, "maximum");
            c.add(aux_call("minimum").set("a", aux_scalar(a)).set("b", aux_scalar(b)),
                  {dyn::lean_minimum(a, b)}, "minimum");
        }
    }
    for (int n : {0, 1, 2, 7}) {
        std::vector<double> x(static_cast<std::size_t>(n));
        for (double &v : x) {
            v = rnd.uniform(-1e3, 1e3);
        }
        // the last term is the largest once
        if (n == 7) {
            x.back() = 2e3;
        }
        const auto f = [&x](int64_t i) { return x[std::size_t(i)]; };
        c.add(aux_call("maximumOver").set("x", aux_scalars(x)), {dyn::lean_max_over(n, f)},
              "maximumOver");
        c.add(aux_call("sum").set("x", aux_scalars(x)), {dyn::lean_sum(n, f)}, "sum");
    }
}

/// The interval arithmetic of scalars (scalar_interval.h).
void aux_intervals(Calls &c, oracle::Random &rnd) {
    for (int k = 0; k < 20; ++k) {
        // intervals on either side of zero, across it, and points
        const double a = rnd.uniform(-3.0, 3.0), b = rnd.uniform(-3.0, 3.0);
        const ScalarInterval x{a, a + (k % 4 == 0 ? 0.0 : rnd.uniform(0.0, 2.0))};
        const ScalarInterval y{b, b + (k % 5 == 0 ? 0.0 : rnd.uniform(0.0, 2.0))};
        const Json X = aux_scalars({x.lo, x.hi}), Y = aux_scalars({y.lo, y.hi});
        const auto pair = [](const ScalarInterval &r) { return std::vector<double>{r.lo, r.hi}; };
        c.add(aux_call("plus").set("a", X).set("b", Y), pair(x + y), "plus");
        c.add(aux_call("minus").set("a", X).set("b", Y), pair(x - y), "minus");
        c.add(aux_call("uminus").set("a", X), pair(-x), "uminus");
        c.add(aux_call("meet").set("a", X).set("b", Y), pair(cora::detail::meet(x, y)), "meet");
        c.add(aux_call("times").set("a", X).set("b", Y), pair(cora::detail::times(x, y)), "times");
        c.add(aux_call("times").set("a", X).set("b", Y), pair(cora::detail::times_zero_inf(x, y)),
              "times, 0 * Inf as 0");
        c.add(aux_call("square").set("a", X), pair(cora::detail::square(x)), "square");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("floatPrimitives.calls", [](oracle::Random &rnd) {
        Calls c;
        aux_series(c, rnd);
        aux_matrices(c, rnd, oracle::pass() == "lean");
        aux_choices(c, rnd);
        aux_intervals(c, rnd);
        c.compare();
    });
    return test::finish("lean float primitives");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
