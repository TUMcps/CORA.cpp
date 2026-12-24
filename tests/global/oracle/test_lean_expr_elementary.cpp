// test_lean_expr_elementary - Expr elementary functions against the CORALean oracle
//
// sin, cos, log, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, the square root and the powers
// of a variable, enclosed over
// an interval: the range is the interval operation of the interval, so the bounds agree bit for bit
// with the oracle's at dtype nearest. atanh stays out as in test_lean_interval_elementary (the
// oracle keeps the bracket of the unchecked roundings there). Constant factors, and the refusal of
// a range with a pole.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       24-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// ORACLE: coracpp/expr/enclose
// ORACLE: contSet/@interval/log.m
// ORACLE: contSet/@interval/asin.m
// ORACLE: contSet/@interval/acos.m
// ORACLE: contSet/@interval/atan.m
// ORACLE: contSet/@interval/sinh.m
// ORACLE: contSet/@interval/cosh.m
// ORACLE: contSet/@interval/tanh.m
// ORACLE: contSet/@interval/asinh.m
// ORACLE: contSet/@interval/acosh.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/interval.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kTerms = 20;

/// One function on intervals of the domain [low, high]: the range of f(x) over the interval, the
/// oracle's.
template <class F, class G>
void aux_function(const std::string &name, double low, double high, F f, G theirs) {
    test::oracle::run("interval." + name, [&](test::oracle::Random &rnd) {
        for (const int n : {1, 4, 6}) {
            std::vector<double> a(n), b(n);
            for (int i = 0; i < n; ++i) {
                a[i] = rnd.uniform(low, high);
                b[i] = rnd.uniform(low, high);
                if (a[i] > b[i]) {
                    std::swap(a[i], b[i]);
                }
            }
            const Interval I(test::vec(a), test::vec(b));
            const Range box(I.inf().reshape({n, 1}), I.sup().reshape({n, 1}));
            const Range r = f(Expr::var(0)).enclose({box});
            test::oracle::check(Interval(r.lo.reshape({n}), r.hi.reshape({n})),
                                theirs(lean::Interval(I)));
        }
    });
}

/// sin and cos over intervals of the width up to `width`, which reaches past extremal points and
/// zeros: CORALean's sinRange and cosRange.
template <class F, class G>
void aux_trig(const std::string &name, F f, G theirs) {
    test::oracle::run("interval." + name, [&](test::oracle::Random &rnd) {
        for (const double width : {0.01, 0.5, 1.5, 3.0, 8.0}) {
            constexpr int n = 40;
            std::vector<double> a(n), b(n);
            for (int i = 0; i < n; ++i) {
                a[i] = rnd.uniform(-7, 7);
                b[i] = a[i] + rnd.uniform(0, width);
            }
            const Interval I(test::vec(a), test::vec(b));
            const Range box(I.inf().reshape({n, 1}), I.sup().reshape({n, 1}));
            const Range r = f(Expr::var(0)).enclose({box});
            test::oracle::check(Interval(r.lo.reshape({n}), r.hi.reshape({n})),
                                theirs(lean::Interval(I)));
        }
    });
}

/// The square root and the powers 2 to 7 and -3 over intervals around 0, each the operation that
/// DynExpr.encloseFloat takes (a negative power the quotient of 1 by the positive one).
void aux_powers() {
    test::oracle::run("interval.power", [&](test::oracle::Random &rnd) {
        for (const double width : {0.01, 0.5, 2.0, 8.0}) {
            constexpr int n = 40;
            std::vector<double> a(n), b(n), c(n), d(n);
            for (int i = 0; i < n; ++i) {
                a[i] = rnd.uniform(-4, 4);
                b[i] = a[i] + rnd.uniform(0, width);
                c[i] = rnd.uniform(0, 4);
                d[i] = c[i] + rnd.uniform(0, width);
            }
            const Interval I(test::vec(a), test::vec(b)), J(test::vec(c), test::vec(d));
            const Range box(I.inf().reshape({n, 1}), I.sup().reshape({n, 1}));
            const Range pos(J.inf().reshape({n, 1}), J.sup().reshape({n, 1}));
            // the powers 2 to 7
            for (int k = 2; k <= 7; ++k) {
                const Range r = pow(Expr::var(0), k).enclose({box});
                test::oracle::check(Interval(r.lo.reshape({n}), r.hi.reshape({n})),
                                    lean::Interval(I).power(k));
            }
            // the square root of a range that is not negative
            const Range r = sqrt(Expr::var(0)).enclose({pos});
            test::oracle::check(Interval(r.lo.reshape({n}), r.hi.reshape({n})),
                                lean::Interval(J).sqrt(kTerms));
            // the power -3 of a range away from 0
            const Interval K(test::vec(c) + 0.25, test::vec(d) + 0.25);
            const Range away(K.inf().reshape({n, 1}), K.sup().reshape({n, 1}));
            const Range q = pow(Expr::var(0), -3).enclose({away});
            const Interval one(Tensor::ones({n}), Tensor::ones({n}));
            test::oracle::check(Interval(q.lo.reshape({n}), q.hi.reshape({n})),
                                lean::Interval(one).rdivide(lean::Interval(K).power(3)));
        }
    });
}

/// Constant factors and divisors against the oracle's interval product, and what must be
/// refused (our side alone): one pole of tan inside the range, divisors that end at 0.
void aux_edges() {
    const Expr x = Expr::var(0);
    const Range box(test::vec({1.0}).reshape({1, 1}), test::vec({2.0}).reshape({1, 1}));
    const Interval I(test::vec({1.0}), test::vec({2.0}));
    const auto same = [&](const Expr &f, double factor) {
        const Range r = f.enclose({box});
        const Interval k(test::vec({factor}), test::vec({factor}));
        test::oracle::check(Interval(r.lo.reshape({1}), r.hi.reshape({1})),
                            lean::Interval(I).times(lean::Interval(k)));
    };
    same(x * 3.0, 3.0);
    same(0.3 * x, 0.3);
    same(x / 3.0, 1.0 / 3.0);
    for (const Expr &f : {tan(x), 1.0 / (x - 2.0), 1.0 / (x - 1.0)}) {
        test::check(test::raises([&] { f.enclose({box}); }, Error::out_of_domain),
                    "enclose: a pole is refused");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    using L = const lean::Interval &;
    using E = const Expr &;
    aux_function(
        "log", 0.01, 50, [](E x) { return log(x); }, [](L I) { return I.log(kTerms, kTerms); });
    aux_function(
        "atan", -10, 10, [](E x) { return atan(x); }, [](L I) { return I.atan(kTerms, kTerms); });
    // the hyperbolic functions
    aux_function("sinh", -5, 5, [](E x) { return sinh(x); }, [](L I) { return I.sinh(kTerms); });
    aux_function("cosh", -5, 5, [](E x) { return cosh(x); }, [](L I) { return I.cosh(kTerms); });
    aux_function("tanh", -5, 5, [](E x) { return tanh(x); }, [](L I) { return I.tanh(kTerms); });
    // the inverse functions
    aux_function(
        "asin", -1, 1, [](E x) { return asin(x); }, [](L I) { return I.asin(kTerms, kTerms); });
    aux_function(
        "acos", -1, 1, [](E x) { return acos(x); }, [](L I) { return I.acos(kTerms, kTerms); });
    aux_function(
        "asinh", -10, 10, [](E x) { return asinh(x); },
        [](L I) { return I.asinh(kTerms, kTerms); });
    aux_function(
        "acosh", 1, 30, [](E x) { return acosh(x); }, [](L I) { return I.acosh(kTerms, kTerms); });
    // sine and cosine
    aux_trig("sin", [](E x) { return sin(x); }, [](L I) { return I.sin(kTerms); });
    aux_trig("cos", [](E x) { return cos(x); }, [](L I) { return I.cos(kTerms); });
    // the square root and the powers
    aux_powers();
    test::oracle::run("interval.times", [](test::oracle::Random &) { aux_edges(); });
    return test::finish("lean expr elementary");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
