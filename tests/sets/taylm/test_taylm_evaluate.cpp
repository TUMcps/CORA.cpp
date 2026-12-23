// test_taylm_evaluate - Taylm::evaluate: expressions on Taylor models

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: CORA applies the function handle of the dynamics to the taylm objects directly
// PROPERTY: contSet/@taylm/times.m
// PROPERTY: coracpp/taylm/evaluate
// PROPERTY: coracpp/taylm/evaluate_range

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "testing.h"

#include <cmath>
#include <functional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Stated property: the model of the Lotka-Volterra flow x1 (3 - 3 x2) over an interval bounds the
/// flow at sampled points.
void flow_property(const std::string &name) {
    Rng rng(9);
    const Expr x1 = Expr::var(0), x2 = Expr::var(1);
    const Expr f = x1 * (Expr(3.0) - x2 * 3.0) + sin(x2) + x1 / (x2 * x2 + 1.0);
    for (int k = 0; k < 20; ++k) {
        std::vector<double> lo(2), w(2), u(2);
        rng.uniform(lo.data(), 2, -2.0, 2.0);
        rng.uniform(w.data(), 2, 0.1, 1.5);
        const Interval I(vec(lo), vec({lo[0] + w[0], lo[1] + w[1]}));
        const auto [bl, bu] = Taylm::evaluate(f, Taylm::from_interval(I)).bounds();
        for (int s = 0; s < 40; ++s) {
            rng.uniform(u.data(), 2, 0.0, 1.0);
            const double a = lo[0] + u[0] * w[0], c = lo[1] + u[1] * w[1];
            const double v = a * (3.0 - 3.0 * c) + std::sin(c) + a / (c * c + 1.0);
            check(bl - 1e-12 <= v && v <= bu + 1e-12, name + ": the model bounds the flow");
        }
    }
}

/// Negation, real and negative integer powers: the model of each holds the values at samples of the
/// interval, and the operators on models are the operations on the values.
void negation_and_powers_property(const std::string &name) {
    const Expr x = Expr::var(0);
    const Interval I(vec({0.5, 1.0}), vec({2.0, 3.0}));
    const std::vector<Taylm> v = Taylm::from_interval(I);
    const std::vector<std::pair<Expr, std::function<double(double)>>> cases = {
        {-x, [](double a) { return -a; }},
        {pow(x, 2.5), [](double a) { return std::pow(a, 2.5); }},
        {pow(x, -2), [](double a) { return 1.0 / (a * a); }},
        {-pow(x, 3) + x, [](double a) { return -a * a * a + a; }}};
    for (const auto &[f, value] : cases) {
        const auto [l, u] = Taylm::evaluate(f, v).bounds();
        bool inside = true;
        for (int k = 0; k <= 15; ++k) {
            const double a = 0.5 + 1.5 * k / 15.0;
            inside = inside && l - 1e-12 <= value(a) && value(a) <= u + 1e-12;
        }
        check(inside, name + ": the model holds the values");
    }
    // the operators on models: a - b and -a hold the differences and the negations of samples
    const auto [dl, du] = (v[0] - v[1]).bounds();
    const auto [nl, nu] = (-v[0]).bounds();
    bool inside = true;
    for (int k = 0; k <= 10; ++k) {
        const double a = 0.5 + 1.5 * k / 10.0, c = 1.0 + 2.0 * k / 10.0;
        inside = inside && dl - 1e-12 <= a - c && a - c <= du + 1e-12 && nl - 1e-12 <= -a &&
                 -a <= nu + 1e-12;
    }
    check(inside, name + ": the difference and the negation of models");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Expr x = Expr::var(0), y = Expr::var(1);
        const std::vector<Taylm> v =
            Taylm::from_interval(Interval(vec({1.0, 2.0}), vec({3.0, 2.0})));
        // (x - 1)^2 + y^2 on [1, 3] x {2}: x - 1 in [0, 2], so [4, 8]
        const Taylm g = Taylm::evaluate(pow(x - 1.0, 2) + pow(y, 2), v);
        check(g.bounds()[0] <= 4.0 + 1e-12 && g.bounds()[1] >= 8.0 - 1e-12, b + ": a polynomial");
        // 2x - x - x is 0 through the expression too
        check(close(Taylm::evaluate(x * 2.0 - x - x, v).bounds()[1], 0.0),
              b + ": the dependency stays");
        // a division by a constant is a product
        check(close(Taylm::evaluate(x / 2.0, v).bounds()[1], 1.5), b + ": division by a constant");
        // exp falls back to the range: e^1 .. e^3
        const auto e = Taylm::evaluate(exp(x), v).bounds();
        check(e[0] <= std::exp(1.0) + 1e-12 && e[1] >= std::exp(3.0) - 1e-12, b + ": exp");
        // the inverse and hyperbolic functions fall back to the range too
        const Interval S(vec({0.1, 0.2}), vec({0.6, 0.5}));
        const std::vector<Taylm> w = Taylm::from_interval(S);
        // each model holds the values of a sample of the interval
        const std::vector<Expr> fs = {log(x),  asin(x), acos(x),  atan(x), sinh(x),
                                      cosh(x), tanh(x), asinh(x), atanh(x)};
        for (const Expr &f : fs) {
            // the bounds of the model and the function at samples of the interval
            const auto [l, u] = Taylm::evaluate(f, w).bounds();
            bool inside = true;
            for (int k = 0; k <= 10; ++k) {
                // a sample point, as the first variable
                const double a = 0.1 + 0.05 * k;
                const double fa = f.eval({a, 0.0});
                // the value of the function lies in the bounds
                inside = inside && l - 1e-12 <= fa && fa <= u + 1e-12;
            }
            check(inside, b + ": an inverse or hyperbolic function is enclosed");
        }
        check(Taylm::evaluate(acosh(x), v).bounds()[0] <= std::acosh(1.0) + 1e-12, b + ": acosh");
        // CORA's asin(taylm([-1, 1], 7)) ends at 1.28723, below pi/2; the range fallback holds it
        const auto one = Taylm::from_interval(Interval(vec({-1.0}), vec({1.0})));
        check(Taylm::evaluate(asin(x), one).bounds()[1] >= std::asin(1.0) - 1e-12,
              b + ": asin over [-1, 1] holds pi/2 (a case where CORA is unsound)");
        flow_property(b);
        negation_and_powers_property(b);
    });
    check(test::raises([] { Taylm::evaluate(Expr::var(0), {}); }, Error::wrong_value),
          "evaluate: no model");
    check(test::raises(
              [] {
                  Taylm::evaluate(Expr::var(0), {Taylm::constant(1.0, 1), Taylm::constant(1.0, 2)});
              },
              Error::dimension_mismatch),
          "evaluate: variables");
    ChecksScope off(false);
    check(close(Taylm::evaluate(Expr(2.0), {Taylm::constant(1.0, 1)}).bounds()[0], 2.0),
          "evaluate: valid with checks off");
    return test::finish("taylm evaluate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
