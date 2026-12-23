// test_expr_property - symbolic expressions against the host evaluation of the same formula
//
// Random formulas (seeded) over two variables are built twice: as an expression of every operator
// and elementary function, and as a host function. The expression's value at a point, at a batch of
// points and with shared subexpressions is the host's value; its derivative with respect to each
// variable is the central finite difference of the host function; the sum and product rules and the
// chain rule of a composition hold between the derivatives at random points; a constant has the
// derivative 0 and is zero; a formula with formulas substituted for its variables is the host's
// composition.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   17-December-2026
// Reviewed:      ---

// PROPERTY: coracpp/expr/build
// PROPERTY: coracpp/expr/evalPoint
// PROPERTY: coracpp/expr/diff
// PROPERTY: coracpp/expr/substitute

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Host = std::function<double(const std::vector<double> &)>;

/// A formula as an expression and as a host function of the same value.
struct Formula {
    Expr e;
    Host f;
};

/// The unary functions, each on an argument kept inside its domain.
Formula unary(int kind, const Formula &a) {
    const Host f = a.f;
    switch (kind) {
        // the trigonometric functions
    case 0:
        return {sin(a.e), [f](const std::vector<double> &x) { return std::sin(f(x)); }};
    case 1:
        return {cos(a.e), [f](const std::vector<double> &x) { return std::cos(f(x)); }};
    case 2:
        return {tan(atan(a.e) * 0.5),
                [f](const std::vector<double> &x) { return std::tan(std::atan(f(x)) * 0.5); }};
    case 3:
        return {exp(tanh(a.e)),
                [f](const std::vector<double> &x) { return std::exp(std::tanh(f(x))); }};
        // logarithm, root and inverse trigonometric functions
    case 4:
        return {log(a.e * a.e + 1.0),
                [f](const std::vector<double> &x) { return std::log(f(x) * f(x) + 1.0); }};
    case 5:
        return {sqrt(a.e * a.e + 0.5),
                [f](const std::vector<double> &x) { return std::sqrt(f(x) * f(x) + 0.5); }};
    case 6:
        return {asin(sin(a.e) * 0.9),
                [f](const std::vector<double> &x) { return std::asin(std::sin(f(x)) * 0.9); }};
    case 7:
        return {acos(cos(a.e) * 0.9),
                [f](const std::vector<double> &x) { return std::acos(std::cos(f(x)) * 0.9); }};
    case 8:
        return {atan(a.e), [f](const std::vector<double> &x) { return std::atan(f(x)); }};
        // hyperbolic functions
    case 9:
        return {sinh(tanh(a.e)),
                [f](const std::vector<double> &x) { return std::sinh(std::tanh(f(x))); }};
    case 10:
        return {cosh(tanh(a.e)),
                [f](const std::vector<double> &x) { return std::cosh(std::tanh(f(x))); }};
    case 11:
        return {tanh(a.e), [f](const std::vector<double> &x) { return std::tanh(f(x)); }};
    case 12:
        return {asinh(a.e), [f](const std::vector<double> &x) { return std::asinh(f(x)); }};
    case 13:
        return {acosh(a.e * a.e + 1.5),
                [f](const std::vector<double> &x) { return std::acosh(f(x) * f(x) + 1.5); }};
    case 14:
        return {atanh(tanh(a.e) * 0.8),
                [f](const std::vector<double> &x) { return std::atanh(std::tanh(f(x)) * 0.8); }};
        // powers and the negative
    case 15:
        return {pow(a.e, 3), [f](const std::vector<double> &x) { return std::pow(f(x), 3); }};
    case 16:
        return {pow(a.e * a.e + 1.0, -2),
                [f](const std::vector<double> &x) { return std::pow(f(x) * f(x) + 1.0, -2); }};
    case 17:
        return {pow(a.e * a.e + 1.0, 1.5),
                [f](const std::vector<double> &x) { return std::pow(f(x) * f(x) + 1.0, 1.5); }};
    default:
        return {-a.e, [f](const std::vector<double> &x) { return -f(x); }};
    }
}

/// The binary operators.
Formula binary(int kind, const Formula &a, const Formula &b) {
    const Host f = a.f, g = b.f;
    switch (kind) {
    case 0:
        return {a.e + b.e, [f, g](const std::vector<double> &x) { return f(x) + g(x); }};
    case 1:
        return {a.e - b.e, [f, g](const std::vector<double> &x) { return f(x) - g(x); }};
    case 2:
        return {a.e * b.e, [f, g](const std::vector<double> &x) { return f(x) * g(x); }};
    default:
        return {a.e / (b.e * b.e + 1.5),
                [f, g](const std::vector<double> &x) { return f(x) / (g(x) * g(x) + 1.5); }};
    }
}

/// A random formula of the given depth over the variables 0 and 1.
Formula random_formula(Rng &rng, int depth) {
    if (depth == 0) {
        const int pick = int(rng.uniform(0.0, 2.999));
        if (pick == 0) {
            return {Expr::var(0), [](const std::vector<double> &x) { return x[0]; }};
        }
        if (pick == 1) {
            return {Expr::var(1), [](const std::vector<double> &x) { return x[1]; }};
        }
        const double c = rng.uniform(-1.5, 1.5);
        return {Expr(c), [c](const std::vector<double> &) { return c; }};
    }
    if (rng.uniform(0.0, 1.0) < 0.4) {
        return unary(int(rng.uniform(0.0, 18.999)), random_formula(rng, depth - 1));
    }
    return binary(int(rng.uniform(0.0, 3.999)), random_formula(rng, depth - 1),
                  random_formula(rng, depth - 1));
}

/// The value at a point of the expression and of the host function agree to rounding.
bool agree(double a, double b) { return std::abs(a - b) <= 1e-11 * (1.0 + std::abs(b)); }

/// The values at points, the batches and the shared subexpressions.
void values(Rng &rng) {
    for (int rep = 0; rep < 60; ++rep) {
        const Formula F = random_formula(rng, 1 + rep % 4);
        bool pointwise = true;
        std::vector<double> xs, ys;
        for (int s = 0; s < 6; ++s) {
            const std::vector<double> x = rng.uniform(2, -1.5, 1.5);
            xs.push_back(x[0]);
            ys.push_back(x[1]);
            pointwise = pointwise && agree(F.e.eval(x), F.f(x));
        }
        check(pointwise,
              "eval: the value at a point is the host's, formula " + std::to_string(rep));
        // a batch of points in one call
        const Tensor batch =
            F.e.eval_tensor({Tensor::from_data(xs, {6, 1}), Tensor::from_data(ys, {6, 1})});
        const std::vector<double> got = batch.data();
        bool all = got.size() == 6;
        for (size_t s = 0; s < got.size() && all; ++s) {
            all = agree(got[s], F.f({xs[s], ys[s]}));
        }
        check(all, "eval_tensor: a batch is the host's values");
        // the derivative with respect to each variable against central differences
        for (int v = 0; v < 2; ++v) {
            const Expr d = F.e.diff(v);
            bool ok = true;
            for (int s = 0; s < 4; ++s) {
                std::vector<double> x = rng.uniform(2, -1.2, 1.2), hi = x, lo = x;
                const double h = 1e-5;
                hi[size_t(v)] += h;
                lo[size_t(v)] -= h;
                const double fd = (F.f(hi) - F.f(lo)) / (2 * h), exact = d.eval(x);
                ok = ok && std::abs(exact - fd) <= 2e-5 * (1.0 + std::abs(exact) + std::abs(fd));
            }
            check(ok, "diff: the derivative in x" + std::to_string(v) +
                          " is the finite difference, formula " + std::to_string(rep));
        }
    }
    // shared subexpressions: the values of several expressions at once are the single values
    const Expr x = Expr::var(0), y = Expr::var(1), shared = sin(x * y) + x;
    const std::vector<Expr> several = {shared * shared, shared - y, cos(shared)};
    const std::vector<Tensor> at = Expr::eval_tensor(
        several, {Tensor::from_data({0.3, -0.8}, {2, 1}), Tensor::from_data({1.1, 0.4}, {2, 1})});
    bool same = at.size() == several.size();
    for (size_t k = 0; same && k < several.size(); ++k) {
        const std::vector<double> d = at[k].data();
        same =
            agree(d[0], several[k].eval({0.3, 1.1})) && agree(d[1], several[k].eval({-0.8, 0.4}));
    }
    check(same, "eval_tensor: shared subexpressions give the single values");
}

/// The rules of differentiation between the derivatives at random points.
void rules(Rng &rng) {
    for (int rep = 0; rep < 20; ++rep) {
        const Formula A = random_formula(rng, 2), B = random_formula(rng, 2);
        const std::vector<double> x = rng.uniform(2, -1.2, 1.2);
        for (int v = 0; v < 2; ++v) {
            const double da = A.e.diff(v).eval(x), db = B.e.diff(v).eval(x), a = A.e.eval(x),
                         b = B.e.eval(x);
            check(agree((A.e + B.e).diff(v).eval(x), da + db), "diff: the sum rule");
            check(agree((A.e * B.e).diff(v).eval(x), da * b + a * db), "diff: the product rule");
            check(agree(sin(A.e).diff(v).eval(x), std::cos(a) * da), "diff: the chain rule of sin");
            check(agree(exp(tanh(A.e)).diff(v).eval(x),
                        std::exp(std::tanh(a)) * (1 - std::tanh(a) * std::tanh(a)) * da),
                  "diff: the chain rule of exp and tanh");
            const double qa = B.e.eval(x) * B.e.eval(x) + 1.5, dq = 2 * b * db;
            check(agree((A.e / (B.e * B.e + 1.5)).diff(v).eval(x), (da * qa - a * dq) / (qa * qa)),
                  "diff: the quotient rule");
        }
    }
    // a constant has the derivative 0, a variable the unit vector
    check(Expr(2.5).diff(0).is_zero() && !Expr::var(0).diff(0).is_zero() &&
              Expr::var(0).diff(1).is_zero(),
          "diff: constants and variables");
    check(Expr::var(0).diff(0).eval({0.7, 0.2}) == 1.0, "diff: dx/dx is 1");
}


/// A formula with formulas substituted for its variables is the composition of the host functions.
void compositions(Rng &rng) {
    for (int rep = 0; rep < 20; ++rep) {
        const Formula F = random_formula(rng, 2), G = random_formula(rng, 2),
                      H = random_formula(rng, 2);
        const std::vector<Expr> outer = substitute({F.e, F.e * G.e}, {G.e, H.e});
        bool ok = outer.size() == 2;
        // the values at random points against the host's composition
        for (int s = 0; s < 4 && ok; ++s) {
            const std::vector<double> x = rng.uniform(2, -1.2, 1.2), inner = {G.f(x), H.f(x)};
            ok = agree(substitute(F.e, {G.e, H.e}).eval(x), F.f(inner)) &&
                 agree(outer[0].eval(x), F.f(inner)) &&
                 agree(outer[1].eval(x), F.f(inner) * G.f(inner));
        }
        check(ok,
              "substitute: the composition of the host functions, formula " + std::to_string(rep));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(31);
    values(rng);
    rules(rng);
    compositions(rng);
    return test::finish("expr property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
