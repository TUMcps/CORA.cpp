// test_lean_nonlinear_sys_box - the enclosures of f and of its Hessian against the oracle
//
// NonlinearSys::enclosure and hessian_enclosure over a box of states and inputs, against the same
// expressions composed of CORALean's interval operations (times, plus, sin, cos, exp, power), bit
// for bit at nearest: the ranges of the trees of f and of its derivatives by Expr::diff's rules,
// over the columns of the variables, and f at several points at once.

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       23-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: coracpp/nonlinearSys/enclosure
// ORACLE: coracpp/nonlinearSys/hessian_enclosure

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

constexpr int kTerms = 20;

/// f1 = x1 x2 + exp(x2), f2 = sin(x1) - x2^3 + u.
NonlinearSys system() {
    return NonlinearSys(
        [](const Vars &x, const Vars &u) {
            return Vars{x[0] * x[1] + exp(x[1]), sin(x[0]) - pow(x[1], 3) + u[0]};
        },
        2, 1);
}

/// The point interval of a number.
lean::Interval aux_const(double v) {
    return lean::Interval(Interval(test::vec({v}), test::vec({v})));
}

/// The range of a variable as a lean interval (1).
lean::Interval aux_lean(const Range &r) {
    return lean::Interval(Interval(r.lo.reshape({1}), r.hi.reshape({1})));
}

/// CORA.cpp's range (1, 1) as an interval (1).
Interval aux_vector(const Range &r) { return {r.lo.reshape({1}), r.hi.reshape({1})}; }

/// The check of one entry of the Hessians: a range that is there, the oracle's.
void aux_entry(const std::string &what, const std::vector<std::optional<Range>> &H, std::size_t k,
               const lean::Interval &theirs) {
    test::check(H[k].has_value(), what + ": an entry");
    if (H[k]) {
        oracle::check(what, aux_vector(*H[k]), theirs);
    }
}

void aux_box(const NonlinearSys &sys, const std::vector<double> &lo,
             const std::vector<double> &hi) {
    const auto column = [](const std::vector<double> &v, std::size_t from, std::size_t to) {
        return Tensor::from_data(std::vector<double>(v.begin() + long(from), v.begin() + long(to)),
                                 {int64_t(to - from), 1});
    };
    const Range x(column(lo, 0, 2), column(hi, 0, 2)), u(column(lo, 2, 3), column(hi, 2, 3));
    const auto entry = [&](std::size_t i) {
        return aux_lean(Range(column(lo, i, i + 1), column(hi, i, i + 1)));
    };
    const lean::Interval x1 = entry(0), x2 = entry(1), in = entry(2);
    // the value: f1 = x1 x2 + exp(x2), f2 = (sin(x1) - x2^3) + u
    const Range F = sys.enclosure(x, u);
    const lean::Interval f1 = x1.times(x2).plus(x2.exp(kTerms));
    const lean::Interval f2 = x1.sin(kTerms).plus(x2.power(3).uminus()).plus(in);
    oracle::check(
        "f1", Interval(F.lo.slice(-2, 0, 1).reshape({1}), F.hi.slice(-2, 0, 1).reshape({1})), f1);
    oracle::check(
        "f2", Interval(F.lo.slice(-2, 1, 2).reshape({1}), F.hi.slice(-2, 1, 2).reshape({1})), f2);
    // the Hessians over z = (x1, x2, u): 3 x 3 per component, row-major
    const std::vector<std::optional<Range>> H = sys.hessian_enclosure(x, u);
    const std::size_t d = 3, second = d * d;
    aux_entry("d2f1/dx1dx2", H, 0 * d + 1, aux_const(1.0));
    aux_entry("d2f1/dx2^2", H, 1 * d + 1, x2.exp(kTerms));
    aux_entry("d2f2/dx1^2", H, second + 0, x1.sin(kTerms).uminus());
    aux_entry("d2f2/dx2^2", H, second + 1 * d + 1,
              x2.times(aux_const(2.0)).times(aux_const(3.0)).uminus());
    test::check(!H[0].has_value() && !H[second + d].has_value(), "the zero entries have no range");
}

/// f at three points at once, with one input vector for all of them or one each: every row is the
/// oracle's range of f over the point.
void aux_points(const NonlinearSys &sys, oracle::Random &rnd) {
    constexpr std::size_t N = 3;
    const Tensor x = rnd.matrix(int64_t(N), 2), each = rnd.matrix(int64_t(N), 1);
    const std::vector<double> z = x.data();
    for (const Tensor &u : {each, rnd.point(1)}) {
        const bool shared = u.numel() == 1;
        const std::vector<double> f = sys.dynamics(x, u).data(), in = u.data();
        test::check(f.size() == 2 * N, "points: one row per point");
        for (std::size_t j = 0; j < N && f.size() == 2 * N; ++j) {
            const std::string point =
                (shared ? "one input, point " : "an input each, point ") + std::to_string(j);
            const lean::Interval x1 = aux_const(z[2 * j]), x2 = aux_const(z[2 * j + 1]),
                                 w = aux_const(in[shared ? 0 : j]);
            const Tensor f1 = test::vec({f[2 * j]}), f2 = test::vec({f[2 * j + 1]});
            oracle::check(point + " f1", Interval(f1, f1), x1.times(x2).plus(x2.exp(kTerms)));
            oracle::check(point + " f2", Interval(f2, f2),
                          x1.sin(kTerms).plus(x2.power(3).uminus()).plus(w));
        }
        // a component that is the input alone still has a row per point
        const NonlinearSys alone([](const Vars &a, const Vars &b) { return Vars{a[1], b[0]}; }, 2,
                                 1);
        std::vector<double> rows;
        for (std::size_t j = 0; j < N; ++j) {
            rows.insert(rows.end(), {z[2 * j + 1], in[shared ? 0 : j]});
        }
        test::check(alone.dynamics(x, u).data() == rows, "points: the input alone");
    }
}

/// Whether the Hessians of the system of f over [lo, hi] are refused as out of the domain.
bool aux_refused(const std::function<Expr(const Expr &)> &f, double lo, double hi) {
    const NonlinearSys sys([&](const Vars &x, const Vars &) { return Vars{f(x[0])}; }, 1, 0);
    const Range x(Tensor::from_data({lo}, {1, 1}), Tensor::from_data({hi}, {1, 1}));
    return test::raises([&] { sys.hessian_enclosure(x); }, Error::out_of_domain);
}

/// A box on which f is not twice differentiable is refused; a power above 2 may reach 0.
void aux_domain() {
    test::check(aux_refused([](const Expr &a) { return atanh(a); }, 2.0, 3.0), "atanh above 1");
    test::check(aux_refused([](const Expr &a) { return log(a); }, -2.0, -1.0), "log below 0");
    test::check(aux_refused([](const Expr &a) { return pow(a, 1.5); }, 0.0, 1.0), "x^1.5 at 0");
    test::check(aux_refused([](const Expr &a) { return 1.0 / a; }, -1.0, 1.0), "1/x over 0");
    test::check(!aux_refused([](const Expr &a) { return pow(a, 2.5); }, 0.0, 1.0), "x^2.5 at 0");
    test::check(!aux_refused([](const Expr &a) { return log(a); }, 0.5, 2.0), "log above 0");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    aux_domain();
    oracle::run("interval.times", [&](oracle::Random &rnd) {
        const NonlinearSys sys = system();
        for (const double width : {0.0, 0.125, 1.0, 4.0}) {
            std::vector<double> lo(3), hi(3);
            for (std::size_t i = 0; i < 3; ++i) {
                lo[i] = rnd.uniform(-3, 3);
                hi[i] = lo[i] + rnd.uniform(0, width);
            }
            aux_box(sys, lo, hi);
        }
        aux_points(sys, rnd);
    });
    return test::finish("lean nonlinearSys enclosure");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
