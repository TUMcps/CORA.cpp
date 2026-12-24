// test_lean_nonlin_das_sys_box - the Hessian enclosures of a DAE system against the oracle
//
// NonlinDASys::hessian_enclosure over a box of states, algebraic variables and inputs, against the
// same expressions composed of CORALean's interval operations (times, sin, exp, minus), bit for bit
// at nearest: the second derivatives of f and g over z = (x, y, u) that are not zero, and no range
// for the entries that are zero. The interval extension of the trees encloses the second
// derivatives (NonlinearSys.dynModelFloat_encloses with the state (x, y) and the dynamics (f, g)).

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/nonlinDASys/hessian_enclosure

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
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

/// f1 = x1 x2 + exp(y), f2 = sin(x1) - x2^3 + u, g = x1 y + y^3 - u.
NonlinDASys system() {
    return NonlinDASys(
        [](const Vars &x, const Vars &y, const Vars &) {
            return Vars{x[0] * x[1] + exp(y[0]), sin(x[0]) - pow(x[1], 3)};
        },
        [](const Vars &x, const Vars &y, const Vars &u) {
            return Vars{x[0] * y[0] + pow(y[0], 3) - u[0]};
        },
        2, 1, 1);
}

/// The range of one variable over the box, as a lean interval (1).
lean::Interval aux_lean(const std::vector<double> &lo, const std::vector<double> &hi) {
    return lean::Interval(Interval(test::vec(lo), test::vec(hi)));
}

/// The point interval of a number.
lean::Interval aux_const(double v) { return aux_lean({v}, {v}); }

/// The check of one entry of the Hessians: a range that is there, the oracle's.
void aux_entry(const std::string &what, const std::vector<std::optional<Range>> &H, std::size_t k,
               const lean::Interval &theirs) {
    test::check(H[k].has_value(), what + ": an entry");
    if (H[k]) {
        oracle::check(what, Interval(H[k]->lo.reshape({1}), H[k]->hi.reshape({1})), theirs);
    }
}

/// One box of x1, x2, y and u.
void aux_box(const NonlinDASys &sys, const std::vector<std::vector<double>> &lo,
             const std::vector<std::vector<double>> &hi) {
    const auto column = [](const std::vector<std::vector<double>> &v, std::size_t from,
                           std::size_t to) {
        std::vector<double> data;
        for (std::size_t i = from; i < to; ++i) {
            data.push_back(v[i][0]);
        }
        return Tensor::from_data(data, {int64_t(to - from), 1});
    };
    const Range x(column(lo, 0, 2), column(hi, 0, 2)), y(column(lo, 2, 3), column(hi, 2, 3));
    const Range u(column(lo, 3, 4), column(hi, 3, 4));
    const lean::Interval x1 = aux_lean(lo[0], hi[0]), x2 = aux_lean(lo[1], hi[1]),
                         y1 = aux_lean(lo[2], hi[2]);
    const auto [Hf, Hg] = sys.hessian_enclosure(x, y, u);
    // z = (x1, x2, y, u): 4 x 4 per row of f and g, row-major
    const std::size_t d = 4, second = d * d;
    test::check(Hf.size() == 2 * second && Hg.size() == second, "one entry per pair of variables");
    aux_entry("d2f1/dx1dx2", Hf, 1, aux_const(1.0));
    aux_entry("d2f1/dx2dx1", Hf, d, aux_const(1.0));
    aux_entry("d2f1/dy^2", Hf, 2 * d + 2, y1.exp(kTerms));
    aux_entry("d2f2/dx1^2", Hf, second, x1.sin(kTerms).uminus());
    aux_entry("d2f2/dx2^2", Hf, second + d + 1,
              x2.times(aux_const(2.0)).times(aux_const(3.0)).uminus());
    aux_entry("d2g/dx1dy", Hg, 2, aux_const(1.0));
    aux_entry("d2g/dydx1", Hg, 2 * d, aux_const(1.0));
    aux_entry("d2g/dy^2", Hg, 2 * d + 2, y1.times(aux_const(2.0)).times(aux_const(3.0)));
    // the entries that are zero have no range
    for (std::size_t k = 0; k < Hf.size(); ++k) {
        const bool zero = k != 1 && k != d && k != 2 * d + 2 && k != second && k != second + d + 1;
        test::check(Hf[k].has_value() != zero, "f: the zero entries, " + std::to_string(k));
    }
    for (std::size_t k = 0; k < Hg.size(); ++k) {
        const bool zero = k != 2 && k != 2 * d && k != 2 * d + 2;
        test::check(Hg[k].has_value() != zero, "g: the zero entries, " + std::to_string(k));
    }
}

/// A box on which g is not differentiable is refused.
void aux_domain() {
    const NonlinDASys sys(
        [](const Vars &x, const Vars &, const Vars &) { return Vars{x[0]}; },
        [](const Vars &, const Vars &y, const Vars &u) { return Vars{atanh(y[0]) - u[0]}; }, 1, 1,
        1);
    const auto box = [](double lo, double hi) {
        return Range(Tensor::from_data({lo}, {1, 1}), Tensor::from_data({hi}, {1, 1}));
    };
    test::check(
        test::raises([&] { sys.hessian_enclosure(box(0.0, 1.0), box(2.0, 3.0), box(0.0, 1.0)); },
                     Error::out_of_domain),
        "atanh above 1 in g");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    const NonlinDASys sys = system();
    aux_domain();
    // 3 points with one input column: an f that is the input alone still has 3 values
    const NonlinDASys input_alone(
        [](const Vars &, const Vars &, const Vars &u) { return Vars{u[0]}; },
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{y[0] - x[0]}; }, 1, 1, 1);
    const Tensor x = Tensor::from_data({1, 2, 3}, {1, 3}), u = Tensor::from_data({0.5}, {1, 1});
    test::check(input_alone.dynamics_columns(x, x, u).shape() == x.shape(),
                "one input column for 3 points");
    oracle::run("interval.times", [&](oracle::Random &rnd) {
        // boxes of random centres and widths
        std::vector<std::vector<double>> lo, hi;
        for (std::size_t i = 0; i < 4; ++i) {
            const double c = rnd.uniform(-2.0, 2.0), r = rnd.uniform(0.0, 0.5);
            lo.push_back({c - r});
            hi.push_back({c + r});
        }
        aux_box(sys, lo, hi);
    });
    return test::finish("lean nonlinDASys hessian enclosure");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
