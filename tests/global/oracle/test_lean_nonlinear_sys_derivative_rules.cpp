// test_lean_nonlinear_sys_derivative_rules - the enclosures of the steps of reach against CORALean
//
// priv_field_enclosure, priv_hessian_enclosure, priv_jacobians and priv_slope
// (priv_derivative.cpp) against CORALean's DynExpr.diff and DynExpr.encloseFloat, the definitions
// of the model that linReach's theorems use (NonlinearSys.dynModelFloat), bit for bit at nearest,
// every entry. The ranges come from nonlinearSys.thirdOrder: with new inputs w, the third
// derivative of w1 (w2 (w3 f)) by the w is the tree f itself, that of w1 (w2 f) by z_a and the w
// the tree df/dz_a, that of w f by z_a, z_b and w the second derivative, as DynExpr.diff builds
// them. The midpoints of the Jacobians are CORALean's centers of those ranges, the slope term is
// composed of its interval operations (NonlinearSys.FloatModel.slopeRemainder). Total f and f with
// a division, sqrt, log, atan, tan, negative and higher powers, sparse rows and columns and a
// constant component, over points, narrow and wide boxes.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@contDynamics/derivatives.m
// ORACLE: coracpp/nonlinearSys/derivative_rules

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;
using Bounds = std::pair<double, double>;

/// The oracle's enclosures over a box, per component of f: the value, the Jacobian row and the
/// Hessian (both orders of a pair), as CORALean's model has them.
struct Theirs {
    std::vector<Bounds> f, J, H;
};

/// The position of the triple j <= k <= l among those of `count` variables, in the oracle's order.
std::size_t aux_triple(int64_t count, int64_t j, int64_t k, int64_t l) {
    std::size_t at = 0;
    for (int64_t a = 0; a < count; ++a) {
        for (int64_t b = a; b < count; ++b) {
            for (int64_t c = b; c < count; ++c, ++at) {
                if (a == j && b == k && c == l) {
                    return at;
                }
            }
        }
    }
    return at;
}

/// A range of the reply of thirdOrder.
Bounds aux_bounds(const std::string &what, const Json &r) {
    test::check(!r.is_null(), what + ": defined");
    if (r.is_null()) {
        return {0.0, 0.0};
    }
    return {cora::lean::read_scalars(r.at("inf").at("data"))[0],
            cora::lean::read_scalars(r.at("sup").at("data"))[0]};
}

/// CORALean's enclosures over the box [lo, hi] of z = (x, u).
Theirs aux_theirs(const std::string &what, const NonlinearSys &sys, const std::vector<double> &lo,
                  const std::vector<double> &hi) {
    const int64_t n = sys.dim(), d = n + sys.input_dim(), r = int64_t(sys.expressions().size());
    const Expr w1 = Expr::var(int(d)), w2 = Expr::var(int(d) + 1), w3 = Expr::var(int(d) + 2);
    // 1. per component the three wrapped trees
    Json f = Json::array();
    for (const Expr &e : sys.expressions()) {
        for (const Expr &g : {w1 * (w2 * (w3 * e)), w1 * (w2 * e), w1 * e}) {
            f.push(Json::parse(
                g.to_json(int(n), [](double v) { return cora::lean::Tensor::encode(v); })));
        }
    }
    // 2. the box of the states, and that of the inputs with the three new ones
    const auto box = [&](int64_t from, int64_t to, int64_t extra) {
        std::vector<double> a(lo.begin() + from, lo.begin() + to),
            b(hi.begin() + from, hi.begin() + to);
        a.insert(a.end(), std::size_t(extra), 1.0);
        b.insert(b.end(), std::size_t(extra), 1.0);
        const auto size = int64_t(a.size());
        return lean::Interval(Interval(Tensor::from_data(a, {size}), Tensor::from_data(b, {size})))
            .to_json();
    };
    Json request = Json::object();
    request.set("op", "nonlinearSys.thirdOrder")
        .set("dtype", cora::lean::dtype())
        .set("n", n)
        .set("m", d - n + 3)
        .set("p", int64_t(20))
        .set("f", f)
        .set("X", box(0, n, 0))
        .set("U", box(n, d, 3));
    const Json reply = cora::lean::call(request);
    // 3. the entries: the w-derivatives of the wrapped trees
    const int64_t count = d + 3;
    Theirs out;
    for (int64_t i = 0; i < r; ++i) {
        const std::string at = what + " component " + std::to_string(i);
        const Json &T = reply.at("T");
        const auto entry = [&](int64_t wrap, int64_t j, int64_t k, int64_t l) {
            return aux_bounds(at, T[std::size_t(3 * i + wrap)][aux_triple(count, j, k, l)]);
        };
        out.f.push_back(entry(0, d, d + 1, d + 2));
        for (int64_t a = 0; a < d; ++a) {
            out.J.push_back(entry(1, a, d, d + 1));
            for (int64_t b = 0; b < d; ++b) {
                out.H.push_back(entry(2, std::min(a, b), std::max(a, b), d));
            }
        }
    }
    return out;
}

bool aux_same(double lo, double hi, const Bounds &theirs) {
    return oracle::agree_value(lo, theirs.first) && oracle::agree_value(hi, theirs.second);
}

/// The columns (count, 1) of the entries from `from`.
Tensor aux_column(const std::vector<double> &v, int64_t from, int64_t count) {
    return Tensor::from_data(std::vector<double>(v.begin() + from, v.begin() + from + count),
                             {count, 1});
}

/// The field and Hessian enclosures of the box against the oracle's.
void aux_check_box(const std::string &what, const NonlinearSys &sys, const std::vector<double> &lo,
                   const std::vector<double> &hi, const Theirs &theirs) {
    const int64_t n = sys.dim(), m = sys.input_dim();
    const Range x(aux_column(lo, 0, n), aux_column(hi, 0, n));
    const std::optional<Range> u =
        m == 0 ? std::nullopt
               : std::optional<Range>(Range(aux_column(lo, n, m), aux_column(hi, n, m)));
    // 1. the value, one entry per component
    const Range F = priv_field_enclosure(sys, x, u);
    const std::vector<double> f_lo = F.lo.data(), f_hi = F.hi.data();
    test::check(f_lo.size() == theirs.f.size(), what + ": one value per component");
    for (std::size_t i = 0; i < theirs.f.size() && i < f_lo.size(); ++i) {
        test::check(aux_same(f_lo[i], f_hi[i], theirs.f[i]), what + ": value " + std::to_string(i));
    }
    // 2. every entry of the Hessians, a missing one is 0
    const Hessians H = priv_hessian_enclosure(sys, x, u);
    test::check(H.size() == theirs.H.size(), what + ": one entry per pair");
    for (std::size_t k = 0; k < theirs.H.size() && k < H.size(); ++k) {
        const double l = H[k] ? H[k]->lo.data()[0] : 0.0, h = H[k] ? H[k]->hi.data()[0] : 0.0;
        test::check(aux_same(l, h, theirs.H[k]), what + ": Hessian entry " + std::to_string(k));
    }
}

/// CORALean's center of the range [lo, hi].
double aux_center(const Bounds &b) {
    return lean::Interval(Interval(test::vec({b.first}), test::vec({b.second})))
        .center()
        .gather()
        .data()[0];
}

/// The Jacobians at the point z against the centers of the oracle's ranges over it.
void aux_check_point(const std::string &what, const NonlinearSys &sys, const std::vector<double> &z,
                     const Theirs &theirs) {
    const int64_t n = sys.dim(), m = sys.input_dim(), d = n + m;
    const Jacobians J =
        priv_jacobians(sys, Tensor::from_data(std::vector<double>(z.begin(), z.begin() + n), {n}),
                       m == 0 ? std::nullopt
                              : std::optional<Tensor>(Tensor::from_data(
                                    std::vector<double>(z.begin() + n, z.end()), {m})));
    const std::vector<double> A = J.x.data(), B = m == 0 ? std::vector<double>() : J.u.data();
    const auto r = int64_t(theirs.f.size());
    test::check(int64_t(A.size()) == r * n && int64_t(B.size()) == r * m, what + ": sizes");
    for (int64_t i = 0; i < r; ++i) {
        for (int64_t a = 0; a < d; ++a) {
            const double mine = a < n ? A[std::size_t(i * n + a)] : B[std::size_t(i * m + a - n)];
            test::check(oracle::agree_value(mine, aux_center(theirs.J[std::size_t(i * d + a)])),
                        what + ": Jacobian " + std::to_string(i) + " " + std::to_string(a));
        }
    }
}

/// An interval of one entry.
lean::Interval aux_one(double lo, double hi) {
    return lean::Interval(Interval(test::vec({lo}), test::vec({hi})));
}

/// The sum over the entries [from, to) of ([J] - A)(Z - z) of one row, as CORALean's mtimes: the
/// terms added from the last.
lean::Interval aux_row(const std::vector<Bounds> &J, std::size_t row, const std::vector<double> &lo,
                       const std::vector<double> &hi, const std::vector<double> &z, int64_t from,
                       int64_t to) {
    lean::Interval sum = aux_one(0.0, 0.0);
    for (int64_t a = to; a-- > from;) {
        const Bounds &b = J[row + std::size_t(a)];
        const double A = aux_center(b);
        const lean::Interval term =
            aux_one(b.first, b.second)
                .plus(aux_one(-A, -A))
                .times(aux_one(lo[std::size_t(a)], hi[std::size_t(a)])
                           .plus(aux_one(-z[std::size_t(a)], -z[std::size_t(a)])));
        sum = term.plus(sum);
    }
    return sum;
}

/// The slope term over the box around the point z, given the oracle's Jacobians over z.
void aux_check_slope(const std::string &what, const NonlinearSys &sys,
                     const std::vector<double> &lo, const std::vector<double> &hi,
                     const std::vector<double> &z, const Theirs &point) {
    const int64_t n = sys.dim(), m = sys.input_dim(), d = n + m;
    const auto part = [](const std::vector<double> &v, int64_t from, int64_t count) {
        return std::vector<double>(v.begin() + from, v.begin() + from + count);
    };
    const std::optional<Box> U =
        m == 0 ? std::nullopt : std::optional<Box>(Box{part(lo, n, m), part(hi, n, m)});
    const Box mine = priv_slope(sys, test::vec({0.0}), Box{part(lo, 0, n), part(hi, 0, n)}, U,
                                part(z, 0, n), part(z, n, m));
    // without a square root the term is left out
    if (mine.lo.empty()) {
        return;
    }
    for (std::size_t i = 0; i < mine.lo.size(); ++i) {
        const std::size_t row = i * std::size_t(d);
        const lean::Interval theirs =
            aux_row(point.J, row, lo, hi, z, 0, n).plus(aux_row(point.J, row, lo, hi, z, n, d));
        const auto [inf, sup] = theirs.gather();
        test::check(aux_same(mine.lo[i], mine.hi[i], {inf.data()[0], sup.data()[0]}),
                    what + ": slope " + std::to_string(i));
    }
}

/// The system over points, narrow and wide boxes in [from, to]^(n + m).
void aux_compare(const std::string &name, const NonlinearSys &sys, oracle::Random &rnd, double from,
                 double to) {
    const int64_t d = sys.dim() + sys.input_dim();
    for (const double width : {0.0, 0x1p-20, 0.5}) {
        std::vector<double> lo, hi, z;
        for (int64_t i = 0; i < d; ++i) {
            lo.push_back(rnd.uniform(from, to - width));
            hi.push_back(lo.back() + width);
            z.push_back(lo.back() + 0.25 * width);
        }
        const std::string what = name + " width " + std::to_string(width);
        aux_check_box(what, sys, lo, hi, aux_theirs(what, sys, lo, hi));
        const Theirs point = aux_theirs(what + " at z", sys, z, z);
        aux_check_point(what, sys, z, point);
        aux_check_slope(what, sys, lo, hi, z, point);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // total: elementary functions, constants that fold, an input in one component
    const NonlinearSys total(
        [](const Vars &x, const Vars &u) {
            return Vars{x[1] + Expr(2.0) * sin(x[0]) - Expr(0.0),
                        -(cos(x[0]) * exp(x[1] * -0.25)) + u[0] * pow(x[0], 3)};
        },
        2, 1);
    // total, enclosed factor by factor
    const NonlinearSys powers(
        [](const Vars &x, const Vars &u) {
            return Vars{pow(x[0], 4) * 0.5 - x[1], pow(x[1], 5) + x[0] * u[0] - pow(x[0], 2)};
        },
        2, 1);
    const NonlinearSys divisions(
        [](const Vars &x, const Vars &u) {
            return Vars{x[0] / x[1] + u[0], 1.0 / (x[0] + 2.0) - x[1] * x[1] / (u[0] + x[0])};
        },
        2, 1);
    const NonlinearSys roots(
        [](const Vars &x, const Vars &u) {
            return Vars{sqrt(x[0]) * x[1] + log(x[1]), sqrt(x[0] + pow(x[1], 2)) - u[0] * x[0]};
        },
        2, 1);
    const NonlinearSys partial(
        [](const Vars &x, const Vars &u) {
            return Vars{atan(x[0] * x[1]) - pow(x[1], -2), tan(u[0] * 0.5) * log(x[0])};
        },
        2, 1);
    // sparse rows and columns, a constant component, no inputs
    const NonlinearSys sparse(
        [](const Vars &x, const Vars &) { return Vars{x[2], sqrt(x[0]) / x[2], Expr(1.5)}; }, 3, 0);
    oracle::run("nonlinearSys.thirdOrder", [&](oracle::Random &rnd) {
        aux_compare("total", total, rnd, -2.0, 2.0);
        aux_compare("powers", powers, rnd, -2.0, 2.0);
        aux_compare("divisions", divisions, rnd, 0.5, 2.0);
        aux_compare("roots", roots, rnd, 0.5, 2.0);
        aux_compare("atan, tan, x^-2", partial, rnd, 0.5, 2.0);
        aux_compare("sparse", sparse, rnd, 0.5, 2.0);
    });
    return test::finish("lean nonlinearSys derivative rules");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
