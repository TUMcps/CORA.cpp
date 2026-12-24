// test_lean_nonlinear_sys_third_order - the third derivatives of f over a box against CORALean
//
// NonlinearSys::third_order_enclosure against nonlinearSys.thirdOrder (DynExpr.thirdEncloseFloat),
// bit for bit at nearest: van der Pol, a pendulum with an input, and a system with a quotient, a
// logarithm and a square root, over random boxes inside their domains. An entry that CORA.cpp
// leaves out is identically 0, and the oracle's range of it is [0, 0].

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/nonlinearSys/third_order_enclosure
// ORACLE: coracpp/nonlinearSys/derivative_rules

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/oracle/tensor.h"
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

/// Compares the third derivatives of sys over a random box in [lo, hi]^(n + m).
void aux_compare(const std::string &name, const NonlinearSys &sys, oracle::Random &rnd, double lo,
                 double hi) {
    const int64_t n = sys.dim(), m = sys.input_dim(), d = n + m;
    std::vector<double> a, b;
    for (int64_t i = 0; i < d; ++i) {
        const double c = rnd.uniform(lo, hi - 0.25);
        a.push_back(c);
        b.push_back(c + rnd.uniform(0.0, 0.25));
    }
    const auto part = [](const std::vector<double> &v, int64_t from, int64_t count) {
        return std::vector<double>(v.begin() + std::ptrdiff_t(from),
                                   v.begin() + std::ptrdiff_t(from + count));
    };
    const auto column = [&](const std::vector<double> &v, int64_t from, int64_t count) {
        return Tensor::from_data(part(v, from, count), {count, 1});
    };
    const Range x(column(a, 0, n), column(b, 0, n));
    const std::optional<Range> u =
        m == 0 ? std::nullopt : std::optional<Range>(Range(column(a, n, m), column(b, n, m)));
    // CORA.cpp's ranges
    const auto mine = sys.third_order_enclosure(x, u);
    // the oracle's trees are CORA.cpp's f
    Json f = Json::array();
    for (const Expr &e : sys.expressions()) {
        f.push(
            Json::parse(e.to_json(int(n), [](double v) { return cora::lean::Tensor::encode(v); })));
    }
    const auto box = [&](int64_t from, int64_t count) {
        return lean::Interval(Interval(Tensor::from_data(part(a, from, count), {count}),
                                       Tensor::from_data(part(b, from, count), {count})))
            .to_json();
    };
    // the request with the boxes of the states and the inputs
    Json request = Json::object();
    request.set("op", "nonlinearSys.thirdOrder")
        .set("dtype", cora::lean::dtype())
        .set("n", n)
        .set("m", m)
        .set("p", int64_t(20))
        .set("f", f)
        .set("X", box(0, n))
        .set("U", box(n, m));
    const Json reply = cora::lean::call(request);
    // every entry j <= k <= l of every component, against CORA.cpp's at the same indices
    for (int64_t i = 0; i < int64_t(sys.expressions().size()); ++i) {
        const Json &T = reply.at("T")[std::size_t(i)];
        std::size_t entry = 0;
        for (int64_t j = 0; j < d; ++j) {
            for (int64_t k = j; k < d; ++k) {
                for (int64_t l = k; l < d; ++l, ++entry) {
                    const std::string what = name + " " + std::to_string(i) + " " +
                                             std::to_string(j) + std::to_string(k) +
                                             std::to_string(l);
                    const Json &theirs = T[entry];
                    test::check(!theirs.is_null(), what + ": defined");
                    const std::vector<double> l_ = cora::lean::read_scalars(
                                                  theirs.at("inf").at("data")),
                                              h_ = cora::lean::read_scalars(
                                                  theirs.at("sup").at("data"));
                    const auto &r = mine[std::size_t(((i * d + j) * d + k) * d + l)];
                    const double rl = r ? r->lo.data()[0] : 0.0, rh = r ? r->hi.data()[0] : 0.0;
                    test::check(oracle::agree_value(rl, l_[0]) && oracle::agree_value(rh, h_[0]),
                                what + ": the oracle's range");
                }
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    const NonlinearSys pol(
        [](const Vars &x, const Vars &) { return Vars{x[1], (1.0 - pow(x[0], 2)) * x[1] - x[0]}; },
        2, 0);
    const NonlinearSys pendulum(
        [](const Vars &x, const Vars &u) {
            return Vars{x[1], -9.81 * sin(x[0]) - 0.5 * x[1] + u[0] * cos(x[0])};
        },
        2, 1);
    const NonlinearSys partial(
        [](const Vars &x, const Vars &u) {
            return Vars{x[0] / x[1] + exp(u[0]), log(x[1]) * sqrt(x[0]) - pow(x[0], 5)};
        },
        2, 1);
    // random boxes inside the domain of each system
    oracle::run("nonlinearSys.thirdOrder", [&](oracle::Random &rnd) {
        for (int k = 0; k < 4; ++k) {
            aux_compare("van der Pol", pol, rnd, -2.0, 2.0);
            aux_compare("pendulum", pendulum, rnd, -2.0, 2.0);
            aux_compare("quotient", partial, rnd, 0.5, 2.0);
        }
    });
    return test::finish("lean nonlinearSys third order");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
