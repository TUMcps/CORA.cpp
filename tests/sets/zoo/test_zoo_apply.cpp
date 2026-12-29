// test_zoo_apply - Zoo apply: every elementary function against its values

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@zoo/zoo.m
// PROPERTY: contSet/@zoo/zoo.m
// CORA: contSet/@zoo/zoo.m
// CORA: contSet/@zoo/private/priv_zooComputation.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/zoo/zoo.h"
#include "testing.h"
#include "zoo_testing.h"

#include <cmath>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using namespace cora::tensor;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A function on zoos and on numbers.
struct Function {
    std::string name;
    std::function<Zoo(const Zoo &)> of_zoo;
    std::function<double(double)> of_number;
};

const std::vector<Function> kFunctions = {
    {"sin", [](const Zoo &x) { return x.sin(); }, [](double x) { return std::sin(x); }},
    {"cos", [](const Zoo &x) { return x.cos(); }, [](double x) { return std::cos(x); }},
    {"tan", [](const Zoo &x) { return x.tan(); }, [](double x) { return std::tan(x); }},
    {"exp", [](const Zoo &x) { return x.exp(); }, [](double x) { return std::exp(x); }},
    {"log", [](const Zoo &x) { return x.log(); }, [](double x) { return std::log(x); }},
    {"sqrt", [](const Zoo &x) { return x.sqrt(); }, [](double x) { return std::sqrt(x); }},
    // the inverse functions
    {"asin", [](const Zoo &x) { return x.asin(); }, [](double x) { return std::asin(x); }},
    {"acos", [](const Zoo &x) { return x.acos(); }, [](double x) { return std::acos(x); }},
    {"atan", [](const Zoo &x) { return x.atan(); }, [](double x) { return std::atan(x); }},
    // the hyperbolic functions and their inverses
    {"sinh", [](const Zoo &x) { return x.sinh(); }, [](double x) { return std::sinh(x); }},
    {"cosh", [](const Zoo &x) { return x.cosh(); }, [](double x) { return std::cosh(x); }},
    {"tanh", [](const Zoo &x) { return x.tanh(); }, [](double x) { return std::tanh(x); }},
    {"asinh", [](const Zoo &x) { return x.apply(ExprOp::asinh); },
     [](double x) { return std::asinh(x); }},
    {"atanh", [](const Zoo &x) { return x.apply(ExprOp::atanh); },
     [](double x) { return std::atanh(x); }}};

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(4);
        for (const Function &f : kFunctions) {
            check(test::zoo_encloses(
                      rng, [&](const std::vector<Zoo> &v) { return f.of_zoo(v[0]); },
                      [&](const std::vector<double> &v) { return f.of_number(v[0]); }, {0.2},
                      {0.4}),
                  b + ": " + f.name);
        }
        const Zoo x = test::zoos({1}, {2}, {"interval", "taylm(int)"})[0];
        check(test::zoo_lo(x.apply(ExprOp::acosh)) <= 0.0 &&
                  test::zoo_hi(x.apply(ExprOp::acosh)) >= std::acosh(2.0) - 1e-12,
              b + ": acosh");
    });
    // the coordinates of a random box: each holds the range of its own interval
    Rng boxes(5);
    for (int t = 0; t < 8; ++t) {
        const std::vector<double> lo = boxes.uniform(3, -2, 0), hi = boxes.uniform(3, 0.1, 2);
        const std::vector<Zoo> x = test::zoos(lo, hi, test::kZooMethods);
        check(x.size() == 3, "zoo: a coordinate per dimension");
        for (std::size_t i = 0; i < x.size(); ++i) {
            check(close(test::zoo_lo(x[i]), lo[i], 1e-9) && close(test::zoo_hi(x[i]), hi[i], 1e-9),
                  "zoo: the interval of a coordinate");
        }
    }
    const Zoo w = test::zoos({-1}, {1}, {"interval", "taylm(int)"})[0];
    check(test::raises([&] { w.apply(ExprOp::add); }, Error::wrong_value), "refused: no function");
    check(test::raises([&] { w.log(); }, Error::out_of_domain), "refused: a logarithm at 0");
    ChecksScope off(false);
    check(close(test::zoo_hi(test::zoos({0}, {1}, {"interval"})[0].exp()), std::exp(1.0)),
          "valid with checks off");
    return test::finish("zoo apply");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
