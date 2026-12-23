// test_nonlinear_sys_third_order - NonlinearSys::third_order_enclosure
//
// By hand: the third derivatives of x1^3 and of x1 x2 u, the entries that are identically 0 left
// out, a box that leaves the domain of a logarithm refused. PROPERTY: the third derivative of
// sin(x1) x2 + u^3 / x2 at random points of random boxes lies in the range of its entry.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp
// CORA.cpp: coracpp/nonlinearSys/third_order_enclosure
// PROPERTY: coracpp/nonlinearSys/third_order_enclosure

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using cora::Error;
using cora::Tensor;
using cora::dynamics::NonlinearSys;
using cora::tensor::Expr;
using cora::tensor::Range;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// The box [lo, hi] as a column.
Range box(const std::vector<double> &lo, const std::vector<double> &hi) {
    const std::vector<int64_t> shape{int64_t(lo.size()), 1};
    return {Tensor::from_data(lo, shape), Tensor::from_data(hi, shape)};
}

/// The position of the entry (i, j, k, l) of d variables.
std::size_t at(int64_t d, int64_t i, int64_t j, int64_t k, int64_t l) {
    return std::size_t(((i * d + j) * d + k) * d + l);
}

/// d^3 x1^3 = 6 and d^3 (x1 x2 u) = 1, in every order; the others are left out.
void by_hand(const std::string &b) {
    const NonlinearSys sys(
        [](const Vars &x, const Vars &u) {
            return Vars{pow(x[0], 3), x[0] * x[1] * u[0]};
        },
        2, 1);
    const auto T = sys.third_order_enclosure(box({1.0, 1.0}, {2.0, 2.0}), box({-1.0}, {1.0}));
    check(T.size() == 2 * 27, b + ": r d^3 entries");
    const auto &cube = T[at(3, 0, 0, 0, 0)];
    check(cube && cube->lo.data()[0] == 6.0 && cube->hi.data()[0] == 6.0, b + ": d3 x1^3 = 6");
    for (const std::vector<int64_t> &p :
         {std::vector<int64_t>{0, 1, 2}, {2, 0, 1}, {1, 2, 0}}) {
        const auto &r = T[at(3, 1, p[0], p[1], p[2])];
        check(r && r->lo.data()[0] == 1.0 && r->hi.data()[0] == 1.0, b + ": d3 x1 x2 u = 1");
    }
    check(!T[at(3, 0, 1, 1, 1)] && !T[at(3, 1, 0, 0, 0)], b + ": zero entries are left out");
}

/// A system without input, and a box outside the domain of log.
void edge_cases(const std::string &b) {
    const NonlinearSys sys([](const Vars &x, const Vars &) { return Vars{log(x[0])}; }, 1, 0);
    const auto T = sys.third_order_enclosure(box({1.0}, {2.0}));
    // d3 log(x) = 2 / x^3 in [1/4, 2]
    check(T.size() == 1 && T[0] && T[0]->lo.data()[0] <= 0.25 && T[0]->hi.data()[0] >= 2.0,
          b + ": d3 log");
    check(test::raises([&] { sys.third_order_enclosure(box({-1.0}, {1.0})); },
                       Error::out_of_domain),
          b + ": a box outside the domain");
    check(test::raises([&] { sys.third_order_enclosure(box({1.0, 1.0}, {2.0, 2.0})); },
                       Error::dimension_mismatch),
          b + ": a box of the wrong size");
}

/// d3 (sin(x1) x2 + u^3 / x2) at points of a box, by the formulas, lies in the ranges.
void property(const std::string &b) {
    const NonlinearSys sys(
        [](const Vars &x, const Vars &u) {
            return Vars{sin(x[0]) * x[1] + pow(u[0], 3) / x[1], x[0]};
        },
        2, 1);
    cora::Rng rng(11);
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<double> lo, hi;
        for (const double base : {-2.0, 1.0, -2.0}) {
            lo.push_back(base + rng.uniform(0.0, 3.0));
            hi.push_back(lo.back() + rng.uniform(0.0, 0.5));
        }
        const auto T = sys.third_order_enclosure(box({lo[0], lo[1]}, {hi[0], hi[1]}),
                                                 box({lo[2]}, {hi[2]}));
        for (int sample = 0; sample < 20; ++sample) {
            const double x = rng.uniform(lo[0], hi[0]), y = rng.uniform(lo[1], hi[1]),
                         u = rng.uniform(lo[2], hi[2]);
            const auto holds = [&](int64_t j, int64_t k, int64_t l, double value) {
                const auto &r = T[at(3, 0, j, k, l)];
                const double a = r ? r->lo.data()[0] : 0.0, z = r ? r->hi.data()[0] : 0.0;
                const double slack = 1e-9 * (1.0 + std::abs(value));
                check(a - slack <= value && value <= z + slack,
                      b + ": d3 " + std::to_string(j) + std::to_string(k) + std::to_string(l));
            };
            holds(0, 0, 0, -std::cos(x) * y);
            holds(0, 0, 1, -std::sin(x));
            holds(1, 1, 1, -6.0 * u * u * u / std::pow(y, 4));
            holds(1, 1, 2, 6.0 * u * u / std::pow(y, 3));
            holds(1, 2, 2, -6.0 * u / (y * y));
            holds(2, 2, 2, 6.0 / y);
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        by_hand(b);
        edge_cases(b);
        property(b);
    });
    return test::finish("nonlinearSys third order");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
