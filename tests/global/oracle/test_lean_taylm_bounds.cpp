// test_lean_taylm_bounds - the range methods and the re-expansion of Taylor models
//
// Taylm::interval with the methods "bnb", "bnbAdv" and "bernstein" and Taylm::reexpand against the
// oracle's taylm.interval and taylm.reexpand (Taylm.optBnbInPlace, optBnbAdvAppend,
// optBernsteinTensor and reexpandMerged), bit for bit: models of random intervals and zonotopes,
// their products and powers, which have remainders, several tolerances, and boxes of every kind
// (inner, at the border, a point, the unit box). The oracle's wire form has no -0.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@taylm/interval.m
// ORACLE: contSet/@taylm/optBnb.m
// ORACLE: contSet/@taylm/optBnbAdv.m
// ORACLE: contSet/@taylm/optBernstein.m
// ORACLE: contSet/@taylm/reexpand.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/taylm.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA.cpp's model against the oracle's: the terms in order, the remainder, no error interval.
void aux_check(const std::string &what, const cora::sets::Taylm &mine, const lean::Taylm &theirs) {
    const auto &terms = theirs.terms();
    test::check(mine.get_coef().size() == terms.size(), what + ": the number of terms");
    std::size_t i = 0;
    for (const auto &[m, c] : mine.get_coef()) {
        if (i >= terms.size()) {
            break;
        }
        test::check(m == terms[i].first, what + ": the monomials in the map's order");
        oracle::check(what + " coefficient " + std::to_string(i), c, terms[i].second);
        ++i;
    }
    oracle::check(what + " remainder inf", mine.remainder()[0], theirs.remainder()[0]);
    oracle::check(what + " remainder sup", mine.remainder()[1], theirs.remainder()[1]);
    test::check(theirs.error()[0] == 0.0 && theirs.error()[1] == 0.0, what + ": no error interval");
}

/// Models of 1 to 3 variables: the coordinates of intervals and zonotopes, and products, powers
/// and sums of them, truncated at their order.
std::vector<cora::sets::Taylm> aux_models(oracle::Random &rnd) {
    std::vector<cora::sets::Taylm> out;
    for (const int64_t n : {1, 2, 3}) {
        for (const int order : {2, 4}) {
            const auto x = cora::sets::Taylm::from_interval(rnd.box(n), order);
            const auto &a = x.front(), &b = x.back();
            out.push_back(a);
            out.push_back(a.times(b).plus(b.power(3)));
            out.push_back(a.power(4).plus(b.times(-1.5)).plus(a.times(a).times(b)));
        }
    }
    return out;
}

/// A box in the unit box: inner, at the lower border, a point in the first variable, all of it.
cora::sets::Interval aux_box(oracle::Random &rnd, int64_t n, int kind) {
    std::vector<double> lo(std::size_t(n), -1.0), hi(std::size_t(n), 1.0);
    for (std::size_t i = 0; i < std::size_t(n) && kind != 3; ++i) {
        const double w = 0.0625 * double(1 + int(i) + kind);
        lo[i] = kind == 1 ? -1.0 : 0.25 * rnd.scalar() / 4.0 - w;
        hi[i] = kind == 2 && i == 0 ? lo[i] : lo[i] + 2 * w;
    }
    return {Tensor::from_data(lo, {n}), Tensor::from_data(hi, {n})};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // the searches, at a coarse and at a fine tolerance, and the Bernstein coefficients
    oracle::run("taylm.interval", [](oracle::Random &rnd) {
        for (const cora::sets::Taylm &T : aux_models(rnd)) {
            for (const std::string method : {"bnb", "bnbAdv", "bernstein"}) {
                for (const double eps : {0.25, 0.01}) {
                    const cora::sets::Interval mine = T.interval(method, eps);
                    const auto theirs = lean::Taylm(T).bounds(method, eps);
                    oracle::check(method + " inf", mine.inf().item(), theirs[0]);
                    oracle::check(method + " sup", mine.sup().item(), theirs[1]);
                }
            }
        }
    });

    // the model on a box
    oracle::run("taylm.reexpand", [](oracle::Random &rnd) {
        for (const cora::sets::Taylm &T : aux_models(rnd)) {
            for (const int kind : {0, 1, 2, 3}) {
                const cora::sets::Interval I = aux_box(rnd, T.num_vars(), kind);
                aux_check("reexpand", T.reexpand(I),
                          lean::Taylm(T).reexpand(I.center(), I.half_width()));
            }
        }
    });

    return test::finish("lean taylm bounds");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
