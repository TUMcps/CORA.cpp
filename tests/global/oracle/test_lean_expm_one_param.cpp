// test_lean_expm_one_param - the powers and input terms of expm_one_param against CORALean
//
// expm_one_param (CORA's expmOneParam) returns the enclosure and the remainder of CORALean's
// MatExp.expmOneParam, compared through reach (test_lean_lin_param_reach_zono), and beside them the
// powers (rM)^k and the input terms for u(b) = c + b g, which no theorem covers. CORALean's
// expmOneParamSeriesFloat runs the same operations for those in its matrix-zonotope float layer, in
// the same order. The step's powers r^k (repeated multiplication) and weights r^k / k! (libm's
// std::pow) are inputs of both sides; every other operation is compared bit for bit at nearest,
// with and without an input, for the orders 1 to 6.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: matrixSet/@matZonotope/expmOneParam.m
// ORACLE: coracpp/matZonotope/expm_one_param_terms

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/oracle/expm_one_param_series.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "dynamics/linear_sys/private/priv_float_scalars.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::oracle::check;
using test::oracle::Random;
using test::oracle::without_negative_zero;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The data of the generators of a set, one matrix after the other.
std::vector<double> aux_flat(const std::vector<lean::Tensor> &G) {
    std::vector<double> out;
    for (const lean::Tensor &g : G) {
        const std::vector<double> d = g.gather().data();
        out.insert(out.end(), d.begin(), d.end());
    }
    return out;
}

/// A set of CORA.cpp (center, generators) against the oracle's.
void aux_same(const std::string &name, const Zonotope &mine, const lean::SeriesSet &theirs) {
    check(name + " c", without_negative_zero(mine.center().data()),
          without_negative_zero(theirs.c.gather().data()));
    check(name + " G", without_negative_zero(mine.generators().data()),
          without_negative_zero(aux_flat(theirs.G)));
}

/// The series of the matrix zonotope (C, G) to the order N, CORA.cpp's and the oracle's.
void aux_agree(const std::string &name, const Tensor &C, const Tensor &G, double r, int N,
               bool with_input, Random &rnd) {
    // 1. the inputs of both sides: the powers and weights of r, the input c + b g
    const int64_t n = C.size(-1);
    std::vector<double> rp, fk;
    for (int k = 1; k <= N; ++k) {
        rp.push_back(priv_float_power(static_cast<int>(k), r));
        fk.push_back(std::pow(r, double(k)) / priv_factorial(k));
    }
    const Tensor c = rnd.matrix(n, 1), g = rnd.matrix(n, 1);
    // 2. the series of CORA.cpp and of the oracle
    const Zonotope A = Zonotope::matrix(C, G.expand_dims(0));
    const std::optional<Zonotope> u =
        with_input ? std::optional<Zonotope>(Zonotope(c.squeeze(-1), g.matrix_transpose()))
                   : std::nullopt;
    const mat_exp::ExpmOneParamResult mine = mat_exp::expm_one_param(A, r, N, u);
    const lean::ExpmOneParamSeries theirs = lean::expm_one_param_series(
        {C, G, r, N, rp, fk,
         with_input ? std::optional<std::pair<Tensor, Tensor>>({c, g}) : std::nullopt});
    // 3. the powers and the input terms
    test::check(mine.powers.size() == theirs.powers.size(), name + ": the number of powers");
    for (std::size_t k = 0; k < mine.powers.size() && k < theirs.powers.size(); ++k) {
        aux_same(name + " power " + std::to_string(k + 1), mine.powers[k], theirs.powers[k]);
    }
    test::check(mine.constant_input.has_value() == theirs.input.has_value(),
                name + ": the input terms");
    if (mine.constant_input && theirs.input) {
        aux_same(name + " input", *mine.constant_input, *theirs.input);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("matZonotope.expmOneParamSeries", [](Random &rnd) {
        for (const int64_t n : {2, 3}) {
            for (const int N : {1, 2, 4, 6}) {
                const Tensor C = rnd.matrix(n, n) * 0.5, G = rnd.matrix(n, n) * 0.25;
                const std::string size = ", n=" + std::to_string(n) + ", N=" + std::to_string(N);
                aux_agree("free" + size, C, G, 0.1, N, false, rnd);
                aux_agree("input" + size, C, G, 0.1, N, true, rnd);
            }
        }
    });
    return test::finish("lean expm one param");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
