// test_lean_zonotope_contains_approx - contains "approx" of two zonotopes against CORALean
//
// The check of a containment witness (priv_contains_zonotope) runs in directed rounding on every
// backend, so it is compared at binary64, the sound type, answer by answer: with the oracle's own
// witness for any two sets, and with given ones, right and wrong, through
// zonotope.reduceUnderApprox, which takes H and answers with the candidate exactly if
// containsZonotope accepts it. What CORALean proves, contains "approx" and "approx:st" find too.

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/private/priv_zonotopeContainment_SadraddiniTedrake.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/scalar_interval.h"
#include "oracle_testing.h"
#include "sets/zonotope/private/priv.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;


namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORALean's Zonotope.rightInvCandidate of the generators of Z (n x h): G'(G G')^-1 by an
/// elimination without pivoting, (h x n) row-major, in directed rounding.
std::vector<double> aux_candidate(const HostZonotope &Z) {
    using namespace cora::detail;
    const int64_t n = Z.n, h = Z.m;
    // 1. the Gram matrix and the identity beside it
    std::vector<double> A(std::size_t(n * n)), B(std::size_t(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        B[i * n + i] = 1.0;
        for (int64_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int64_t l = h; l-- > 0;) {
                sum = add_up(mul_up(Z.G[i * h + l], Z.G[j * h + l]), sum);
            }
            A[i * n + j] = sum;
        }
    }
    // 2. row k to a unit pivot, then cleared from every other row
    for (int64_t k = 0; k < n; ++k) {
        const std::vector<double> A0 = A, B0 = B;
        const double p = A0[k * n + k];
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                const double a = div_down(A0[k * n + j], p), b = div_down(B0[k * n + j], p);
                const double f = A0[i * n + k];
                A[i * n + j] = i == k ? a : sub_down(A0[i * n + j], mul_up(f, a));
                B[i * n + j] = i == k ? b : sub_down(B0[i * n + j], mul_up(f, b));
            }
        }
    }
    // 3. the generators times the inverse
    std::vector<double> H;
    for (int64_t j = 0; j < h; ++j) {
        for (int64_t i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int64_t l = n; l-- > 0;) {
                sum = add_up(mul_up(Z.G[l * h + j], B[l * n + i]), sum);
            }
            H.push_back(sum);
        }
    }
    return H;
}

/// The oracle's answer whether the zonotope with the center of Z and the generators Gr lies in Z by
/// the witness H.
bool aux_oracle_accepts(const Zonotope &Z, const Tensor &Gr, const std::vector<double> &H) {
    const Tensor witness = Tensor::from_data(H, {Z.nr_generators(), Z.dim()});
    const auto res = lean::ask("zonotope.reduceUnderApprox", {{"Z", lean::Zonotope(Z)},
                                                              {"Gr", lean::Tensor(Gr)},
                                                              {"H", lean::Tensor(witness)}})
                         .get<std::optional<lean::Zonotope>>("Z");
    // refused: the center alone, or nothing
    return res && res->gather().first.nr_generators() > 0;
}

/// Any two sets by the witness that the oracle forms itself: copies of Z of scales around one,
/// moved by up to a tenth of a generator; the numbers of true and false answers.
std::pair<int, int> aux_check_own_witness(oracle::Random &rnd) {
    const lean::DTypeScope dtype("binary64");
    int accepted = 0, refused = 0;
    for (const auto &[n, m] : {std::pair{1, 1}, {2, 2}, {2, 3}, {3, 5}, {4, 4}, {5, 8}}) {
        for (const double factor :
             {0.0, 0.2, 0.5, 0.9, 1 - 1e-6, 1 - 1e-12, 1 - 1e-14, 1 - 1e-15, 1.0, 1 + 1e-15, 2.0}) {
            for (const double shift : {0.0, 1e-13, 0.1}) {
                const Zonotope Z = rnd.zonotope(n, m);
                const Zonotope S(Z.center() + Z.generators().slice(0, 0, 1).squeeze(0) * shift,
                                 Z.generators() * factor);
                const HostZonotope outer = priv_host_zonotope(Z);
                const bool mine =
                    priv_contains_zonotope(outer, priv_host_zonotope(S), aux_candidate(outer));
                const auto theirs = lean::Zonotope(Z).contains(lean::Zonotope(S));
                test::check(theirs.value == mine,
                            "contains: the check at factor " + std::to_string(factor));
                // what the oracle proves, the method finds too
                test::check(!theirs.value || Z.contains(S, "approx:st"),
                            "contains: approx finds what the oracle proves");
                ++(mine ? accepted : refused);
            }
        }
    }
    return {accepted, refused};
}

/// Given witnesses: the oracle's own one, slightly and grossly wrong, of zeros and too large, for
/// sets inside, touching and outside.
std::pair<int, int> aux_check_given_witness(oracle::Random &rnd) {
    const lean::DTypeScope dtype("binary64");
    int accepted = 0, refused = 0;
    for (const auto &[n, m] : {std::pair{2, 2}, {2, 4}, {3, 5}}) {
        const Zonotope Z = rnd.zonotope(n, m);
        const HostZonotope outer = priv_host_zonotope(Z);
        const std::vector<double> H = aux_candidate(outer);
        for (const double factor : {0.3, 1 - 1e-12, 1.0, 1.5}) {
            for (const double error : {0.0, 1e-16, 1e-13, 1e-9, 1e-4, 0.02, 0.1, 0.5, 1e6, -1.0}) {
                // every entry off by the relative error, with the sign of a checkerboard; -1: zeros
                std::vector<double> wrong = H;
                for (std::size_t i = 0; i < wrong.size(); ++i) {
                    wrong[i] = error < 0 ? 0.0 : wrong[i] * (1 + (i % 2 == 0 ? error : -error));
                }
                const Zonotope S(Z.center(), Z.generators() * factor);
                const Tensor Gr = S.generators().matrix_transpose();
                const bool mine = priv_contains_zonotope(outer, priv_host_zonotope(S), wrong);
                test::check(mine == aux_oracle_accepts(Z, Gr, wrong),
                            "contains: a witness off by " + std::to_string(error));
                test::check(!mine || factor < 1.0, "contains: no witness proves a false claim");
                ++(mine ? accepted : refused);
            }
        }
    }
    return {accepted, refused};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // the answers that CORALean proves are those of the checked programs, on every backend
    const LinProgCheckScope on("on");
    oracle::run("zonotope.contains", [](oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair{2, 3}, {3, 5}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            // half of Z about its center is in Z, one and a half times is not
            const Zonotope inner = Zonotope(Z.center(), Z.generators() * 0.5);
            const Zonotope outer = Zonotope(Z.center(), Z.generators() * 1.5);
            // both answers agree with the oracle
            oracle::check(Z.contains(inner, "approx:st"),
                          lean::Zonotope(Z).contains(lean::Zonotope(inner)));
            oracle::check(Z.contains(inner, "approx"),
                          lean::Zonotope(Z).contains(lean::Zonotope(inner)));
            oracle::check(Z.contains(outer, "approx:st"),
                          lean::Zonotope(Z).contains(lean::Zonotope(outer)));
        }
    });
    oracle::run("zonotope.contains", [](oracle::Random &rnd) {
        // both answers occur, so the comparison says something
        const auto [accepted, refused] = aux_check_own_witness(rnd);
        test::check(accepted > 20 && refused > 20, "contains: both answers with the own witness");
    });
    oracle::run("zonotope.reduceUnderApprox", [](oracle::Random &rnd) {
        const auto [accepted, refused] = aux_check_given_witness(rnd);
        test::check(accepted > 10 && refused > 10, "contains: both answers with given witnesses");
    });
    return test::finish("lean zonotope contains approx");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
