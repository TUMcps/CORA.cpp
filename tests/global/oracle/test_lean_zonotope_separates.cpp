// test_lean_zonotope_separates - priv_separates against CORALean's zonotope.separates, bit for bit
//
// Zonotope::is_intersecting "exact" answers false, while its programs are checked, only where
// priv_separates proves the sets apart. Here the verdict equals CORALean's for directions that
// separate, that do not, zero, huge and tiny ones, with and without a tolerance, in
// dimensions 1 to 8, on random sets and on boxes that touch or nearly touch.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/zonotope/separates

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "sets/zonotope/private/priv.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::oracle::Random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The verdicts of both on one direction and tolerance, which have to agree; returns it.
bool aux_compare(const Zonotope &Z, const Zonotope &S, double tol, const std::vector<double> &y) {
    const bool mine = priv_separates(priv_host_zonotope(Z), priv_host_zonotope(S), tol, y);
    const Tensor direction = Tensor::from_data(y, {int64_t(y.size()), 1});
    const bool theirs = lean::Zonotope(Z).separates(lean::Zonotope(S), direction, tol);
    test::check(mine == theirs, "zonotope.separates: " + std::to_string(mine) + " against " +
                                    std::to_string(theirs));
    return mine;
}

/// The directions of a pair: from center to center and against it, random, zero, and each with one
/// entry huge, tiny or -0.
std::vector<std::vector<double>> aux_directions(Random &rnd, const HostZonotope &Z,
                                                const HostZonotope &S) {
    std::vector<double> towards = Z.c, against = Z.c;
    for (std::size_t i = 0; i < towards.size(); ++i) {
        towards[i] = S.c[i] - Z.c[i];
        against[i] = -towards[i];
    }
    std::vector<std::vector<double>> out = {towards, against, rnd.direction(Z.n).data(),
                                            std::vector<double>(std::size_t(Z.n), 0.0)};
    // (no NaN, infinity or overflow: the oracle has no such values)
    for (const double odd : {1e300, -1e300, 1e-307, 1e-200, -0.0}) {
        std::vector<double> y = towards;
        y[0] = odd;
        out.push_back(y);
        out.emplace_back(std::size_t(Z.n), odd);
    }
    return out;
}

/// The zonotope of the box of radius 1 about (shift, 0, ..., 0).
Zonotope aux_box(int64_t n, double shift) {
    std::vector<double> c(std::size_t(n), 0.0), G(std::size_t(n * n), 0.0);
    c[0] = shift;
    for (int64_t i = 0; i < n; ++i) {
        G[std::size_t(i * n + i)] = 1.0;
    }
    return {Tensor::from_data(c, {n}), Tensor::from_data(G, {n, n})};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("zonotope.separates", [](Random &rnd) {
        // the certificate rounds its sums outward: the oracle's binary64
        const lean::DTypeScope binary64("binary64");
        int proved = 0;
        for (int64_t n = 1; n <= 8; ++n) {
            // random sets, the second one moved away by 0, 4 and 40 in every coordinate
            for (const double shift : {0.0, 4.0, 40.0}) {
                const Zonotope Z = rnd.zonotope(n, n + 1);
                const Zonotope base = rnd.zonotope(n, 2);
                const Zonotope S(base.center() + shift, base.generators());
                const HostZonotope h = priv_host_zonotope(Z), g = priv_host_zonotope(S);
                for (const std::vector<double> &y : aux_directions(rnd, h, g)) {
                    for (const double tol : {0.0, 1e-9}) {
                        proved += aux_compare(Z, S, tol, y);
                    }
                }
            }
            // boxes that touch, and nearly touch from both sides
            for (const double shift : {2.0, 2.0 + 0x1p-40, 2.0 - 0x1p-40, 2.0 + 1e-9, 3.0}) {
                std::vector<double> y(std::size_t(n), 0.0);
                y[0] = 1.0;
                for (const double tol : {0.0, 1e-9, 1e-6}) {
                    aux_compare(aux_box(n, 0.0), aux_box(n, shift), tol, y);
                }
            }
        }
        test::check(proved > 0, "zonotope.separates: some directions prove the sets apart");
    });
    return test::finish("lean zonotope separates");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
