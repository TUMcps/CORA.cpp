// test_lean_checks_enclosures - the answers of polytope ellipsoid and matPolytope matZonotope
//
// The inner ellipsoid of a halfspace polytope and the matrix zonotope around a matrix polytope:
// the oracle checks that the ellipsoid lies in every halfspace, and that the zonotope holds
// every vertex matrix, hence the whole polytope, exactly over the rationals.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polytope/ellipsoid.m [one-sided]
// ORACLE: matrixSet/@matPolytope/matZonotope.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "check_testing.h"
#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;
using namespace test::oracle::check_answer;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void aux_inner(oracle::Random &rnd) {
    for (const int64_t n : {2, 3}) {
        for (int t = 0; t < 3; ++t) {
            // a box with one more halfspace
            std::vector<double> A, b;
            for (int64_t i = 0; i < n; ++i) {
                for (const double s : {1.0, -1.0}) {
                    for (int64_t j = 0; j < n; ++j) {
                        A.push_back(j == i ? s : 0.0);
                    }
                    b.push_back(rnd.uniform(1.0, 2.0));
                }
            }
            for (int64_t j = 0; j < n; ++j) {
                A.push_back(1.0);
            }
            b.push_back(rnd.uniform(1.0, 2.0));
            // the ellipsoid inside, and the rows [a, beta] of the request
            const int64_t m = int64_t(b.size());
            const Polytope P(Tensor::from_data(A, {m, n}), Tensor::from_data(b, {m}));
            // its answer
            const Ellipsoid E = P.ellipsoid("inner");
            // the request with the shape Q
            const auto ask = [&](const Tensor &Q) {
                std::vector<std::vector<double>> R;
                for (int64_t i = 0; i < m; ++i) {
                    std::vector<double> row(A.begin() + i * n, A.begin() + (i + 1) * n);
                    row.push_back(b[std::size_t(i)]);
                    R.push_back(row);
                }
                return Json::object()
                    .set("n", Json(n))
                    .set("tol", num(1e-6))
                    .set("Q", rows(Q))
                    .set("q", vec(E.q()))
                    .set("R", lean::wire_rows(R));
            };
            yes("ellipsoid inner", "polytope.checkInsideRows", ask(E.Q()));
            no("a larger ellipsoid", "polytope.checkInsideRows", ask(E.Q() * 1.1));
        }
    }
}

void aux_mat_zonotope(oracle::Random &rnd) {
    for (const int64_t p : {2, 4, 6}) {
        const Tensor W = rnd.matrix(p, 4).reshape({p, 2, 2});
        const Zonotope Z = Polytope::matrix(W).mat_zonotope().stacked();
        // the vertex matrices stacked column by column
        const Tensor V = W.matrix_transpose().reshape({p, 4});
        const std::vector<double> c = Z.center().data(), G = Z.generators().data(), x = V.data();
        const std::size_t h = G.size() / 4;
        // the factors of every vertex, by a linear program with the least misfit
        std::vector<std::vector<double>> B;
        for (std::size_t v = 0; v < std::size_t(p); ++v) {
            LinProg lp;
            lp.n = int(h) + 8;
            lp.f.assign(std::size_t(lp.n), 0.0);
            lp.lb.assign(std::size_t(lp.n), 0.0);
            lp.ub.assign(std::size_t(lp.n), 1e6);
            // the factors within [-1, 1], the misfits nonnegative
            for (std::size_t j = 0; j < h; ++j) {
                lp.lb[j] = -1.0;
                lp.ub[j] = 1.0;
            }
            // one equation per coordinate, with its misfit of either sign
            for (std::size_t i = 0; i < 4; ++i) {
                std::vector<double> row(std::size_t(lp.n), 0.0);
                for (std::size_t j = 0; j < h; ++j) {
                    row[j] = G[4 * j + i];
                }
                row[h + 2 * i] = 1.0;
                row[h + 2 * i + 1] = -1.0;
                lp.f[h + 2 * i] = lp.f[h + 2 * i + 1] = 1.0;
                lp.Aeq.insert(lp.Aeq.end(), row.begin(), row.end());
                lp.beq.push_back(x[4 * v + i] - c[i]);
            }
            std::vector<double> beta = linprog(lp).x;
            beta.resize(h);
            for (double &value : beta) {
                value = std::clamp(value, -1.0, 1.0);
            }
            B.push_back(beta);
        }
        // the request with these generators
        const auto ask = [&](const Tensor &generators) {
            return request(4)
                .set("c", vec(Z.center()))
                .set("G", rows(generators))
                .set("points", rows(V))
                .set("B", lean::wire_rows(B));
        };
        yes("matZonotope", "zonotope.checkHoldsPoints", ask(Z.generators()));
        no("a smaller zonotope", "zonotope.checkHoldsPoints", ask(Z.generators() * 0.9));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("zonotope.checkHoldsPoints")) {
        return test::finish("lean checks enclosures");
    }
    oracle::run("polytope.checkInsideRows", aux_inner);
    oracle::run("zonotope.checkHoldsPoints", aux_mat_zonotope);
    return test::finish("lean checks enclosures");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
