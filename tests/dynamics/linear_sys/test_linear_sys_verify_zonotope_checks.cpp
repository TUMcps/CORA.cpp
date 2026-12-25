// test_linear_sys_verify_zonotope_checks - the decisions of the zonotope pass, touched closely
//
// What the proof of a verdict rests on in the pass of reachavoid:zonotope, each held against a
// value known without it: a safe set holds a zonotope exactly below the offset that is its support
// value (center, generators and error box each dominating once); a polytope is apart from a
// zonotope on one side of a gap of 2^-20 and not on the other, where it touches each facet of a
// hexagon and no row of it separates alone; and a witness holds exactly where the trajectory of its
// initial state and input, computed here by a matrix exponential, violates the specification (by
// more than the 1e-3 that the witness encloses it to).

// Authors:       Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's verify has no float proof

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;

double dot(const Vec &a, const Vec &b) {
    double s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

/// Small integers, so that every support value below is exact.
Vec aux_integers(Rng &rng, std::size_t n, double most) {
    Vec v = rng.uniform(n, -most, most);
    for (double &x : v) {
        x = std::round(x);
    }
    return v;
}

/// A halfspace holds the zonotope exactly if its offset is above the support value.
void safe_sets() {
    Rng rng(3);
    const double step = std::ldexp(1.0, -30);
    for (int trial = 0; trial < 120; ++trial) {
        const std::size_t q = 1 + std::size_t(trial % 4);
        // the center, the generators and the error box dominate in turn
        const int large = trial % 3;
        VerifyZono Z{aux_integers(rng, q, large == 0 ? 1000 : 3), {}, Vec(q)};
        for (std::size_t j = 0; j < std::size_t(trial % 5); ++j) {
            Z.G.push_back(aux_integers(rng, q, large == 1 ? 1000 : 3));
        }
        const Vec r = aux_integers(rng, q, large == 2 ? 1000 : 3);
        for (std::size_t i = 0; i < q; ++i) {
            Z.r[i] = std::abs(r[i]);
        }
        // the support value of three rows, exact in integers
        VerifySpecSet S;
        Vec h;
        for (std::size_t row = 0; row < 3; ++row) {
            const Vec a = aux_integers(rng, q, 5);
            double value = dot(a, Z.c);
            for (const Vec &g : Z.G) {
                value += std::abs(dot(a, g));
            }
            for (std::size_t i = 0; i < q; ++i) {
                value += std::abs(a[i]) * Z.r[i];
            }
            S.a.push_back(a);
            h.push_back(value);
        }
        const std::string at = "safe " + std::to_string(trial);
        S.b = {h[0] + step, h[1] + step, h[2] + step};
        check(priv_verify_spec_holds(Z, S), at + ": holds above the support value");
        for (std::size_t row = 0; row < 3; ++row) {
            VerifySpecSet T = S;
            T.b[row] = h[row];
            check(!priv_verify_spec_holds(Z, T), at + ": not at it, row " + std::to_string(row));
        }
    }
}

/// An unsafe cone at each of the six facets of a hexagon, its apex outside or inside by 2^-20: no
/// row separates alone, the two of them together do. Rows that bound nothing near the set stand
/// before, between or after them.
void apart_at_facets() {
    const double gap = std::ldexp(1.0, -20);
    const std::vector<Vec> generators{{2, 0}, {1, 1}, {-1, 3}};
    const Vec center{5, -7};
    for (std::size_t k = 0; k < generators.size(); ++k) {
        for (const double side : {1.0, -1.0}) {
            const Vec &g = generators[k];
            const Vec normal{side * -g[1], side * g[0]};
            // the middle of the facet: the center and every other generator towards the normal
            Vec middle = center;
            for (std::size_t j = 0; j < generators.size(); ++j) {
                const double way = j == k ? 0.0 : dot(normal, generators[j]) > 0 ? 1.0 : -1.0;
                middle = {middle[0] + way * generators[j][0], middle[1] + way * generators[j][1]};
            }
            for (const double offset : {gap, -gap}) {
                const Vec apex{middle[0] + offset * normal[0], middle[1] + offset * normal[1]};
                const Vec a1{-normal[0] + 4 * g[0], -normal[1] + 4 * g[1]};
                const Vec a2{-normal[0] - 4 * g[0], -normal[1] - 4 * g[1]};
                const Vec loose{1, 0};
                for (std::size_t at = 0; at < 3; ++at) {
                    VerifySpecSet S;
                    S.safe = false;
                    S.a = {a1, a2};
                    S.b = {dot(a1, apex), dot(a2, apex)};
                    S.a.insert(S.a.begin() + std::ptrdiff_t(at), loose);
                    S.b.insert(S.b.begin() + std::ptrdiff_t(at), 1000.0);
                    const VerifyZono Z{center, generators, {0, 0}};
                    check(priv_verify_spec_holds(Z, S) == (offset > 0),
                          "facet " + std::to_string(k) + " side " + std::to_string(int(side)) +
                              " gap " + (offset > 0 ? "out" : "in") + " at " + std::to_string(at));
                }
            }
        }
    }
}

/// One row alone separates: the unsafe halfspace just beyond the set and just into it, in every
/// dimension, the error box taking part.
void apart_by_a_row() {
    Rng rng(9);
    const double step = std::ldexp(1.0, -30);
    for (int trial = 0; trial < 60; ++trial) {
        const std::size_t q = 1 + std::size_t(trial % 4);
        VerifyZono Z{aux_integers(rng, q, 9), {}, Vec(q, double(trial % 3))};
        Z.G.push_back(aux_integers(rng, q, 9));
        Vec a = aux_integers(rng, q, 5);
        a[0] = a[0] == 0 ? 1 : a[0];
        double low = dot(a, Z.c) - std::abs(dot(a, Z.G[0]));
        for (std::size_t i = 0; i < q; ++i) {
            low -= std::abs(a[i]) * Z.r[i];
        }
        VerifySpecSet S{false, {a}, {low - step}};
        check(priv_verify_spec_holds(Z, S), "row " + std::to_string(trial) + ": beyond the set");
        S.b = {low};
        check(!priv_verify_spec_holds(Z, S), "row " + std::to_string(trial) + ": touching it");
    }
}

/// x(t) from x0 under the constant input u: the exponential of A with the column B u.
Vec aux_state(const Vec &A, const Vec &Bu, const Vec &x0, double t) {
    const auto n = int64_t(x0.size());
    Vec M(std::size_t((n + 1) * (n + 1)), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            M[std::size_t(i * (n + 1) + j)] = A[std::size_t(i * n + j)] * t;
        }
        M[std::size_t(i * (n + 1) + n)] = Bu[std::size_t(i)] * t;
    }
    const Vec E = Tensor::from_data(M, {n + 1, n + 1}).expm().data();
    Vec x(std::size_t(n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        x[std::size_t(i)] = E[std::size_t(i * (n + 1) + n)];
        for (int64_t j = 0; j < n; ++j) {
            x[std::size_t(i)] += E[std::size_t(i * (n + 1) + j)] * x0[std::size_t(j)];
        }
    }
    return x;
}

/// Witnesses of three states, two outputs with negative entries and two input generators: the
/// offsets a distance 1e-3 to either side of the output of the trajectory.
void witnesses() {
    Rng rng(21);
    int held = 0, refused = 0;
    for (int trial = 0; trial < 60; ++trial) {
        const int large = trial % 3; // the initial state, the input, both
        VerifyZonoSystem sys;
        sys.n = 3, sys.m = 2, sys.k = 2, sys.p = 2, sys.q = 2;
        Vec A = rng.uniform(9, -1.0, 1.0);
        for (std::size_t i = 0; i < 3; ++i) {
            A[i * 4] -= 0.5;
        }
        sys.A = Tensor::from_data(A, {3, 3});
        sys.x0 = rng.uniform(3, -1.0, 1.0);
        sys.G0 = rng.uniform(6, -0.5, 0.5);
        sys.B = rng.uniform(6, -1.0, 1.0);
        sys.uc = rng.uniform(2, -1.0, 1.0);
        sys.GU = rng.uniform(4, -0.5, 0.5);
        sys.C = rng.uniform(6, -1.0, 1.0);
        for (std::size_t i = 0; i < 3; ++i) {
            sys.x0[i] *= large == 1 ? 1e-3 : 1.0;
        }
        for (double &u : sys.uc) {
            // not 0: without any input the witness finds no remainder bound once |A| t > 1
            u *= large == 0 ? 1e-9 : 3.0;
        }
        for (double &g : sys.GU) {
            g *= large == 0 ? 1e-9 : 3.0;
        }
        const Vec b = rng.uniform(2, -1.0, 1.0), beta = rng.uniform(2, -1.0, 1.0);
        const double t = trial % 4 == 0 ? 0.01 : rng.uniform(0.2, 2.0);
        // the point of the witness and its output
        Vec x0 = sys.x0, u = sys.uc, Bu(3, 0.0), y(2, 0.0);
        for (std::size_t i = 0; i < 3; ++i) {
            x0[i] += sys.G0[i * 2] * b[0] + sys.G0[i * 2 + 1] * b[1];
        }
        for (std::size_t i = 0; i < 2; ++i) {
            u[i] += sys.GU[i * 2] * beta[0] + sys.GU[i * 2 + 1] * beta[1];
        }
        for (std::size_t i = 0; i < 3; ++i) {
            Bu[i] = sys.B[i * 2] * u[0] + sys.B[i * 2 + 1] * u[1];
        }
        const Vec x = aux_state(A, Bu, x0, t);
        for (std::size_t l = 0; l < 2; ++l) {
            y[l] = sys.C[l * 3] * x[0] + sys.C[l * 3 + 1] * x[1] + sys.C[l * 3 + 2] * x[2];
        }
        VerifyZonotopePass pass(sys);
        const std::string at = "witness " + std::to_string(trial);
        const Vec a1 = rng.uniform(2, -1.0, 1.0), a2 = rng.uniform(2, -1.0, 1.0);
        const double d = 1e-3; // the witness encloses its point to within this
        // safe: violated by one row beyond its offset
        for (const std::size_t broken : {std::size_t(0), std::size_t(1), std::size_t(2)}) {
            VerifySpecSet S{true, {a1, a2}, {dot(a1, y) + d, dot(a2, y) + d}};
            if (broken < 2) {
                S.b[broken] -= 2 * d;
            }
            const bool mine = pass.witness(S, t, b, beta);
            check(mine == (broken < 2), at + ": safe, row " + std::to_string(broken));
            held += mine;
            refused += !mine;
        }
        // unsafe: inside every row, or beyond one
        for (const std::size_t outside : {std::size_t(0), std::size_t(1), std::size_t(2)}) {
            VerifySpecSet S{false, {a1, a2}, {dot(a1, y) + d, dot(a2, y) + d}};
            if (outside < 2) {
                S.b[outside] -= 2 * d;
            }
            check(pass.witness(S, t, b, beta) == (outside == 2),
                  at + ": unsafe, row " + std::to_string(outside));
        }
        // no witness outside the unit box of the factors, nor at the time 0
        const VerifySpecSet S{true, {a1}, {dot(a1, y) - 1.0}};
        check(pass.witness(S, t, b, beta) && !pass.witness(S, 0.0, b, beta) &&
                  !pass.witness(S, t, {1.0 + 1e-9, b[1]}, beta) &&
                  !pass.witness(S, t, b, {beta[0], -1.0 - 1e-9}),
              at + ": the times and factors of a witness");
    }
    check(held == 120 && refused == 60, "witnesses held and refused");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. the support values and separations
    safe_sets();
    apart_at_facets();
    apart_by_a_row();
    // 2. the witnesses
    witnesses();
    return test::finish("linearSys verify zonotope checks");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
