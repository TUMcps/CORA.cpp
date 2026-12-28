// test_semidefprog_property - random semidefinite programs against weak duality
//
// Programs with a known interior point of the constraints and of the multipliers, with and without
// a log det term, an equality and an inequality row: the solver must call them optimal. The test
// computes from the data alone that x is feasible, that the multipliers are, and that both values
// agree (so no point is better), and that random feasible points cost more. Programs built around
// a certificate are infeasible, those built around a ray unbounded, and are never called optimal.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/global/semidefprog

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using cora::block_matrix;
using cora::Rng;
using cora::SemidefBlock;
using cora::SemidefProg;
using cora::semidefprog;
using cora::SemidefProgResult;
using cora::SemidefVariables;
using cora::Tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Status = SemidefProgResult::Status;

/// A random symmetric matrix (s, s).
Tensor symmetric(Rng &rng, int64_t s) {
    const Tensor A = Tensor::from_data(rng.normal(std::size_t(s * s), 1.0), {s, s});
    return (A + A.matrix_transpose()) * 0.5;
}

/// A random positive definite matrix (s, s).
Tensor definite(Rng &rng, int64_t s) {
    const Tensor A = symmetric(rng, s);
    return A.matmul(A) * (1.0 / double(s)) + Tensor::eye(s) * 0.05;
}

/// The inner product of two matrices.
double dot(const Tensor &A, const Tensor &B) { return A.multiply(B).sum().item(); }

/// The matrix F_i of the block F.
Tensor part(const Tensor &F, int64_t i) {
    return F.slice(0, i, i + 1).reshape({F.shape()[1], F.shape()[2]});
}

/// F(x).
Tensor at(const Tensor &F, const std::vector<double> &x) {
    Tensor sum = part(F, 0);
    for (std::size_t i = 0; i < x.size(); ++i) {
        sum = sum + part(F, int64_t(i) + 1) * x[i];
    }
    return sum;
}

/// log det of a positive definite matrix.
double log_det(const Tensor &A) { return A.eigh().first.log().sum().item(); }

/// A program of one block (s, s) in n variables with x = 0 and the multiplier V inside, the weight
/// w, the row a'x <= 1 and the equality e'x = 0.
struct Instance {
    SemidefProg p;
    Tensor a, e;
};

Instance instance(Rng &rng, int64_t n, int64_t s, double w) {
    std::vector<Tensor> F = {definite(rng, s)};
    const Tensor V = definite(rng, s);
    std::vector<double> c;
    for (int64_t i = 0; i < n; ++i) {
        F.push_back(symmetric(rng, s));
        c.push_back(dot(F.back(), V));
    }
    // the program
    Instance out;
    out.a = Tensor::from_data(rng.normal(std::size_t(n), 1.0), {1, n});
    out.e = Tensor::from_data(rng.normal(std::size_t(n), 1.0), {1, n});
    out.p.n = n;
    out.p.c = Tensor::from_data(c, {n});
    out.p.blocks = {{Tensor::stack(F), w}};
    out.p.Aineq = out.a;
    out.p.bineq = Tensor({1.0});
    out.p.Aeq = out.e;
    out.p.beq = Tensor({0.0});
    return out;
}


// Solvable programs -------------------------------------------------------------------------------

/// The cost of the program at x.
double cost(const SemidefProg &p, const std::vector<double> &x) {
    const double w = p.blocks[0].log_det;
    const double linear = dot(p.c, Tensor::from_data(x, {p.n}));
    return w > 0.0 ? linear - w * log_det(at(p.blocks[0].F, x)) : linear;
}

/// The value of the multipliers of the result, computed from the data; it checks that they are
/// feasible: Z psd, lambda >= 0, c_i = <F_i, Z> - lambda a_i - mu e_i.
double dual_value(const Instance &in, const SemidefProgResult &r, const std::string &what) {
    const Tensor &F = in.p.blocks[0].F;
    const int64_t s = F.shape()[1];
    const Tensor Z = Tensor::from_data(r.dual_blocks[0], {s, s});
    check(Z.eigh().first.min().item() >= -1e-9 && r.dual_ineq[0] >= 0.0, what + ": Z psd");
    double worst = 0.0;
    for (int64_t i = 0; i < in.p.n; ++i) {
        const double left = in.p.c.data()[std::size_t(i)] - dot(part(F, i + 1), Z) +
                            r.dual_ineq[0] * in.a.data()[std::size_t(i)] +
                            r.dual_eq[0] * in.e.data()[std::size_t(i)];
        worst = std::max(worst, std::abs(left));
    }
    check(worst < 1e-6, what + ": the multipliers are stationary");
    const double w = in.p.blocks[0].log_det;
    const double extra = w > 0.0 ? w * (log_det(Z) - double(s) * std::log(w) + double(s)) : 0.0;
    return extra - dot(part(F, 0), Z) - r.dual_ineq[0];
}

/// Random solvable programs: optimal by weak duality, and no random feasible point is better.
void solvable() {
    Rng rng(1);
    for (const double w : {0.0, 1.0, 0.1}) {
        for (const int64_t n : {2, 6, 15}) {
            for (const int64_t s : {3, 8, 12}) {
                const std::string what = "n " + std::to_string(n) + ", s " + std::to_string(s) +
                                         ", w " + std::to_string(w);
                const Instance in = instance(rng, n, s, w);
                const SemidefProgResult r = semidefprog(in.p);
                check(r.status == Status::optimal, what + ": optimal");
                if (r.status != Status::optimal) {
                    continue;
                }
                // the answer in the data of the program
                const Tensor x = Tensor::from_data(r.x, {n});
                check(at(in.p.blocks[0].F, r.x).eigh().first.min().item() > -1e-7 &&
                          dot(in.a, x.reshape({1, n})) < 1.0 + 1e-7 &&
                          std::abs(dot(in.e, x.reshape({1, n}))) < 1e-7,
                      what + ": x is feasible");
                const double value = cost(in.p, r.x), size = 1.0 + std::abs(value);
                check(std::abs(value - r.fval) < 1e-7 * size &&
                          std::abs(value - dual_value(in, r, what)) < 1e-6 * size,
                      what + ": the values agree");
                // points between the solution and random directions, as far as they are feasible
                for (int k = 0; k < 20; ++k) {
                    Tensor d = Tensor::from_data(rng.normal(std::size_t(n), 0.3), {1, n});
                    d = d - in.e * (dot(d, in.e) / dot(in.e, in.e));
                    const std::vector<double> y = (d + x.reshape({1, n}) * 0.5).data();
                    const bool inside = at(in.p.blocks[0].F, y).eigh().first.min().item() > 0.0 &&
                                        dot(in.a, Tensor::from_data(y, {1, n})) <= 1.0;
                    check(!inside || cost(in.p, y) >= value - 1e-6 * size,
                          what + ": no better point");
                }
            }
        }
    }
}


/// The ellipsoid { B u | |u| <= 1 } of greatest volume in many random halfspaces a'y <= 1, one
/// matrix inequality each: it touches some of them and lies in all.
void many_blocks() {
    Rng rng(4);
    for (const int64_t rows : {60, 200, 500}) {
        const int64_t n = 6;
        const Tensor A = Tensor::from_data(rng.normal(std::size_t(rows * n), 1.0), {rows, n});
        SemidefVariables v(A, n * (n + 1) / 2);
        const Tensor B = v.symmetric(n), one = v.constant(Tensor({{1.0}}));
        std::vector<SemidefBlock> blocks = {{B, 1.0}};
        for (int64_t i = 0; i < rows; ++i) {
            const Tensor a = A.slice(0, i, i + 1), Ba = B.matmul(a.matrix_transpose());
            blocks.push_back(
                {block_matrix({{v.constant(Tensor::eye(n)), Ba}, {Ba.matrix_transpose(), one}})});
        }
        const SemidefProgResult r = semidefprog(v.minimize({}, blocks));
        check(r.status == Status::optimal, std::to_string(rows) + " blocks: optimal");
        if (r.status == Status::optimal) {
            const double reach =
                A.matmul(SemidefVariables::value(B, r)).square().sum(1).max().item();
            check(std::abs(reach - 1.0) < 1e-6, std::to_string(rows) + " blocks: it touches");
        }
    }
}


// Programs without a solution ---------------------------------------------------------------------

/// Matrices orthogonal to a positive definite V with <F_0, V> = -1 leave no feasible point; the
/// certificate found is checked in the data.
void without_points() {
    Rng rng(2);
    for (const int64_t n : {1, 4, 10}) {
        const int64_t s = 6;
        const Tensor V = definite(rng, s);
        std::vector<Tensor> F;
        for (int64_t i = 0; i <= n; ++i) {
            const Tensor A = symmetric(rng, s);
            F.push_back(A - V * ((dot(A, V) + (i == 0 ? 1.0 : 0.0)) / dot(V, V)));
        }
        SemidefProg p;
        p.n = n;
        p.c = Tensor::from_data(rng.normal(std::size_t(n), 1.0), {n});
        p.blocks = {{Tensor::stack(F)}};
        // the certificate
        const SemidefProgResult r = semidefprog(p);
        check(r.status == Status::infeasible, "infeasible, n " + std::to_string(n));
        const Tensor Z = Tensor::from_data(r.dual_blocks[0], {s, s});
        double worst = std::abs(dot(F[0], Z) + 1.0);
        for (int64_t i = 1; i <= n; ++i) {
            worst = std::max(worst, std::abs(dot(F[std::size_t(i)], Z)));
        }
        check(worst < 1e-6 && Z.eigh().first.min().item() > -1e-9, "the certificate holds");
    }
}

/// A ray d with F(d) positive definite and c'd = -1 makes a program unbounded.
void without_end() {
    Rng rng(3);
    for (const int64_t n : {1, 4, 10}) {
        const int64_t s = 6;
        std::vector<Tensor> F;
        for (int64_t i = 0; i <= n; ++i) {
            F.push_back(symmetric(rng, s));
        }
        F[1] = definite(rng, s);
        SemidefProg p;
        p.n = n;
        std::vector<double> c = rng.normal(std::size_t(n), 1.0);
        c[0] = -1.0;
        p.c = Tensor::from_data(c, {n});
        p.blocks = {{Tensor::stack(F)}};
        const SemidefProgResult r = semidefprog(p);
        check(r.status == Status::unbounded, "unbounded, n " + std::to_string(n));
        F[0] = F[0].zeros_like();
        check(at(Tensor::stack(F), r.x).eigh().first.min().item() > -1e-5 &&
                  dot(p.c, Tensor::from_data(r.x, {n})) < 0.0,
              "the ray holds");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    solvable();
    many_blocks();
    without_points();
    without_end();
    return test::finish("semidefprog property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
