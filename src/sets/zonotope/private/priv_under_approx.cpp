// priv_under_approx - the under-approximating reductions that solve a program or cluster
//
// "scale" shrinks the generators of the "constOpt" reduction until the set lies in Z [3, 4].
// "boxLP", "boxCone" and "boxWetzlinger" keep the generators with the largest |g|_1 - |g|_inf and
// enclose the others from inside by a box in the frame of their principal axes: the largest by a
// linear program, the one of largest volume by a semidefinite program, or the enclosing box shrunk
// by the bound of its distance [2]. "cluster" adds the generators of one k-means cluster of
// directions. "sadraddini" alternates between the generators and the maps of the containment and
// minimizes the distance [1]. Every containment is the linear encoding of [1]: Gx diag(s) = Gy T
// with rows of |T| of sum at most 1. The results of the programs are proved inside while linear
// programs are checked (priv_proved_difference).
//
// Syntax:
//           Zred = priv_under_scale(Z, order);
//           Zred = priv_under_box_lp(Z, order);
//           Zred = priv_under_box_cone(Z, order);
//           Zred = priv_under_box_wetzlinger(Z, order);
//           Zred = priv_under_cluster(Z, order);
//           Zred = priv_under_sadraddini(Z, order);
//
// Inputs:
//           Z - a zonotope without zero generators and with more than order * n of them
//           order - generators per dimension of the result
//
// Outputs:
//           Zred - a zonotope inside Z with at most order * n generators
//
// See also: Zonotope::reduce_under_approx
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.
//    [2] M. Wetzlinger, A. Kulmburg, M. Althoff. "Adaptive parameter tuning for reachability
//        analysis of nonlinear systems", HSCC 2021.
//    [3] N. Kochdumper, S. Bak. "Conformant synthesis for Koopman operator linearized control
//        systems", CDC 2022, pp. 7327-7332.
//    [4] L. Luetzow, N. Kochdumper, M. Althoff. "Underapproximative methods for the order
//        reduction of zonotopes", IEEE Control Systems Letters 9, 2025.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Laura Luetzow
// CORA: contSet/@zonotope/reduceUnderApprox.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "global/kmeans.h"
#include "sets/con_zonotope/private/priv_held.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A matrix on the host, row-major.
struct Matrix {
    int64_t rows = 0, cols = 0;
    std::vector<double> data;

    double &operator()(int64_t i, int64_t j) { return data[std::size_t(i * cols + j)]; }
    double operator()(int64_t i, int64_t j) const { return data[std::size_t(i * cols + j)]; }
};

Matrix aux_zero(int64_t rows, int64_t cols) {
    return {rows, cols, std::vector<double>(std::size_t(rows * cols), 0.0)};
}

/// The generators of Z as columns (n, m).
Matrix aux_columns(const Zonotope &Z) {
    const Tensor G = Z.generators().matrix_transpose();
    return {G.shape()[0], G.shape()[1], G.data()};
}


// Linear programs ---------------------------------------------------------------------------------

/// A linear program in n variables, its rows added by their nonzero terms.
struct Rows {
    LinProg lp;

    explicit Rows(int64_t n) {
        lp.n = int(n);
        lp.f.assign(std::size_t(n), 0.0);
    }

    void add(const std::vector<std::pair<int64_t, double>> &terms, double rhs, bool equality) {
        std::vector<double> row(std::size_t(lp.n), 0.0);
        for (const auto &[index, value] : terms) {
            row[std::size_t(index)] += value;
        }
        auto &matrix = equality ? lp.Aeq : lp.Aineq;
        matrix.insert(matrix.end(), row.begin(), row.end());
        (equality ? lp.beq : lp.bineq).push_back(rhs);
    }

    /// |x(first + k)| <= x(bound + k) for a block of count variables.
    void absolute(int64_t first, int64_t bound, int64_t count) {
        for (int64_t k = 0; k < count; ++k) {
            add({{first + k, 1.0}, {bound + k, -1.0}}, 0.0, false);
            add({{first + k, -1.0}, {bound + k, -1.0}}, 0.0, false);
        }
    }

    std::optional<std::vector<double>> solve() const {
        const LinProgResult r = linprog(linprog_scale_rows(lp), false);
        if (r.status != LinProgResult::Status::optimal) {
            return std::nullopt;
        }
        return r.x;
    }
};

/// The factors s >= 0 with Gx diag(s) inside Gy that maximize sum |Gx_i| s_i; nothing if none.
std::optional<std::vector<double>> aux_scales(const Matrix &Gx, const Matrix &Gy) {
    const int64_t n = Gx.rows, nx = Gx.cols, ny = Gy.cols;
    // the variables s, T (ny, nx) and U >= |T|
    const int64_t T = nx, U = nx + ny * nx;
    Rows p(nx + 2 * ny * nx);
    // per generator of Gx: its length in the cost, s_i >= 0, and Gx_i s_i = Gy T_i
    for (int64_t i = 0; i < nx; ++i) {
        double length = 0;
        for (int64_t r = 0; r < n; ++r) {
            length += Gx(r, i) * Gx(r, i);
        }
        p.lp.f[std::size_t(i)] = -std::sqrt(length);
        p.add({{i, -1.0}}, 0.0, false);
        // the row r of Gx_i s_i = Gy T_i
        for (int64_t r = 0; r < n; ++r) {
            std::vector<std::pair<int64_t, double>> terms = {{i, Gx(r, i)}};
            for (int64_t j = 0; j < ny; ++j) {
                terms.emplace_back(T + j * nx + i, -Gy(r, j));
            }
            p.add(terms, 0.0, true);
        }
    }
    // U >= |T| with rows of sum at most 1
    p.absolute(T, U, ny * nx);
    for (int64_t j = 0; j < ny; ++j) {
        std::vector<std::pair<int64_t, double>> terms;
        terms.reserve(std::size_t(nx));
        for (int64_t i = 0; i < nx; ++i) {
            terms.emplace_back(U + j * nx + i, 1.0);
        }
        p.add(terms, 1.0, false);
    }
    // the factors, nonnegative up to the solver
    const std::optional<std::vector<double>> x = p.solve();
    if (!x) {
        return std::nullopt;
    }
    std::vector<double> s(x->begin(), x->begin() + std::ptrdiff_t(nx));
    for (double &v : s) {
        v = std::max(v, 0.0);
    }
    return s;
}


// Results -----------------------------------------------------------------------------------------

/// The zonotope of the center of Z and the nonzero columns of G.
Zonotope aux_zonotope(const Zonotope &Z, const Matrix &G) {
    std::vector<double> rows;
    int64_t kept = 0;
    for (int64_t j = 0; j < G.cols; ++j) {
        bool zero = true;
        for (int64_t i = 0; i < G.rows; ++i) {
            zero = zero && G(i, j) == 0.0;
        }
        if (zero) {
            continue;
        }
        for (int64_t i = 0; i < G.rows; ++i) {
            rows.push_back(G(i, j));
        }
        ++kept;
    }
    return Zonotope(Z.center(), Tensor::like(Z.generators(), rows, {kept, G.rows}));
}

/// The result of a program, proved inside Z while linear programs are checked.
Zonotope aux_proved(const Zonotope &R, const Zonotope &Z) {
    const Zonotope point(Z.center().zeros_like(), Z.generators().slice(0, 0, 0));
    return priv_proved_difference(R, point, Z);
}


// The box methods ---------------------------------------------------------------------------------

/// The generators of Z that stay and those that the box replaces, the latter also in the frame U of
/// their principal axes.
struct Split {
    Matrix kept, reduced, U;
};

Split aux_split(const Zonotope &Z, double order) {
    // how many generators stay
    const Matrix G = aux_columns(Z);
    const int64_t n = G.rows, m = G.cols;
    const double target = std::floor(order * double(n) - double(n));
    if (!(target >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "the order " + format_number(order) + " leaves no generator for the box");
    }
    // priority |g|_1 - |g|_inf: a generator far from an axis stays first
    const int64_t N = int64_t(target);
    std::vector<double> priority(std::size_t(m), 0.0);
    for (int64_t j = 0; j < m; ++j) {
        double sum = 0, largest = 0;
        for (int64_t i = 0; i < n; ++i) {
            sum += std::abs(G(i, j));
            largest = std::max(largest, std::abs(G(i, j)));
        }
        priority[std::size_t(j)] = sum - largest;
    }
    std::vector<int64_t> order_of(std::size_t(m), 0);
    std::iota(order_of.begin(), order_of.end(), int64_t{0});
    std::stable_sort(order_of.begin(), order_of.end(), [&](int64_t a, int64_t b) {
        return priority[std::size_t(a)] > priority[std::size_t(b)];
    });
    // the first N generators of that order stay
    Split out{aux_zero(n, N), aux_zero(n, m - N), aux_zero(n, n)};
    for (int64_t k = 0; k < m; ++k) {
        for (int64_t i = 0; i < n; ++i) {
            const double v = G(i, order_of[std::size_t(k)]);
            if (k < N) {
                out.kept(i, k) = v;
            } else {
                out.reduced(i, k - N) = v;
            }
        }
    }
    // the principal axes of the reduced generators and of their negatives
    const Tensor R = Tensor::like(Z.generators(), out.reduced.data, {n, m - N});
    out.U = {n, n, R.matmul(R.matrix_transpose()).eigh().second.data()};
    Matrix rotated = aux_zero(n, m - N);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < m - N; ++j) {
            for (int64_t k = 0; k < n; ++k) {
                rotated(i, j) += out.U(k, i) * out.reduced(k, j);
            }
        }
    }
    out.reduced = std::move(rotated);
    return out;
}

/// The kept generators and the box of radius gamma in the frame U.
Zonotope aux_with_box(const Zonotope &Z, const Split &s, const std::vector<double> &gamma) {
    const int64_t n = s.kept.rows, N = s.kept.cols;
    Matrix G = aux_zero(n, N + n);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            G(i, j) = s.kept(i, j);
        }
        for (int64_t j = 0; j < n; ++j) {
            G(i, N + j) = s.U(i, j) * gamma[std::size_t(j)];
        }
    }
    return aux_zonotope(Z, G);
}


// Sadraddini --------------------------------------------------------------------------------------

/// The maps T2 (mred, m) of G = Gred T2 + R for fixed Gred = G T1, with the rows of R smallest.
std::optional<Matrix> aux_fixed_generators(const Matrix &G, const Matrix &Gred) {
    const int64_t n = G.rows, m = G.cols, r = Gred.cols;
    // delta, T1 (m, r), U1, T2 (r, m), U2, R (n, m), V
    const int64_t T1 = 1, U1 = T1 + m * r, T2 = U1 + m * r, U2 = T2 + r * m, R = U2 + r * m,
                  V = R + n * m;
    Rows p(V + n * m);
    p.lp.f[0] = 1.0;
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < r; ++j) { // G T1 = Gred
            std::vector<std::pair<int64_t, double>> terms;
            terms.reserve(std::size_t(m));
            for (int64_t k = 0; k < m; ++k) {
                terms.emplace_back(T1 + k * r + j, G(i, k));
            }
            p.add(terms, Gred(i, j), true);
        }
        // the residual R of the generators under the map
        for (int64_t j = 0; j < m; ++j) { // Gred T2 + R = G
            std::vector<std::pair<int64_t, double>> terms = {{R + i * m + j, 1.0}};
            for (int64_t k = 0; k < r; ++k) {
                terms.emplace_back(T2 + k * m + j, Gred(i, k));
            }
            p.add(terms, G(i, j), true);
        }
    }
    // U1 >= |T1|, U2 >= |T2|, V >= |R|
    p.absolute(T1, U1, m * r);
    p.absolute(T2, U2, r * m);
    p.absolute(R, V, n * m);
    const auto rows = [&](int64_t first, int64_t count, int64_t width, bool by_delta) {
        for (int64_t i = 0; i < count; ++i) {
            std::vector<std::pair<int64_t, double>> terms;
            terms.reserve(std::size_t(width));
            for (int64_t j = 0; j < width; ++j) {
                terms.emplace_back(first + i * width + j, 1.0);
            }
            if (by_delta) {
                terms.emplace_back(0, -1.0);
            }
            p.add(terms, by_delta ? 0.0 : 1.0, false);
        }
    };
    // row sums: of U1 and U2 at most 1, of V at most delta
    rows(U1, m, r, false);
    rows(U2, r, m, false);
    rows(V, n, m, true);
    const std::optional<std::vector<double>> x = p.solve();
    if (!x) {
        return std::nullopt;
    }
    Matrix out = aux_zero(r, m);
    std::copy_n(x->begin() + std::ptrdiff_t(T2), std::size_t(r * m), out.data.begin());
    return out;
}


// The maps and the generators ---------------------------------------------------------------------

/// The generators Gred = G T1 (n, mred) for a fixed map T2, with the rows of G - Gred T2 smallest.
std::optional<Matrix> aux_fixed_map(const Matrix &G, const Matrix &T2) {
    const int64_t n = G.rows, m = G.cols, r = T2.rows;
    // delta, Gred (n, r), T1 (m, r), U1, R (n, m), V
    const int64_t H = 1, T1 = H + n * r, U1 = T1 + m * r, R = U1 + m * r, V = R + n * m;
    Rows p(V + n * m);
    p.lp.f[0] = 1.0;
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < r; ++j) { // Gred = G T1
            std::vector<std::pair<int64_t, double>> terms = {{H + i * r + j, 1.0}};
            for (int64_t k = 0; k < m; ++k) {
                terms.emplace_back(T1 + k * r + j, -G(i, k));
            }
            p.add(terms, 0.0, true);
        }
        // the residual R of the generators under the map
        for (int64_t j = 0; j < m; ++j) { // Gred T2 + R = G
            std::vector<std::pair<int64_t, double>> terms = {{R + i * m + j, 1.0}};
            for (int64_t k = 0; k < r; ++k) {
                terms.emplace_back(H + i * r + k, T2(k, j));
            }
            p.add(terms, G(i, j), true);
        }
    }
    // U1 >= |T1| and V >= |R|
    p.absolute(T1, U1, m * r);
    p.absolute(R, V, n * m);
    for (int64_t k = 0; k < m; ++k) {
        std::vector<std::pair<int64_t, double>> terms;
        terms.reserve(std::size_t(r));
        for (int64_t j = 0; j < r; ++j) {
            terms.emplace_back(U1 + k * r + j, 1.0);
        }
        p.add(terms, 1.0, false);
    }
    for (int64_t i = 0; i < n; ++i) {
        std::vector<std::pair<int64_t, double>> terms = {{0, -1.0}};
        for (int64_t j = 0; j < m; ++j) {
            terms.emplace_back(V + i * m + j, 1.0);
        }
        p.add(terms, 0.0, false);
    }
    const std::optional<std::vector<double>> x = p.solve();
    if (!x) {
        return std::nullopt;
    }
    Matrix out = aux_zero(n, r);
    std::copy_n(x->begin() + std::ptrdiff_t(H), std::size_t(n * r), out.data.begin());
    return out;
}

/// Gx diag(s), in place.
void aux_scale_columns(Matrix &G, const std::vector<double> &s) {
    for (int64_t i = 0; i < G.rows; ++i) {
        for (int64_t j = 0; j < G.cols; ++j) {
            G(i, j) *= s[std::size_t(j)];
        }
    }
}

/// The number of generators of the result, at least one.
int64_t aux_target(const Zonotope &Z, double order) {
    const double target = std::floor(order * double(Z.dim()));
    if (!(target >= 1)) {
        CORA_FAIL(Error::wrong_value, "the order " + format_number(order) + " leaves no generator");
    }
    return int64_t(target);
}


// The methods -------------------------------------------------------------------------------------

/// The scaled outer reduction, proved inside.
Zonotope aux_by_scale(const Zonotope &Z, double order) {
    // 1. the outer reduction with the largest scaling of its generators inside
    Matrix G = aux_columns(Z.reduce("constOpt", order));
    const std::optional<std::vector<double>> s = aux_scales(G, aux_columns(Z));
    if (!s) {
        return aux_zonotope(Z, aux_zero(Z.dim(), 0));
    }
    aux_scale_columns(G, *s);
    // 2. proved inside
    return aux_proved(aux_zonotope(Z, G), Z);
}

/// The kept generators and the largest box inside the others.
Zonotope aux_by_box_lp(const Zonotope &Z, double order) {
    // 1. the generators that stay and the others in the frame of their axes
    const Split split = aux_split(Z, order);
    Matrix identity = aux_zero(Z.dim(), Z.dim());
    for (int64_t i = 0; i < Z.dim(); ++i) {
        identity(i, i) = 1.0;
    }
    // 2. the largest box inside the others; without one, the kept generators alone
    const std::optional<std::vector<double>> gamma = aux_scales(identity, split.reduced);
    const std::vector<double> none(std::size_t(Z.dim()), 0.0);
    return aux_proved(aux_with_box(Z, split, gamma ? *gamma : none), Z);
}

/// The kept generators and the box of largest volume.
Zonotope aux_by_box_cone(const Zonotope &Z, double order) {
    // 1. the generators that stay and the others in the frame of their axes
    const Split split = aux_split(Z, order);
    const int64_t n = Z.dim(), m = split.reduced.cols;
    // 2. max sum log gamma with diag(gamma) = Gr T and rows of |T| of sum at most 1
    const int64_t T = n, U = n + m * n, count = n + 2 * m * n;
    Rows p(count);
    p.absolute(T, U, m * n);
    for (int64_t j = 0; j < m; ++j) {
        std::vector<std::pair<int64_t, double>> terms;
        terms.reserve(std::size_t(n));
        for (int64_t i = 0; i < n; ++i) {
            terms.emplace_back(U + j * n + i, 1.0);
        }
        p.add(terms, 1.0, false);
    }
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t i = 0; i < n; ++i) {
            std::vector<std::pair<int64_t, double>> terms;
            if (r == i) {
                terms.emplace_back(i, 1.0);
            }
            for (int64_t j = 0; j < m; ++j) {
                terms.emplace_back(T + j * n + i, -split.reduced(r, j));
            }
            p.add(terms, 0.0, true);
        }
    }
    // one block log gamma_i per axis, the rows above as the linear constraints
    const Tensor &like = Z.generators();
    SemidefProg program;
    program.n = count;
    for (int64_t i = 0; i < n; ++i) {
        std::vector<double> F(std::size_t(count + 1), 0.0);
        F[std::size_t(i + 1)] = 1.0;
        program.blocks.push_back({Tensor::like(like, F, {count + 1, 1, 1}), 1.0});
    }
    const auto rows = [](const std::vector<double> &b) { return int64_t(b.size()); };
    program.Aineq = Tensor::like(like, p.lp.Aineq, {rows(p.lp.bineq), count});
    program.bineq = Tensor::like(like, p.lp.bineq, {rows(p.lp.bineq)});
    program.Aeq = Tensor::like(like, p.lp.Aeq, {rows(p.lp.beq), count});
    program.beq = Tensor::like(like, p.lp.beq, {rows(p.lp.beq)});
    const SemidefProgResult r = semidefprog(program);
    // 3. no box of positive volume: the kept generators alone
    std::vector<double> gamma(std::size_t(n), 0.0);
    if (r.status == SemidefProgResult::Status::optimal) {
        for (int64_t i = 0; i < n; ++i) {
            gamma[std::size_t(i)] = std::max(r.x[std::size_t(i)], 0.0);
        }
    }
    return aux_proved(aux_with_box(Z, split, gamma), Z);
}

/// The kept generators and the shrunk enclosing box.
Zonotope aux_by_box_wetzlinger(const Zonotope &Z, double order) {
    // 1. the generators that stay and the others in the frame of their axes
    const Split split = aux_split(Z, order);
    const int64_t n = Z.dim();
    // 2. the radius of the enclosing box less twice the entries below the largest of their column
    std::vector<double> radius(std::size_t(n), 0.0), rest(std::size_t(n), 0.0);
    for (int64_t j = 0; j < split.reduced.cols; ++j) {
        int64_t top = 0;
        for (int64_t i = 1; i < n; ++i) {
            top = std::abs(split.reduced(i, j)) > std::abs(split.reduced(top, j)) ? i : top;
        }
        for (int64_t i = 0; i < n; ++i) {
            radius[std::size_t(i)] += std::abs(split.reduced(i, j));
            rest[std::size_t(i)] += i == top ? 0.0 : std::abs(split.reduced(i, j));
        }
    }
    std::vector<double> gamma(std::size_t(n), 0.0);
    bool positive = true;
    for (int64_t i = 0; i < n; ++i) {
        gamma[std::size_t(i)] = radius[std::size_t(i)] - 2.0 * rest[std::size_t(i)];
        positive = positive && gamma[std::size_t(i)] > 0;
    }
    if (!positive) {
        gamma.assign(std::size_t(n), 0.0);
    }
    return aux_with_box(Z, split, gamma);
}

/// One generator per cluster of directions.
Zonotope aux_by_cluster(const Zonotope &Z, double order) {
    // 1. the directions, each with its first nonzero entry 1
    const Matrix G = aux_columns(Z);
    const int64_t n = G.rows, m = G.cols, k = aux_target(Z, order);
    std::vector<double> points(std::size_t(m * n), 0.0), sign(std::size_t(m), 1.0);
    for (int64_t j = 0; j < m; ++j) {
        double first = 0;
        for (int64_t i = 0; i < n && first == 0; ++i) {
            first = G(i, j);
        }
        sign[std::size_t(j)] = first < 0 ? -1.0 : 1.0;
        for (int64_t i = 0; i < n; ++i) {
            points[std::size_t(j * n + i)] = G(i, j) / first;
        }
    }
    // 2. one generator per cluster: the signed sum of its members
    KMeansOptions options;
    options.distance = "cosine";
    const KMeans c = kmeans(Tensor::like(Z.generators(), points, {m, n}), std::min(k, m), options);
    Matrix out = aux_zero(n, k);
    for (int64_t j = 0; j < m; ++j) {
        for (int64_t i = 0; i < n; ++i) {
            out(i, c.labels[std::size_t(j)]) += sign[std::size_t(j)] * G(i, j);
        }
    }
    return aux_zonotope(Z, out);
}

/// The generators and maps in turn, proved inside.
Zonotope aux_by_sadraddini(const Zonotope &Z, double order) {
    // 1. random generators, scaled to lie inside
    const Matrix G = aux_columns(Z);
    const int64_t n = G.rows, r = aux_target(Z, order);
    Rng rng(kSeed);
    Matrix Gred = aux_zero(n, r);
    Gred.data = rng.uniform(Gred.data.size(), -1.0, 1.0);
    const std::optional<std::vector<double>> s = aux_scales(Gred, G);
    if (!s) {
        return aux_zonotope(Z, aux_zero(n, 0));
    }
    aux_scale_columns(Gred, *s);
    // 2. the maps and the generators in turn; a failed program keeps the last generators
    for (int iteration = 0; iteration < 10; ++iteration) {
        const std::optional<Matrix> T = aux_fixed_generators(G, Gred);
        if (!T) {
            break;
        }
        std::optional<Matrix> next = aux_fixed_map(G, *T);
        if (!next) {
            break;
        }
        Gred = std::move(*next);
    }
    // 3. proved inside
    return aux_proved(aux_zonotope(Z, Gred), Z);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope priv_under_scale(const Zonotope &Z, double order) {
    // 1. the scaled outer reduction, proved inside
    return aux_by_scale(Z, order);
}

Zonotope priv_under_box_lp(const Zonotope &Z, double order) {
    // 1. the kept generators and the largest box inside the others
    return aux_by_box_lp(Z, order);
}

Zonotope priv_under_box_cone(const Zonotope &Z, double order) {
    // 1. the kept generators and the box of largest volume
    return aux_by_box_cone(Z, order);
}

Zonotope priv_under_box_wetzlinger(const Zonotope &Z, double order) {
    // 1. the kept generators and the shrunk enclosing box
    return aux_by_box_wetzlinger(Z, order);
}

Zonotope priv_under_cluster(const Zonotope &Z, double order) {
    // 1. one generator per cluster of directions
    return aux_by_cluster(Z, order);
}

Zonotope priv_under_sadraddini(const Zonotope &Z, double order) {
    // 1. the generators and maps in turn, proved inside
    return aux_by_sadraddini(Z, order);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
