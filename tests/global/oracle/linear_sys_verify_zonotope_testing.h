// linear_sys_verify_zonotope_testing - a problem of the zonotope verification, both ways
//
// A problem as CORA.cpp's pass, verify and the oracle take it, the pass on a grid compared with the
// oracle's bit for bit, and the rotation the cases are built on.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_reach_adaptive_sound.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
#include "oracle_testing.h"
#include "spec_testing.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace test::zonotope_verify {

/// A problem: x' = A x + B u, y = C x, R0, U, and the specifications as rows.
struct Problem {
    cora::Tensor A, B, C;
    cora::sets::Zonotope R0, U;
    std::vector<cora::dynamics::VerifySpecSet> specs;
};

/// The host system of the sound pass.
inline cora::dynamics::VerifyZonoSystem aux_system(const Problem &P) {
    cora::dynamics::VerifyZonoSystem S;
    S.A = P.A;
    S.n = P.A.shape()[0];
    S.x0 = P.R0.center().data();
    S.m = P.R0.nr_generators();
    S.G0 = P.R0.generators().matrix_transpose().data();
    // the input and the outputs
    S.k = P.B.shape()[1];
    S.B = P.B.data();
    S.uc = P.U.center().data();
    S.p = P.U.nr_generators();
    S.GU = P.U.generators().matrix_transpose().data();
    S.q = P.C.shape()[0];
    S.C = P.C.data();
    return S;
}

/// The oracle's system and the operands of a request.
struct Lean {
    cora::lean::LinearSys sys;
    cora::Tensor x0, G0, uc, GU;
    std::vector<cora::lean::VerifyZonotopeSpec> specs;
};
inline Lean aux_lean(const Problem &P) {
    const cora::dynamics::VerifyZonoSystem S = aux_system(P);
    Lean L{cora::lean::LinearSys(P.A, P.B, P.C),      cora::Tensor::from_data(S.x0, {S.n, 1}),
           cora::Tensor::from_data(S.G0, {S.n, S.m}), cora::Tensor::from_data(S.uc, {S.k, 1}),
           cora::Tensor::from_data(S.GU, {S.k, S.p}), {}};
    // the specifications as row matrices
    for (const cora::dynamics::VerifySpecSet &spec : P.specs) {
        std::vector<double> a;
        for (const std::vector<double> &row : spec.a) {
            a.insert(a.end(), row.begin(), row.end());
        }
        const auto r = int64_t(spec.b.size());
        L.specs.push_back({spec.safe, cora::Tensor::from_data(a, {r, S.q}),
                           cora::Tensor::from_data(spec.b, {r, 1})});
    }
    return L;
}

inline std::vector<cora::lean::VerifyZonotopeGridStep>
aux_lean_grid(const std::vector<cora::dynamics::VerifyGridStep> &grid) {
    std::vector<cora::lean::VerifyZonotopeGridStep> out;
    out.reserve(grid.size());
    for (const cora::dynamics::VerifyGridStep &g : grid) {
        out.push_back({g.dt, g.full, g.budget});
    }
    return out;
}

/// The pass on the grid, CORA.cpp's against the oracle's, step by step.
/// The oracle's form of a weight (none if P is empty).
inline std::optional<cora::lean::VerifyWeight> aux_weight(const cora::dynamics::LyapunovWeight &w,
                                                          int64_t n) {
    if (w.P.empty()) {
        return std::nullopt;
    }
    return cora::lean::VerifyWeight{cora::Tensor::from_data(w.P, {n, n}),
                                    cora::Tensor::from_data(w.L, {n, n}), w.a, w.growth};
}

/// The oracle's flags of a pass: one vector per step, empty where the step is only propagated.
using Flags = std::vector<std::vector<bool>>;

/// The pass on the grid with one curvature, CORA.cpp's against the oracle's, step by step (in the
/// weight if given); returns the oracle's flags.
inline Flags aux_pass_with(const std::string &name, const Problem &P,
                           const std::vector<cora::dynamics::VerifyGridStep> &grid,
                           const cora::dynamics::LyapunovWeight &weight, bool speed) {
    cora::dynamics::VerifyZonotopePass pass(aux_system(P),
                                            speed ? cora::dynamics::alg::Curvature::speed
                                                  : cora::dynamics::alg::Curvature::matrix);
    if (!weight.P.empty()) {
        pass.set_weight(weight);
    }
    const auto mine = pass.run(P.specs, grid);
    // the oracle on the same grid
    const Lean L = aux_lean(P);
    const auto theirs =
        L.sys.verify_zonotope_pass(L.x0, L.G0, L.uc, L.GU, L.specs, aux_lean_grid(grid),
                                   aux_weight(weight, P.A.shape()[0]), speed);
    test::check(mine.has_value() == theirs.has_value(), name + ": computed by both or neither");
    if (!mine || !theirs) {
        return {};
    }
    test::check(mine->size() == theirs->size(), name + ": the same steps");
    // each full step: its output set, bit for bit, and its flags
    for (std::size_t j = 0; j < mine->size() && j < theirs->size(); ++j) {
        const std::string at = name + " step " + std::to_string(j);
        const auto &a = (*mine)[j];
        const auto &b = (*theirs)[j];
        test::check(a.has_value() == b.has_value(), at + ": full in both or neither");
        if (!a || !b) {
            continue;
        }
        // the output set bit for bit, then the flags
        const auto q = int64_t(a->Y.c.size());
        test::oracle::check(at + " c", cora::Tensor::from_data(a->Y.c, {q, 1}), b->c);
        test::oracle::check(at + " r", cora::Tensor::from_data(a->Y.r, {q, 1}), b->r);
        test::check(a->Y.G.size() == b->G.size(), at + ": the same generators");
        for (std::size_t g = 0; g < a->Y.G.size() && g < b->G.size(); ++g) {
            test::oracle::check(at + " G" + std::to_string(g),
                                cora::Tensor::from_data(a->Y.G[g], {q, 1}), b->G[g]);
        }
        // its flag per specification
        test::check(a->flags.size() == b->flags.size(), at + ": a flag per specification");
        for (std::size_t s = 0; s < a->flags.size() && s < b->flags.size(); ++s) {
            test::oracle::check(at + " flag " + std::to_string(s), bool(a->flags[s]),
                                bool(b->flags[s]));
        }
    }
    Flags flags;
    flags.reserve(theirs->size());
    for (const auto &step : *theirs) {
        flags.emplace_back();
        if (step) {
            flags.back().assign(step->flags.begin(), step->flags.end());
        }
    }
    return flags;
}


/// A box about c of radius r in every coordinate.
inline cora::sets::Zonotope aux_box(const std::vector<double> &c, double r) {
    const auto n = int64_t(c.size());
    std::vector<double> G(std::size_t(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        G[std::size_t(i * n + i)] = r;
    }
    return {cora::Tensor::from_data(c, {n}), cora::Tensor::from_data(G, {n, n})};
}

/// The rows of the box [lo, hi] of the outputs (an unsafe set) or of one halfspace a'y <= b.
inline cora::dynamics::VerifySpecSet aux_unsafe_box(const std::vector<double> &lo,
                                                    const std::vector<double> &hi) {
    cora::dynamics::VerifySpecSet S;
    S.safe = false;
    for (std::size_t i = 0; i < lo.size(); ++i) {
        std::vector<double> e(lo.size(), 0.0);
        e[i] = 1.0;
        S.a.push_back(e);
        S.b.push_back(hi[i]);
        e[i] = -1.0;
        S.a.push_back(e);
        S.b.push_back(-lo[i]);
    }
    return S;
}

/// A damped rotation of two states pushed by one input (RAND01's form), y = x.
inline Problem aux_rotation(const std::vector<cora::dynamics::VerifySpecSet> &specs) {
    return {cora::Tensor({{-0.5, 2.0}, {-2.0, -0.5}}),
            cora::Tensor({{1.0}, {0.5}}),
            cora::Tensor({{1.0, 0.0}, {0.0, 1.0}}),
            aux_box({1.0, 0.0}, 0.1),
            cora::sets::Zonotope(cora::Tensor::from_data({0.2}, {1}),
                                 cora::Tensor::from_data({0.1}, {1, 1})),
            specs};
}

} // namespace test::zonotope_verify

// ---------------------------------------  END OF CODE  ---------------------------------------- //
