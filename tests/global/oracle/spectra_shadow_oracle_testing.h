// spectra_shadow_oracle_testing - spectrahedral shadows for the oracle tests of their programs
//
// The shadow and the linear rows of its inequality as the oracle reads them, a question about them,
// and shadows whose inequality is linear rows alone.
//
// See also: test_lean_spectra_shadow_bounds, test_lean_spectra_shadow_verdicts

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/exact_rational.h"
#include "oracle_testing.h"
#include "sets/spectra_shadow/private/priv_dual_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"
#include "verdict_testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace test::oracle {

/// The entry j along the first dimension of a stack of matrices.
inline cora::Tensor at_index(const cora::Tensor &A, int64_t j) {
    return A.slice(0, j, j + 1).squeeze(0);
}

/// The shadow as the oracle reads it.
inline cora::Json shadow_wire(const cora::sets::SpectraShadow &S) {
    cora::Json A = cora::Json::array();
    for (int64_t j = 1; j <= S.num_generators(); ++j) {
        A.push(cora::lean::Wire(at_index(S.A(), j)).json);
    }
    return cora::Json::object()
        .set("A0", cora::lean::Wire(at_index(S.A(), 0)).json)
        .set("A", A)
        .set("c", cora::lean::Wire(S.c().reshape({S.dim(), 1})).json)
        .set("G", cora::lean::Wire(S.generators().matrix_transpose()).json);
}

/// The reply of an op for the shadow, its rows and further operands.
inline cora::lean::Reply ask_shadow(const std::string &op, const cora::sets::SpectraShadow &S,
                                    std::vector<std::pair<const char *, cora::Json>> more = {}) {
    more.emplace_back("S", shadow_wire(S));
    more.emplace_back("H", rows_of(cora::sets::priv_shadow_rows(S.A()).H));
    std::vector<cora::lean::Operand> all;
    all.reserve(more.size());
    for (const auto &[name, value] : more) {
        all.emplace_back(name, cora::lean::Wire(value, dtype()));
    }
    return cora::lean::ask(op.c_str(), all);
}

/// The digits of an integer of any size, in hexadecimal.
inline std::string hexadecimal(const cora::ExactInt &v) {
    // the least significant digit first, at least one
    std::string digits;
    for (int64_t i = 0; i == 0 || i < v.bit_length(); i += 4) {
        std::size_t digit = 0;
        for (int64_t b = 0; b < 4; ++b) {
            digit += v.bit(i + b) ? std::size_t(1) << b : 0;
        }
        digits.push_back("0123456789abcdef"[digit]);
    }
    if (v.negative()) {
        digits.push_back('-');
    }
    return {digits.rbegin(), digits.rend()};
}

/// Matrices over the rationals as the oracle reads them, row by row: "p/q"; null for none.
inline cora::Json duals_wire(const std::vector<std::optional<cora::sets::ShadowDual>> &Ys) {
    cora::Json out = cora::Json::array();
    for (const std::optional<cora::sets::ShadowDual> &Y : Ys) {
        if (!Y) {
            out.push(cora::Json());
            continue;
        }
        cora::Json rows = cora::Json::array();
        for (const auto &row : *Y) {
            cora::Json entries = cora::Json::array();
            for (const cora::ExactRational &q : row) {
                std::string fraction = hexadecimal(q.num());
                fraction.push_back('/');
                fraction.append(hexadecimal(q.den()));
                entries.push(cora::Json(fraction));
            }
            rows.push(entries);
        }
        out.push(rows);
    }
    return out;
}

/// The matrices that prove the bounds of S in the directions d, or that it is empty; none for a
/// shadow of linear rows, which proves them by its rows.
inline cora::Json duals_of(const cora::sets::SpectraShadow &S,
                           const std::vector<std::vector<double>> &directions) {
    std::vector<std::optional<cora::sets::ShadowDual>> out;
    if (cora::sets::priv_shadow_rows(S.A()).linear) {
        return duals_wire(out);
    }
    const std::optional<cora::sets::ShadowDual> empty = cora::sets::priv_empty_dual(S.A());
    for (const std::vector<double> &d : directions) {
        out.push_back(empty ? empty : cora::sets::priv_support_dual(S, d));
    }
    return duals_wire(out);
}

/// The axes of S one after the other, each upward and downward.
inline std::vector<std::vector<double>> both_ways(int64_t n) {
    std::vector<std::vector<double>> out;
    for (std::size_t i = 0; i < 2 * std::size_t(n); ++i) {
        out.emplace_back(std::size_t(n), 0.0);
        out.back()[i / 2] = i % 2 == 0 ? 1.0 : -1.0;
    }
    return out;
}

/// Shadows whose inequality keeps semidefinite blocks, by name.
inline std::vector<std::pair<std::string, cora::sets::SpectraShadow>> block_shadows(Random &rnd) {
    using cora::Tensor;
    const cora::sets::SpectraShadow disk(
        cora::sets::Ellipsoid(Tensor({1.0, 2.0}), Tensor::eye(2) * 4.0));
    const Tensor M = rnd.matrix(3, 3);
    const Tensor Q = M.matmul(M.matrix_transpose()) + Tensor::eye(3) * 0.1;
    const cora::sets::SpectraShadow box = rnd.box(2).spectra_shadow();
    return {{"a disk", disk},
            {"an ellipsoid", cora::sets::SpectraShadow(cora::sets::Ellipsoid(
                                 rnd.point(3), (Q + Q.matrix_transpose()) * 0.5))},
            {"a capsule",
             cora::sets::SpectraShadow(cora::sets::Capsule(rnd.point(2), rnd.point(2), 0.5))},
            {"a disk plus a box", disk.plus(box)},
            {"a disk cut by a box",
             disk.intersect(
                 cora::sets::Interval(Tensor({0.0, 0.0}), Tensor({2.5, 3.0})).spectra_shadow())},
            {"the hull of a disk and a box", disk.convex_hull(box)},
            {"the image of a disk", disk.linear_map(rnd.matrix(3, 2))},
            {"a flat ellipse", cora::sets::SpectraShadow(cora::sets::Ellipsoid(
                                   Tensor({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 0.0}})))}};
}

/// A disk and one far from it: no point is in both.
inline cora::sets::SpectraShadow empty_blocks() {
    using cora::Tensor;
    const auto disk = [](double x) {
        return cora::sets::SpectraShadow(cora::sets::Ellipsoid(Tensor({x, 2.0}), Tensor::eye(2)));
    };
    return disk(1.0).intersect(disk(9.0));
}

/// Shadows of linear rows, by name.
inline std::vector<std::pair<std::string, cora::sets::SpectraShadow>> linear_shadows(Random &rnd) {
    return {{"a zonotope", rnd.zonotope(2, 4).spectra_shadow()},
            {"a zonotope in space", rnd.zonotope(3, 5).spectra_shadow()},
            {"a constrained zonotope", rnd.con_zonotope(2, 5, 1).spectra_shadow()},
            {"a box", rnd.box(3).spectra_shadow()},
            {"a sum", rnd.zonotope(2, 2).spectra_shadow().plus(rnd.box(2).spectra_shadow())},
            {"an image", rnd.zonotope(3, 3).spectra_shadow().linear_map(rnd.matrix(2, 3))},
            {"a flat set",
             cora::sets::SpectraShadow(cora::sets::Zonotope(rnd.point(2), rnd.matrix(1, 2)))}};
}

} // namespace test::oracle

// ---------------------------------------  END OF CODE  ---------------------------------------- //
