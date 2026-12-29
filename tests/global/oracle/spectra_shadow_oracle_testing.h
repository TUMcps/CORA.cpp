// spectra_shadow_oracle_testing - spectrahedral shadows for the oracle tests of their programs
//
// The shadow and the linear rows of its inequality as the oracle reads them, a question about them,
// and shadows whose inequality is linear rows alone.
//
// See also: test_lean_spectra_shadow_bounds, test_lean_spectra_shadow_verdicts

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "sets/spectra_shadow/private/priv_program.h"
#include "verdict_testing.h"

#include <cstdint>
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
