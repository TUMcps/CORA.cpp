// verdict_testing - the operands of the verdicts that CORALean proves from a certificate
//
// A polytope by its rows on the wire, {"n", "A", "b", "Ae", "be"}: the form the certified programs
// of CORALean read.
//
// Syntax:
//           Json P = test::oracle::rows_of(polytope);
//
// Inputs:
//           polytope - a halfspace polytope
//
// Outputs:
//           P - its rows
//
// See also: constructor_testing.h, polytope_programs.h

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "sets/polytope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace test::oracle {

/// The rows of a matrix.
inline cora::Json rows_of(const cora::Tensor &M) {
    std::vector<std::vector<double>> rows;
    rows.reserve(std::size_t(M.size(0)));
    for (int64_t i = 0; i < M.size(0); ++i) {
        rows.push_back(M.size(1) == 0 ? std::vector<double>{} : M.slice(0, i, i + 1).data());
    }
    return cora::lean::wire_rows(rows);
}

/// The rows of a halfspace form.
inline cora::Json rows_of(const cora::sets::HostH &H) {
    return cora::Json::object()
        .set("n", cora::Json(H.n))
        .set("A", cora::lean::wire_rows(H.A))
        .set("b", cora::lean::wire_scalars(H.b))
        .set("Ae", cora::lean::wire_rows(H.Ae))
        .set("be", cora::lean::wire_scalars(H.be));
}

/// The rows of a halfspace polytope.
inline cora::Json rows_of(const cora::sets::Polytope &P) {
    return rows_of(cora::sets::priv_host_h(P.constraints()));
}

/// The verdict `value` of the op for the operands of these names and the tolerance.
inline bool verdict(const std::string &op,
                    std::initializer_list<std::pair<const char *, cora::Json>> operands,
                    double tol) {
    std::vector<cora::lean::Operand> all;
    for (const auto &[name, value] : operands) {
        all.emplace_back(name, cora::lean::Wire(value, dtype()));
    }
    all.push_back(number("tol", tol));
    return cora::lean::ask(op.c_str(), all).get<bool>("value");
}

} // namespace test::oracle

// ---------------------------------------  END OF CODE  ---------------------------------------- //
