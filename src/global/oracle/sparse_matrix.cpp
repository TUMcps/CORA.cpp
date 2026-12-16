// sparse_matrix - CORALean's sparse matrix (`sparseMatrix.ops` of the oracle)
//
// See also: lean/sparse_matrix.h, lean/request.h

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/sparse_matrix.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A list of integers on the wire.
Json aux_integers(const std::vector<int64_t> &values) {
    Json list = Json::array();
    for (const int64_t k : values) {
        list.push(Json(k));
    }
    return list;
}

/// A list of integers of the reply.
std::vector<int64_t> aux_read_integers(const Json &list) {
    std::vector<int64_t> values;
    values.reserve(list.size());
    for (std::size_t k = 0; k < list.size(); ++k) {
        values.push_back(list[k].integer());
    }
    return values;
}

/// A matrix of the reply.
CompressedRows aux_matrix(const Json &j) {
    return {aux_read_integers(j.at("rowStart")), aux_read_integers(j.at("columns")),
            read_scalars(j.at("values"))};
}

} // namespace


// ===========================================  MAIN  =========================================== //

SparseMatrixAnswer sparse_matrix_ops(int64_t rows, int64_t cols, const std::vector<int64_t> &i,
                                     const std::vector<int64_t> &j, const std::vector<double> &v,
                                     const std::vector<double> &x, const std::vector<double> &u) {
    // 1. the request
    const Reply r = ask("sparseMatrix.ops", {{"rows", rows},
                                             {"cols", cols},
                                             {"i", Wire(aux_integers(i), "")},
                                             {"j", Wire(aux_integers(j), "")},
                                             {"v", Wire(wire_scalars(v), "")},
                                             {"x", Wire(wire_scalars(x), "")},
                                             {"u", Wire(wire_scalars(u), "")}});
    // 2. the answers
    SparseMatrixAnswer out;
    out.matrix = aux_matrix(r.get<Json>("matrix"));
    out.transpose = aux_matrix(r.get<Json>("transpose"));
    out.dense = read_scalars(r.get<Json>("dense"));
    out.matvec = read_scalars(r.get<Json>("matvec"));
    out.matvec_down = read_scalars(r.get<Json>("matvecDown"));
    if (rows == cols && int64_t(u.size()) == rows) {
        out.augmented = aux_matrix(r.get<Json>("augmented"));
    }
    if (rows == cols) {
        out.quad_bound_up = read_scalar(r.get<Json>("quadBoundUp"));
    }
    return out;
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
