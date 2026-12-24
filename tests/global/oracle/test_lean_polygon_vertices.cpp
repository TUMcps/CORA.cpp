// test_lean_polygon_vertices - the vertices and the exact pieces of a polygon from CORALean
//
// The vertices the oracle returns are vertices of the pieces (the data is copied), and the polygon
// of the wire form comes back as the same polygon (nominal).

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// ORACLE: contSet/@polygon/vertices_.m
// ORACLE: contSet/@contSet/vertices.m
// ORACLE: contSet/@contSet/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polygon.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The vertices of m random pieces, the ith of 3 + i vertices about (i, -i), as (k, 2) row-major
/// data.
std::vector<std::vector<double>> aux_data(oracle::Random &rnd, int m) {
    std::vector<std::vector<double>> data;
    for (int i = 0; i < m; ++i) {
        const int64_t k = 3 + i;
        std::vector<double> x = rnd.matrix(k, 2).data();
        for (int64_t l = 0; l < k; ++l) {
            x[2 * l] += i, x[2 * l + 1] -= i;
        }
        data.push_back(x);
    }
    return data;
}

/// The polygon of the pieces of the given vertices.
Polygon aux_polygon(const std::vector<std::vector<double>> &data) {
    std::vector<Polytope> pieces;
    pieces.reserve(data.size());
    for (const std::vector<double> &x : data) {
        pieces.emplace_back(Tensor::from_data(x, {int64_t(x.size() / 2), 2}));
    }
    return Polygon(pieces);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // the vertices of the oracle are the given vertices of the pieces
    oracle::run("polygon.vertices", [](oracle::Random &rnd) {
        const std::vector<std::vector<double>> data = aux_data(rnd, 3);
        const Tensor V = lean::Polygon(aux_polygon(data)).vertices(); // (2, k)
        const int64_t k = V.size(-1);
        test::check(k >= 3, "polygon.vertices: at least three vertices");
        const std::vector<double> v = V.data();
        for (int64_t j = 0; j < k; ++j) {
            bool found = false;
            for (const std::vector<double> &x : data) {
                for (std::size_t l = 0; l + 1 < x.size(); l += 2) {
                    found = found || (x[l] == v[j] && x[l + 1] == v[k + j]);
                }
            }
            test::check(found, "polygon.vertices: a given vertex");
        }
    });
    // the pieces survive the wire form: the same vertices
    oracle::run("polygon.vertices", [](oracle::Random &rnd) {
        const Polygon A = aux_polygon(aux_data(rnd, 3));
        const Polygon B = lean::Polygon(A).nominal();
        test::check(B.pieces().size() == A.pieces().size(), "nominal: the number of pieces");
        for (std::size_t i = 0; i < A.pieces().size(); ++i) {
            test::check(test::close(B.pieces()[i].vertices(), A.pieces()[i].vertices(), 0),
                        "nominal: the vertices of a piece");
        }
    });
    return test::finish("lean polygon vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
