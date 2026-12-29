// test_lean_query_matrices - the sizes of the matrix sets against CORALean
//
// dim, size, isempty, numgens and numverts of matrix zonotopes, matrix polytopes and interval
// matrices (`query.<name>`): CORALean reads the shape and the number of the matrices off the object
// it parses from the raw ones. isempty is CORA's: a dimension is 0. Nothing is proven about these
// answers (kind `query`).

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: matrixSet/@matZonotope/dim.m [query]
// ORACLE: matrixSet/@matZonotope/size.m [query]
// ORACLE: matrixSet/@matZonotope/numgens.m [query]
// ORACLE: matrixSet/@matZonotope/isempty.m [query]
// ORACLE: matrixSet/@matPolytope/dim.m [query]
// ORACLE: matrixSet/@matPolytope/size.m [query]
// ORACLE: matrixSet/@matPolytope/numverts.m [query]
// ORACLE: matrixSet/@intervalMatrix/dim.m [query]
// ORACLE: matrixSet/@intervalMatrix/size.m [query]
// ORACLE: matrixSet/@intervalMatrix/isempty.m [query]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;
using oracle::fields;
using oracle::wire;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The list of the raw matrices.
Json aux_list(const std::vector<Tensor> &matrices) {
    Json out = Json::array();
    for (const Tensor &M : matrices) {
        out.push(wire(M));
    }
    return out;
}

/// The stack of `count` random matrices (r, c).
std::vector<Tensor> aux_random(oracle::Random &rnd, int64_t count, int64_t r, int64_t c) {
    std::vector<Tensor> out;
    out.reserve(std::size_t(count));
    for (int64_t k = 0; k < count; ++k) {
        out.push_back(rnd.matrix(r, c));
    }
    return out;
}

/// The reply of `query.<name>` for the object of the class.
lean::Reply aux_ask(const char *op, const char *cls, const lean::Operand &set) {
    return lean::ask(op, {{"class", cls}, set});
}

/// dim and size of a matrix zonotope, the number of generators and whether a dimension is 0.
void aux_mat_zonotope(oracle::Random &rnd, int64_t r, int64_t c, int64_t h) {
    const std::vector<Tensor> G = aux_random(rnd, h, r, c);
    const Tensor C = rnd.matrix(r, c);
    const Zonotope Z = Zonotope::matrix(C, h == 0 ? Tensor::zeros({0, r, c}) : Tensor::stack(G));
    const lean::Operand set = fields("set", {{"c", wire(C)}, {"G", aux_list(G)}});
    const std::vector<int64_t> dim{Z.dim(1), Z.dim(2)};
    test::check(dim == aux_ask("query.dim", "matZonotope", set).get<std::vector<int64_t>>("value"),
                "matZonotope: dim");
    test::check(std::vector<int64_t>{Z.dim(1), Z.dim(2), Z.nr_generators()} ==
                    aux_ask("query.size", "matZonotope", set).get<std::vector<int64_t>>("value"),
                "matZonotope: size");
    test::check((Z.dim(1) == 0 || Z.dim(2) == 0) ==
                    aux_ask("query.isempty", "matZonotope", set).get<bool>("value"),
                "matZonotope: isempty");
    test::check(Z.nr_generators() == lean::ask("query.numgens", {set}).get<int64_t>("value"),
                "matZonotope: numgens");
}

/// dim, size and the number of vertices of a matrix polytope.
void aux_mat_polytope(oracle::Random &rnd, int64_t r, int64_t c, int64_t p) {
    const std::vector<Tensor> V = aux_random(rnd, p, r, c);
    const Polytope P = Polytope::matrix(p == 0 ? Tensor::zeros({0, r, c}) : Tensor::stack(V));
    const lean::Operand set = fields("set", {{"r", Json(r)}, {"c", Json(c)}, {"V", aux_list(V)}});
    test::check(std::vector<int64_t>{P.dim(1), P.dim(2)} ==
                    aux_ask("query.dim", "matPolytope", set).get<std::vector<int64_t>>("value"),
                "matPolytope: dim");
    const Shape shape = P.elem_shape();
    const int64_t count = P.vertex_matrices().size(0);
    test::check(std::vector<int64_t>{shape[0], shape[1], count} ==
                    aux_ask("query.size", "matPolytope", set).get<std::vector<int64_t>>("value"),
                "matPolytope: size");
    test::check(count == lean::ask("query.numverts", {set}).get<int64_t>("value"),
                "matPolytope: numverts");
}

/// dim and size of an interval matrix and whether a dimension is 0.
void aux_interval_matrix(oracle::Random &rnd, int64_t r, int64_t c) {
    const Tensor M = rnd.matrix(r, c);
    const Interval I = Interval::matrix(M, M + 1.0);
    const lean::Operand set = fields("set", {{"inf", wire(M)}, {"sup", wire(M + 1.0)}});
    test::check(std::vector<int64_t>{I.dim(1), I.dim(2)} ==
                    aux_ask("query.dim", "intervalMatrix", set).get<std::vector<int64_t>>("value"),
                "intervalMatrix: dim");
    test::check(I.elem_shape() ==
                    aux_ask("query.size", "intervalMatrix", set).get<std::vector<int64_t>>("value"),
                "intervalMatrix: size");
    test::check((I.dim(1) == 0 || I.dim(2) == 0) ==
                    aux_ask("query.isempty", "intervalMatrix", set).get<bool>("value"),
                "intervalMatrix: isempty");
}

/// Every small shape, without rows, columns or generators too.
void aux_sizes(oracle::Random &rnd) {
    for (const int64_t r : {0, 1, 2}) {
        for (const int64_t c : {0, 1, 4}) {
            aux_interval_matrix(rnd, r, c);
            for (const int64_t h : {0, 3}) {
                aux_mat_zonotope(rnd, r, c, h);
            }
            // a matrix polytope has rows and columns; without vertices too
            if (r > 0 && c > 0) {
                aux_mat_polytope(rnd, r, c, 0);
                aux_mat_polytope(rnd, r, c, 1 + c);
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("query.dim")) {
        return test::finish("lean query matrices");
    }
    oracle::run("query.dim", aux_sizes);
    return test::finish("lean query matrices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
