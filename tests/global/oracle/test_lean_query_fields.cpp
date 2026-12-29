// test_lean_query_fields - the stored fields of objects against CORALean
//
// copy of a spectrahedral shadow, get of a Markov chain, getCoef and getRem of Taylor models and
// isemptyobject of a polytope (`query.<name>`): the reply is the field of the object CORALean
// builds of the same raw data. Nothing is proven about these answers (kind `query`).

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@spectraShadow/copy.m [query]
// ORACLE: discrDynamics/@markovchain/get.m [query]
// ORACLE: contSet/@taylm/getCoef.m [query]
// ORACLE: contSet/@taylm/getRem.m [query]
// ORACLE: contSet/@polytope/isemptyobject.m [query]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/taylm/taylm.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;
using oracle::fields;
using oracle::wire;
using namespace cora::dynamics;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A copy of the shadow holds the raw fields.
void aux_copy(oracle::Random &rnd) {
    for (const int64_t m : {0, 2}) {
        const int64_t n = 3, k = 2;
        std::vector<Tensor> matrices;
        Json list = Json::array();
        for (int64_t i = 0; i <= m; ++i) {
            const Tensor M = rnd.matrix(k, k);
            matrices.push_back(M + M.matrix_transpose());
            if (i > 0) {
                list.push(wire(matrices.back()));
            }
        }
        // the shadow of the raw fields and a copy of it
        const Tensor c = rnd.point(n), G = rnd.matrix(n, m);
        const SpectraShadow S(Tensor::stack(matrices), c, G.matrix_transpose());
        // NOLINTNEXTLINE(performance-unnecessary-copy-initialization): the copy is under test
        const SpectraShadow T = S;
        const lean::Reply reply = lean::ask(
            "query.copy",
            {fields("set",
                    {{"A0", wire(matrices[0])}, {"A", list}, {"c", wire(c)}, {"G", wire(G)}})});
        // every field of the copy
        oracle::same("copy: A0", T.A().slice(0, 0, 1).squeeze(0), reply, "A0");
        oracle::same("copy: c", T.c(), reply, "c");
        oracle::same("copy: G", T.generators(), reply, "G");
        const std::vector<lean::Tensor> theirs = reply.get<std::vector<lean::Tensor>>("A");
        test::check(T.A().size(0) == int64_t(theirs.size()) + 1, "copy: the number of matrices");
        for (std::size_t i = 0; i < theirs.size(); ++i) {
            const int64_t k_i = int64_t(i) + 1;
            oracle::check(T.A().slice(0, k_i, k_i + 1).squeeze(0), theirs[i]);
        }
    }
}

/// A column of the dividers or of the matrix of a chain.
Json aux_column_of(const std::vector<double> &d) {
    return wire(Tensor::from_data(d, {int64_t(d.size()), 1}));
}

/// get: the partition and the transitions of a chain of raw matrices.
void aux_get(oracle::Random &rnd) {
    for (const int64_t cells : {1, 3}) {
        const Partition field(Interval(Tensor({0.0}), Tensor({1.0})), {cells});
        const int64_t N = cells + 1;
        std::vector<SparseMatrix> T;
        Json dividers = Json::array(), matrices = Json::array();
        for (const std::vector<double> &d : field.dividers()) {
            dividers.push(aux_column_of(d));
        }
        // two inputs, about half of the shares 0
        for (int u = 0; u < 2; ++u) {
            std::vector<double> data(std::size_t(N * N));
            // the columns are probabilities: each sums to 1
            for (int64_t j = 0; j < N; ++j) {
                double sum = 0;
                for (int64_t i = 0; i < N; ++i) {
                    double &x = data[std::size_t(i * N + j)];
                    x = i == j ? rnd.uniform(0.1, 1.0) : std::max(0.0, rnd.uniform(-1.0, 1.0));
                    sum += x;
                }
                for (int64_t i = 0; i < N; ++i) {
                    data[std::size_t(i * N + j)] /= sum;
                }
            }
            const Tensor M = Tensor::from_data(data, {N, N});
            T.push_back(SparseMatrix::from_dense(M));
            matrices.push(wire(M));
        }
        // the chain of these matrices: its partition, then every column
        const MarkovChain chain(field, T, T);
        const lean::Reply reply =
            lean::ask("query.get", {{"dividers", lean::Wire(dividers, oracle::dtype())},
                                    {"states", N},
                                    {"T", lean::Wire(matrices, oracle::dtype())}});
        const std::vector<lean::Tensor> mine = reply.get<std::vector<lean::Tensor>>("field");
        test::check(mine.size() == chain.field().dividers().size(), "get: the dimensions");
        for (std::size_t j = 0; j < mine.size(); ++j) {
            test::check(mine[j].gather().data() == chain.field().dividers()[j], "get: field");
        }
        // the transitions of both inputs, dense
        const std::vector<lean::Reply> theirs = reply.list("T");
        for (int64_t u = 0; u < 2; ++u) {
            std::vector<double> dense(std::size_t(N * N), 0.0);
            const std::vector<lean::Reply> columns = theirs[std::size_t(u)].list("columns");
            for (std::size_t j = 0; j < columns.size(); ++j) {
                const auto rows = columns[j].get<std::vector<int64_t>>("states");
                const auto values = columns[j].get<std::vector<std::string>>("values");
                for (std::size_t k = 0; k < rows.size(); ++k) {
                    dense[std::size_t(rows[k] * N) + j] = lean::Tensor::decode(values[k]);
                }
            }
            test::check(chain.T(u).dense().data() == dense, "get: T");
        }
    }
}

/// getCoef and getRem of the models of a box and of their powers, whose remainders are not 0.
void aux_taylm(oracle::Random &rnd) {
    for (const int order : {1, 3}) {
        for (const int64_t power : {1, 3}) {
            const Interval I = rnd.box(2);
            std::vector<Taylm> T = Taylm::from_interval(I, order);
            for (Taylm &t : T) {
                const Taylm x = t;
                for (int64_t k = 1; k < power; ++k) {
                    t = t.times(x);
                }
            }
            // CORALean builds the same models of the box
            const lean::Operand box{"I", lean::Interval(I)};
            const lean::Operand degree{"maxOrder", int64_t(order)}, times{"power", power};
            const lean::Reply coef = lean::ask("query.getCoef", {box, degree, times});
            const lean::Reply rem = lean::ask("query.getRem", {box, degree, times});
            const std::vector<lean::Reply> coefs = coef.list("T"), rems = rem.list("T");
            test::check(coefs.size() == T.size() && rems.size() == T.size(), "taylm: the models");
            for (std::size_t i = 0; i < T.size() && i < coefs.size(); ++i) {
                // one term per monomial, as CORA.cpp holds them
                std::map<Taylm::Monomial, double> terms;
                for (const lean::Reply &term : coefs[i].list("terms")) {
                    Taylm::Monomial exponents;
                    for (const int64_t k : term.get<std::vector<int64_t>>("e")) {
                        exponents.push_back(static_cast<int>(k));
                    }
                    const double c = lean::Tensor::decode(term.get<std::string>("c"));
                    // CORA.cpp holds no term of the coefficient 0, and one term per monomial
                    if (c != 0.0) {
                        terms[exponents] += c;
                    }
                }
                test::check(terms == T[i].get_coef(), "getCoef");
                const lean::Reply r = rems[i].member("rem");
                test::check(T[i].remainder()[0] == lean::Tensor::decode(r.get<std::string>("inf")),
                            "getRem: lower");
                test::check(T[i].remainder()[1] == lean::Tensor::decode(r.get<std::string>("sup")),
                            "getRem: upper");
            }
        }
    }
}

/// isemptyobject: no constraint and no vertex, in either form.
void aux_empty_object(oracle::Random &rnd) {
    for (const int64_t n : {1, 3}) {
        for (const int64_t rows : {0, 2}) {
            for (const int64_t equalities : {0, 1}) {
                const Tensor A = rnd.matrix(rows, n), b = rnd.matrix(rows, 1).squeeze(-1);
                const Tensor Ae = rnd.matrix(equalities, n);
                const Tensor be = rnd.matrix(equalities, 1).squeeze(-1);
                const lean::Reply reply = lean::ask(
                    "query.isemptyobject",
                    {fields("set",
                            {{"A", wire(A)}, {"b", wire(b)}, {"Ae", wire(Ae)}, {"be", wire(be)}})});
                test::check(Polytope(A, b, Ae, be).is_empty_object() == reply.get<bool>("value"),
                            "polytope: isemptyobject of constraints");
            }
            const Tensor V = rnd.matrix(n, rows);
            const lean::Reply reply =
                lean::ask("query.isemptyobject", {fields("set", {{"V", wire(V)}})});
            test::check(Polytope(V.matrix_transpose()).is_empty_object() ==
                            reply.get<bool>("value"),
                        "polytope: isemptyobject of vertices");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("query.copy")) {
        return test::finish("lean query fields");
    }
    oracle::run("query.copy", aux_copy);
    oracle::run("query.get", aux_get);
    oracle::run("query.getCoef", aux_taylm);
    oracle::run("query.isemptyobject", aux_empty_object);
    return test::finish("lean query fields");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
