// test_lean_vertex_tensor - priv_vertex_tensor against the CORALean oracle's vertexTensor

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/contSet/vertex_tensor

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "sets/cont_set/private/priv_vertex_tensor.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using cora::Json;
using cora::Tensor;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The tensor of the members, `counts[i]` vertices of dimension n each, against the oracle's rows.
void aux_compare(oracle::Random &rnd, const std::vector<int> &counts, std::size_t n) {
    std::vector<std::vector<double>> members;
    Json lists = Json::array();
    for (const int count : counts) {
        std::vector<double> flat;
        Json vertices = Json::array();
        for (int k = 0; k < count; ++k) {
            std::vector<double> v(n);
            for (double &x : v) {
                x = rnd.uniform(-5.0, 5.0);
            }
            flat.insert(flat.end(), v.begin(), v.end());
            vertices.push(cora::lean::wire_scalars(v));
        }
        members.push_back(flat);
        lists.push(vertices);
    }
    // the tensor, and the oracle's rows of the same lists
    const Tensor like = Tensor::zeros({int64_t(counts.size()), int64_t(n)});
    const Tensor V = cora::sets::priv_vertex_tensor(members, like);
    Json request = Json::object();
    request.set("op", "global.vertexTensor")
        .set("dtype", cora::lean::dtype())
        .set("members", lists);
    const Json rows = cora::lean::call(request).at("rows");
    // the shape (members, p, n) and every entry, a null row NaN
    const std::size_t p = rows[0].size();
    test::check(V.shape() == std::vector<int64_t>({int64_t(counts.size()), int64_t(p), int64_t(n)}),
                "the shape");
    const std::vector<double> data = V.data();
    for (std::size_t i = 0; i < counts.size() && data.size() == counts.size() * p * n; ++i) {
        for (std::size_t k = 0; k < p; ++k) {
            const Json &row = rows[i][k];
            for (std::size_t j = 0; j < n; ++j) {
                const double mine = data[(i * p + k) * n + j];
                test::check(row.is_null() ? std::isnan(mine)
                                          : mine == cora::lean::read_scalar(row[j]),
                            "member " + std::to_string(i) + " row " + std::to_string(k));
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.vertexTensor", [](oracle::Random &rnd) {
        aux_compare(rnd, {4}, 2);
        aux_compare(rnd, {3, 5, 1}, 3);
        aux_compare(rnd, {0, 2, 6, 0}, 2);
        aux_compare(rnd, {0, 0}, 2);
    });
    return test::finish("lean vertex tensor");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
