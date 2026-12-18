// test_zonotope_orth_vectors - Zonotope orth_vectors: orthonormal vectors beside the generators
//
// With m < n generators there are n - m vectors; they are unit vectors, orthogonal to each other
// and to every generator, also for dependent generators. With at least n generators there are none.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/orthVectors.m
// PROPERTY: contSet/@zonotope/orthVectors.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // by hand: the generator (1, 2, 0) and (0, 1, 1) leave the direction (2, -1, 1) / sqrt(6)
        const Zonotope Z(Tensor({0.0, 0.0, 0.0}), Tensor({{1.0, 2.0, 0.0}, {0.0, 1.0, 1.0}}));
        const Tensor V = Z.orth_vectors();
        check(V.shape()[0] == 1 && V.shape()[1] == 3, b + ": one vector");
        check(close(V.matmul(Z.generators().matrix_transpose()), Tensor::zeros({1, 2}), 1e-12),
              b + ": orthogonal to the generators");
        check(close(V.vector_norm(Tensor::Norm::two, -1), Tensor({1.0}), 1e-12),
              b + ": a unit vector");
        // random zonotopes of fewer generators than dimensions
        Rng rng(2026);
        for (const int64_t n : {3, 5, 8}) {
            const Zonotope Y = Zonotope::generate_random(rng, n, std::nullopt, n - 2);
            const Tensor U = Y.orth_vectors();
            check(U.shape()[0] == 2, b + ": n - m vectors");
            check(close(U.matmul(Y.generators().matrix_transpose()), Tensor::zeros({2, n - 2}),
                        1e-10),
                  b + ": orthogonal to the generators");
            check(close(U.matmul(U.matrix_transpose()), Tensor::eye(2), 1e-10),
                  b + ": orthonormal");
        }
        // as many generators as dimensions: none
        const Zonotope full(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
        check(full.orth_vectors().shape()[0] == 0, b + ": no vector");
    });
    ChecksScope off(false);
    check(Zonotope(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}})).orth_vectors().shape()[0] == 1,
          "orth_vectors: valid with the checks off");
    return test::finish("zonotope orth_vectors");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
