// test_lean_replay_buffer_torch - the replay buffer against the CORALean oracle, bit for bit
//
// What add and store_visual keep, and the batch that sample reads at the indices it draws (drawn
// again here from a generator of the same seed), against neuralNetwork.bufferStore and
// bufferVisual.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: nn/rl/@buffer/buffer.m [constructor]
// ORACLE: nn/rl/@buffer/fillBuffer.m
// ORACLE: nn/rl/@buffer/getRandomBatch.m
// ORACLE: nn/rl/@buffer/storeVisualData.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "cora/nn/rl/replay_buffer.h"
#include "oracle_testing.h"
#include "testing.h"

#include <torch/torch.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn::rl;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Rows = std::vector<std::vector<double>>;

/// The entries of a tensor.
std::vector<double> aux_data(const torch::Tensor &t) {
    const torch::Tensor c = t.detach().contiguous().to(torch::kCPU, torch::kFloat64);
    const double *p = c.data_ptr<double>();
    return {p, p + c.numel()};
}

/// The rows (N, m) of a tensor, m = 1 for a vector.
Rows aux_rows(const torch::Tensor &t) {
    const std::vector<double> data = aux_data(t);
    const std::size_t N = std::size_t(t.size(0)), m = data.size() / N;
    Rows out;
    for (std::size_t i = 0; i < N; ++i) {
        out.emplace_back(data.begin() + std::ptrdiff_t(i * m),
                         data.begin() + std::ptrdiff_t(i * m + m));
    }
    return out;
}

/// The columns state, action, reward, next state and terminated side by side.
Rows aux_transitions(const torch::Tensor &s, const torch::Tensor &a, const torch::Tensor &r,
                     const torch::Tensor &n, const torch::Tensor &d) {
    Rows out = aux_rows(s);
    for (const torch::Tensor *t : {&a, &r, &n, &d}) {
        const Rows more = aux_rows(*t);
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i].insert(out[i].end(), more[i].begin(), more[i].end());
        }
    }
    return out;
}

/// The rows of a reply.
Rows aux_read(const Json &rows) {
    Rows out;
    for (const Json &row : rows.items) {
        out.push_back(lean::read_scalars(row));
    }
    return out;
}

/// A list of natural numbers.
template <class V>
Json aux_numbers(const V &values) {
    Json out = Json::array();
    for (const auto v : values) {
        out.push(Json(int64_t(v)));
    }
    return out;
}

void aux_store() {
    constexpr int64_t kCapacity = 5, kWidth = 7;
    constexpr uint64_t kSeed = 40001;
    torch::manual_seed(40002);
    const torch::TensorOptions options = torch::TensorOptions().dtype(torch::kFloat64);
    ReplayBuffer buffer(kCapacity, 2, 1, 0, options, kSeed);
    torch::Generator drawn = torch::make_generator<torch::CPUGeneratorImpl>(kSeed);
    Rows slots(std::size_t(kCapacity), std::vector<double>(std::size_t(kWidth), 0.0));
    int64_t position = 0, size = 0;
    test::check(buffer.size() == 0 && buffer.position() == 0 && buffer.capacity() == kCapacity,
                "buffer: a new one is empty");
    // fewer rows than the capacity, past its end, and more than it holds
    for (const int64_t N : {0, 3, 4, 7, 2, 5, 13, 1}) {
        ReplayTransition t;
        if (N > 0) {
            t.state = torch::randn({N, 2}, options);
            t.action = torch::randn({N, 1}, options);
            t.reward = torch::randn({N}, options);
            t.next_state = torch::randn({N, 2}, options);
            t.terminated = torch::randn({N}, options);
            buffer.add(t);
        }
        // the new rows, and the indices that sample draws
        const Rows rows =
            N > 0 ? aux_transitions(t.state, t.action, t.reward, t.next_state, t.terminated)
                  : Rows{};
        std::vector<int64_t> indices;
        Batch batch;
        if (buffer.size() > 0) {
            batch = buffer.sample(6);
            const torch::Tensor at = torch::randint(buffer.size(), {6}, drawn,
                                                    torch::TensorOptions().dtype(torch::kLong));
            indices.assign(at.data_ptr<int64_t>(), at.data_ptr<int64_t>() + 6);
        }
        // the oracle's ring after the same rows
        const Json reply = lean::call(Json::object()
                                          .set("op", "neuralNetwork.bufferStore")
                                          .set("dtype", "nearest")
                                          .set("width", Json(kWidth))
                                          .set("capacity", Json(kCapacity))
                                          .set("slots", lean::wire_rows(slots))
                                          .set("position", Json(position))
                                          .set("size", Json(size))
                                          .set("rows", lean::wire_rows(rows))
                                          .set("indices", aux_numbers(indices)));
        // the same ring, position, size and batch
        slots = aux_read(reply.at("slots"));
        position = reply.at("position").integer();
        size = reply.at("size").integer();
        // against the buffer's own
        const std::string what = "after " + std::to_string(N) + " rows";
        test::check(buffer.position() == position && buffer.size() == size,
                    what + ": position and size");
        // the drawn batch
        if (size > 0) {
            test::check(aux_transitions(batch.state, batch.action, batch.reward, batch.next_state,
                                        batch.terminated) == aux_read(reply.at("batch")),
                        what + ": the batch");
        }
    }
}

void aux_visual() {
    torch::manual_seed(40003);
    const torch::TensorOptions options = torch::TensorOptions().dtype(torch::kFloat64);
    ReplayBuffer buffer(2, 2, 1, 0, options, 40004);
    std::vector<int64_t> episodes;
    std::vector<Rows> data;
    // new episodes, continued ones and an earlier one, which continues the last
    for (const int64_t episode : {0, 0, 1, 3, 3, 2, 4}) {
        const torch::Tensor trajectory = torch::randn({1 + episode % 3, 2}, options);
        buffer.store_visual(trajectory, episode);
        Json stored = Json::array();
        for (const Rows &rows : data) {
            stored.push(lean::wire_rows(rows));
        }
        const Json reply = lean::call(Json::object()
                                          .set("op", "neuralNetwork.bufferVisual")
                                          .set("dtype", "nearest")
                                          .set("width", Json(2))
                                          .set("episodes", aux_numbers(episodes))
                                          .set("data", stored)
                                          .set("episode", Json(episode))
                                          .set("rows", lean::wire_rows(aux_rows(trajectory))));
        // the oracle's entries are the next call's, and the buffer's own
        episodes.clear();
        data.clear();
        for (const Json &e : reply.at("episodes").items) {
            episodes.push_back(e.integer());
        }
        for (const Json &rows : reply.at("data").items) {
            data.push_back(aux_read(rows));
        }
        test::check(buffer.visual_episodes() == episodes, "store_visual: the episodes");
        for (std::size_t k = 0; k < data.size(); ++k) {
            test::check(aux_rows(buffer.visual_data().at(k)) == data[k],
                        "store_visual: the rows of an episode");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("neuralNetwork.bufferStore")) {
        return test::finish("lean replay buffer");
    }
    aux_store();
    aux_visual();
    return test::finish("lean replay buffer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
