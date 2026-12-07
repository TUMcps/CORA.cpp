// test_replay_buffer_load_torch - reading a buffer from an archive
//
// A buffer is read into one of the same capacity with its rows, its position and its generator;
// more rows than the capacity are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the buffer's part of Agent::load; CORA loads an agent with MATLAB's load

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/replay_buffer.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

#include <sstream>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The archive that `buffer` writes, read back.
torch::serialize::InputArchive aux_round_trip(const ReplayBuffer &buffer, bool contents) {
    torch::serialize::OutputArchive out;
    buffer.save(out, contents);
    std::ostringstream os;
    out.save_to(os);
    std::istringstream is(os.str());
    torch::serialize::InputArchive in;
    in.load_from(is);
    return in;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    ReplayBuffer buffer(8, 2, 1, 0, rl_test::cpu64(), 7);
    buffer.add(rl_test::transitions(10, 2, 1));
    ReplayBuffer copy(8, 2, 1, 0, rl_test::cpu64(), 1);
    torch::serialize::InputArchive in = aux_round_trip(buffer, true);
    copy.load(in);
    // the same ring and generator
    check(copy.size() == 8 && copy.position() == buffer.position() &&
              torch::equal(copy.sample(5).reward, buffer.sample(5).reward),
          "the rows, the position and the generator are read back");
    ReplayBuffer small(4, 2, 1, 0, rl_test::cpu64(), 1);
    torch::serialize::InputArchive too_many = aux_round_trip(buffer, true);
    check(raises([&] { small.load(too_many); }, Error::wrong_value),
          "more rows than the capacity are refused");
    {
        ChecksScope off(false);
        torch::serialize::InputArchive again = aux_round_trip(buffer, true);
        copy.load(again);
        check(copy.size() == 8, "a load with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
