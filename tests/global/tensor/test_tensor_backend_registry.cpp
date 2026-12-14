// test_tensor_backend_registry - backends are registered by name: ids, replacing, devices, threads
//
// A small backend (toy_backend.h: lean arithmetic behind the core operations, a device type of its
// own) is registered from C++ and used like a built-in one. The test checks the built-in entries,
// a taken name, an unknown name, replace, a device that is kept and not taken for the CPU, the spec
// that the factory is given, an operand check across backends, registering from two threads, and
// torch's id filled by another route in a build without libtorch.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/backend_registry.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/device_memory.h"
#include "global/tensor/toy_backend.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace cora;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The entry of a name in the list, none if it is not there.
std::optional<BackendInfo> aux_find(const std::vector<BackendInfo> &list, const std::string &name) {
    const auto it = std::find_if(list.begin(), list.end(),
                                 [&](const BackendInfo &b) { return b.name == name; });
    return it == list.end() ? std::nullopt : std::optional<BackendInfo>(*it);
}

/// The message of the error that a call raises, empty if it raises none.
template <class F>
std::string aux_message(F f) {
    try {
        f();
    } catch (const Error &e) {
        return e.what();
    }
    return "";
}

void the_built_in_backends_are_registered() {
    // eigen and lean, with their ids, names and descriptions
    const std::vector<BackendInfo> list = backends();
    const auto eigen = aux_find(list, "eigen"), lean = aux_find(list, "lean");
    // eigen and lean are listed, built in, with their ids
    check(eigen && eigen->id == backend_id::eigen && eigen->built_in,
          "eigen is registered, built in");
    check(lean && lean->id == backend_id::lean && lean->built_in, "lean is registered, built in");
    check(std::string(backend_name_of(backend_id::eigen)) == "eigen", "the name of eigen's id");
    check(std::string(backend_name_of(backend_id::lean)) == "lean", "the name of lean's id");
    check(!eigen || !eigen->description.empty(), "eigen says what it is");
    // torch where libtorch is built in; id 2 stays reserved where it is not
#ifdef CORACPP_TORCH
    const auto torch = aux_find(list, "torch");
    check(torch && torch->id == backend_id::torch && torch->built_in, "torch is registered");
    check(torch && torch->options.size() == 2, "torch lists custom_backward and tf32");
    check(std::string(backend_name_of(backend_id::torch)) == "torch", "the name of torch's id");
#else
    // no torch here: its id and name stay reserved
    check(!aux_find(list, "torch"), "no torch without libtorch");
    check(std::string(backend_name_of(backend_id::torch)).find("torch") == 0,
          "id 2 still reads as torch's");
    check(raises([] { test::register_toy_backend("torch"); }, Error::wrong_value),
          "the name torch cannot be taken");
    check(aux_message([] { (void)backend("torch"); }).find("no libtorch") != std::string::npos,
          "the error says that this build has no libtorch");
#endif
    // an id nobody has, and the ids after the built-in ones
    check(std::string(backend_name_of(250)) == "unregistered backend", "an id nobody registered");
    check(!aux_find(list, "toy") || aux_find(list, "toy")->id > backend_id::torch,
          "other backends come after the built-in ids");
}

void a_registered_backend_runs_like_a_built_in_one() {
    // registered, listed, and found by name
    const uint8_t id = test::register_toy_backend("toy");
    check(id > backend_id::torch, "a registered backend never takes a built-in id, torch's too");
    const auto info = aux_find(backends(), "toy");
    check(info && info->id == id && !info->built_in, "the list shows the toy backend");
    check(info && info->devices.size() == 2, "the list shows its devices");
    check(&backend("toy") == &backend("toy"), "the same spec gives the same backend object");
    check(backend("toy").id() == id, "the backend reports the id of its registration");
    // its tensors compute and name their backend
    const BackendScope scope("toy");
    const Tensor a = Tensor({{1.0, 2.0}, {3.0, 4.0}}), b = a.matmul(a) + a;
    check(std::string(b.backend_name()) == "toy", "its tensors name their backend");
    check(b.impl().backend == id, "its tensors carry the id");
    check(test::close(b, {8.0, 12.0, 18.0, 26.0}), "arithmetic on the registered backend");
    // a derived operation runs on its default, as eigen's does up to rounding
    std::vector<double> reference;
    {
        const BackendScope host("eigen");
        reference = Tensor({{1.0, 2.0}, {3.0, 4.0}}).expm().data();
    }
    check(test::close(a.expm(), reference, 1e-9), "a derived operation runs on its default");
    // and it can be the process default
    set_default_backend("toy");
    check(std::string(Tensor({1.0}).backend_name()) == "toy", "it can be the default");
    set_default_backend("eigen");
}

void names_are_checked() {
    const auto factory = [](const BackendSpec &) { return std::make_shared<test::ToyBackend>(); };
    // a taken name is refused, a built-in one cannot be replaced
    check(raises([&] { register_backend("toy", factory); }, Error::wrong_value),
          "a taken name is an error");
    check(aux_message([&] { register_backend("toy", factory); }).find("toy") != std::string::npos,
          "the error names it");
    check(raises([&] { register_backend("eigen", factory, {}, true); }, Error::wrong_value),
          "a built-in name cannot be replaced");
    check(aux_message([&] { register_backend("lean", factory, {}, true); }).find("built in") !=
              std::string::npos,
          "and the error says why");
    // names are checked
    for (const std::string bad : {"", "a:b", "a,b", "1toy", "to y"}) {
        check(raises([&] { register_backend(bad, factory); }, Error::wrong_value),
              "'" + bad + "' is no name");
    }
    check(raises([&] { register_backend("nofactory", BackendFactory()); }, Error::wrong_value),
          "a backend needs a factory");
    // an unknown name lists the registered ones
    const std::string unknown = aux_message([] { (void)backend("nonesuch"); });
    check(unknown.find("nonesuch") != std::string::npos &&
              unknown.find("'eigen', 'lean'") != std::string::npos &&
              unknown.find("toy") != std::string::npos,
          "an unknown name lists the registered ones");
    check(raises([] { const BackendScope s("nonesuch"); }, Error::wrong_value), "also in a scope");
    // a factory that returns no backend is refused
    register_backend(
        "empty", [](const BackendSpec &) -> std::shared_ptr<Tensor::Backend> { return nullptr; });
    check(raises([] { (void)backend("empty"); }, Error::wrong_value),
          "a factory without a backend is refused");
}

void replacing_gives_a_new_id() {
    // a tensor of the first registration
    const uint8_t first = test::register_toy_backend("swap");
    Tensor before;
    {
        const BackendScope scope("swap");
        before = Tensor({1.0, 2.0});
    }
    // replacing: a new id, the old backend lives on
    const Tensor::Backend *kept = &backend("swap");
    const uint8_t second = test::register_toy_backend("swap", nullptr, true);
    check(second != first, "replacing gives a new id");
    check(&backend("swap") != kept && backend("swap").id() == second,
          "later specs get the new backend");
    check(kept->id() == first, "the old backend object lives on for those who hold it");
    // the list and the names after replacing
    const auto info = aux_find(backends(), "swap");
    check(info && info->id == second, "the list shows the new registration only");
    check(std::string(backend_name_of(first)) == "swap (replaced)", "the old id reads replaced");
    check(test::close(before + before, {2.0, 4.0}), "tensors of the old backend keep working");
    // old and new tensors do not mix
    Tensor fresh;
    {
        const BackendScope scope("swap");
        fresh = Tensor({1.0, 2.0});
    }
    check(raises([&] { (void)(before + fresh); }, Error::wrong_value),
          "old and new tensors do not mix");
    check(aux_message([&] { (void)(before + fresh); }).find("replaced") != std::string::npos,
          "the error tells them apart");
}

void a_device_of_its_own_is_kept() {
    const Device::Type toy = device_type("toy");
    check(toy != Device::Type::cpu && toy != Device::Type::cuda, "a new type is neither");
    check(device_type("toy") == toy, "the same name, the same type");
    check(device_type("cpu") == Device::Type::cpu && device_type("cuda") == Device::Type::cuda,
          "the built-in names");
    check(raises([] { (void)device_type("not a name"); }, Error::wrong_value),
          "device names are checked");
    // a tensor on toy device 1
    const BackendScope scope("toy");
    const Tensor t = Tensor::zeros({2}, "toy:1");
    check(t.device() == "toy:1", "the device is kept with its index");
    check(t.device_id() == (Device{toy, 1}), "as a Device");
    check(t.device_id() != Device{}, "it is not the CPU");
    check(Tensor::zeros({2}, "toy").device() == "toy", "index 0 reads as the bare name");
    check(parse_device("toy:1") == t.device_id() &&
              parse_device("gpu") == (Device{Device::Type::cuda, 0}) &&
              parse_device("") == Device{},
          "parse_device reads the names");
    // moving it, and mixing devices
    const Tensor cpu = t.to("cpu");
    check(cpu.device() == "cpu" && cpu.device_id().type == Device::Type::cpu, "to brings it back");
    check(t.to("toy:2").device() == "toy:2", "to moves between toy devices");
    check(raises([&] { (void)(t + cpu); }, Error::wrong_value), "devices do not mix");
    check((t + t.to("toy:1")).device() == "toy:1", "a result stays on the device");
    // devices and indices that do not exist
    check(raises([] { (void)Tensor::zeros({2}, "nodev"); }, Error::wrong_value),
          "an unknown device");
    check(raises([&] { (void)t.to("cuda:1"); }, Error::wrong_value), "a device the backend lacks");
    check(raises([&] { (void)t.to("toy:x"); }, Error::wrong_value), "an index is a number");
    check(raises([&] { (void)t.to("toy:128"); }, Error::wrong_value), "an index fits an int8_t");
    check(raises([] { (void)parse_device("cuda:abc"); }, Error::wrong_value), "also for cuda");
    check(raises([] { (void)parse_device("cuda:200"); }, Error::wrong_value), "also above 127");
    check(raises([] { (void)parse_device("cuda:300"); }, Error::wrong_value),
          "300 is no device 44");
    check(raises([&] { (void)t.to("cuda:abc"); }, Error::wrong_value),
          "to: cuda:abc is no device 0");
    check(raises([&] { (void)t.to("cuda:300"); }, Error::wrong_value),
          "to: cuda:300 does not wrap");
    check(raises([] { (void)parse_device("cpu:1"); }, Error::wrong_value), "the CPU has no index");
    check(parse_device("toy:127").index == 127, "127 is the largest index");
    check(aux_message([] { (void)parse_device("nodev"); }).find("toy") != std::string::npos,
          "the unknown device error lists the known types");
    // an unknown device has no memory, and a type nobody made is not cuda
    check(device_memory(t.device_id()).free == -1 && device_memory(t.device_id()).allocated == -1,
          "an unknown device has no memory to report");
    Device ghost;
    ghost.type = static_cast<Device::Type>(200);
    check(ghost.name() == "device#200", "a type that nobody made is named, not taken for cuda");
}

void the_factory_gets_the_spec() {
    // the factory sees the device and the options of the spec
    BackendSpec seen;
    test::register_toy_backend("recorder", &seen);
    (void)backend("recorder");
    check(seen.device.empty() && seen.options.empty(), "a bare name");
    check(raises([] { (void)backend("recorder:toy:2,fast"); }, Error::wrong_value),
          "the factory refuses an option it does not know");
    check(seen.device == "toy:2" && seen.options == std::vector<std::string>{"fast"},
          "the device and the option reach the factory");
    // its own errors, and the built-in backends' for a device or option
    check(aux_message([] { (void)backend("recorder,a"); }).find("no options") != std::string::npos,
          "the factory's own error is the error");
    check(raises([] { (void)backend("eigen:cpu"); }, Error::wrong_value), "eigen has no device");
    check(raises([] { (void)backend("lean,tf32"); }, Error::wrong_value), "lean has no options");
    check(&backend("recorder") == &backend("recorder"),
          "a spec that failed does not spoil the name");
}

/// A backend with a constructor from the spec: register_backend<B> passes the spec on.
struct SpecBackend : test::ToyBackend {
    BackendSpec spec;
    explicit SpecBackend(const BackendSpec &s) : spec(s) {}
};

void a_class_is_registered_without_a_factory() {
    // a class without a constructor from the spec takes neither device nor options
    check(aux_message([] { (void)backend("toy:cpu"); }).find("no device or options") !=
              std::string::npos,
          "a class with a default constructor takes no device");
    check(raises([] { (void)backend("toy,fast"); }, Error::wrong_value), "and no options");
    // a class with a constructor from the spec gets it, and the registry sets its name and id
    const uint8_t id = register_backend<SpecBackend>("spec_ctor");
    const auto &made = dynamic_cast<const SpecBackend &>(backend("spec_ctor:toy:2,a,b"));
    check(made.spec.device == "toy:2" && made.spec.options == std::vector<std::string>{"a", "b"},
          "the constructor gets the device and the options");
    check(made.id() == id && made.name() == "spec_ctor", "the registry sets its id and name");
    check(backend_name_of(id) == std::string("spec_ctor"), "and the name of its id");
}

void threads_may_register_and_look_up() {
    constexpr std::size_t kThreads = 4, kEach = 20;
    // four threads register and look up
    std::vector<std::thread> pool;
    pool.reserve(kThreads);
    std::vector<std::vector<uint8_t>> ids(kThreads);
    std::size_t winners = 0, refused = 0;
    std::mutex mutex;
    for (std::size_t t = 0; t < kThreads; ++t) {
        pool.emplace_back([&, t] {
            for (std::size_t k = 0; k < kEach; ++k) {
                ids[t].push_back(test::register_toy_backend("thread_" + std::to_string(t) + "_" +
                                                            std::to_string(k)));
                (void)backend("eigen");
                (void)backend("thread_" + std::to_string(t) + "_" + std::to_string(k));
            }
            // one name, four threads: exactly one registers it
            try {
                test::register_toy_backend("contested");
                const std::lock_guard<std::mutex> lock(mutex);
                ++winners;
            } catch (const Error &) {
                const std::lock_guard<std::mutex> lock(mutex);
                ++refused;
            }
        });
    }
    for (std::thread &t : pool) {
        t.join();
    }
    // every registration got its own id
    std::set<uint8_t> all;
    for (const auto &v : ids) {
        all.insert(v.begin(), v.end());
    }
    check(all.size() == kThreads * kEach, "every registration got its own id");
    check(winners == 1 && refused == kThreads - 1, "a contested name is registered once");
    check(aux_find(backends(), "thread_3_19").has_value(), "all of them are listed");
}

void torch_is_filled_once_and_only_without_libtorch() {
    const BackendFactory toy = [](const BackendSpec &) {
        return std::make_shared<test::ToyBackend>();
    };
#ifdef CORACPP_TORCH
    // libtorch is built in: it keeps torch
    check(raises([&] { register_torch_backend(toy); }, Error::wrong_value),
          "the compiled torch takes precedence");
#else
    // torch's tensors by another route take the reserved name and id 2, as a built-in backend
    check(register_torch_backend(toy, {"torch by another route", {"cpu"}, {}}) == backend_id::torch,
          "it fills id 2");
    const auto torch = aux_find(backends(), "torch");
    check(torch && torch->id == backend_id::torch && torch->built_in, "torch is listed, built in");
    check(backend("torch").id() == backend_id::torch, "and found by its name");
    check(backend_name_of(backend_id::torch) == std::string("torch"), "id 2 reads as torch");
    // once
    check(raises([&] { register_torch_backend(toy); }, Error::wrong_value), "it is filled once");
    check(raises([] { test::register_toy_backend("torch", nullptr, true); }, Error::wrong_value),
          "and not replaced");
#endif
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_built_in_backends_are_registered();
    a_registered_backend_runs_like_a_built_in_one();
    names_are_checked();
    replacing_gives_a_new_id();
    a_device_of_its_own_is_kept();
    the_factory_gets_the_spec();
    a_class_is_registered_without_a_factory();
    threads_may_register_and_look_up();
    torch_is_filled_once_and_only_without_libtorch(); // last: it fills torch for the program
    return test::finish("tensor backend registry");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
