"""make_dev_set - a development instance set of a VNN-COMP benchmark, from our own seed

VNN-COMP draws its instances at random. For development and tuning we draw our own: the
benchmark's own generator (generate_properties.py of the source repository and commit that the
2026 benchmark repository names) runs with our seed, in a copy of the source tree. Where the
generator has no randomness (acasxu) or is not public (dist_shift, cctsdb_yolo), the instances are
drawn from the official ones' structure: the same networks and output properties, random input
intervals. The set is written in VNN-COMP's layout, VNN-LIB 1.0 and its 2.0 form (only 2.0 for a
benchmark that exists only in 2.0: smart_turn, whose network has two inputs), with a manifest (seed,
source commit, the instances identical to official ones, which are left out unless
--keep-official) and, where the generator knows it, the expected verdicts. The same seed gives
the same instances.

Syntax:
          python examples/vnncomp/make_dev_set.py <benchmark> --seed S --out DIR

Inputs:
          --sources, --official, --python, --cache: clones, benchmarks, Python, datasets

Outputs:
          DIR/<benchmark>/{1.0,2.0}/{instances.csv,onnx/,vnnlib/}, manifest.json, expected.csv

See also: examples/vnncomp/run_dev_set.py, docs/nn_verification.md
"""

# Authors:       Claude Opus 5.5
# Written:       21-November-2026
# Last update:   29-November-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np


def main():
    # the benchmark and seed, where the sources, Python and outputs are
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("benchmark", choices=sorted(SOURCES))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sources", default=os.path.join(HOME, "vnncomp", "sources"))
    parser.add_argument(
        "--official", default=os.path.join(HOME, "vnncomp", "vnncomp2026_benchmarks")
    )
    parser.add_argument("--python", default=DEFAULT_PYTHON)
    parser.add_argument("--cache", default=os.path.join(HOME, "vnncomp", "cache"))
    # packages a generator needs that may not go into the venv (relusplitter's beartype)
    parser.add_argument(
        "--libs", default=os.path.join(HOME, "vnncomp", "genlibs"),
        help="per-benchmark packages outside the venv (genlibs/<benchmark>, on the PYTHONPATH)",
    )
    parser.add_argument("--keep-official", action="store_true")
    args = parser.parse_args()
    require_cora()
    # a benchmark whose generator needs another Python (vggnet16)
    if args.python == DEFAULT_PYTHON:
        args.python = PYTHONS.get(args.benchmark, args.python)
    # the generator works in a copy of its source tree
    work = os.path.join(args.out, args.benchmark, "work")
    # the benchmark's own generator, else a sampler of the official instances' structure
    if args.benchmark == "acasxu_2023":
        args.method = (
            "sampled: random sub-boxes of the official properties (the generator is deterministic)"
        )
        os.makedirs(work, exist_ok=True)
        rows = sampled_boxes(args, work)
    elif args.benchmark == "cctsdb_yolo_2023":
        args.method = (
            "sampled: random sub-boxes of the official properties' free inputs (the generator is"
            " not public)"
        )
        os.makedirs(work, exist_ok=True)
        rows = sampled_boxes(args, work)
    elif args.benchmark == "dist_shift_2023":
        args.method = "sampled: random MNIST test images (the generator is not public)"
        os.makedirs(work, exist_ok=True)
        rows = sampled_dist_shift(args, work)
    else:
        # (relusplitter: its gen_props.py, see _relusplitter; tll: NumPy's global seed too)
        args.method = (
            "generator: scripts/gen_props.py with the seed, CPU torch"
            if args.benchmark == "relusplitter_2026"
            else "generator: generate_properties.py with the seed, NumPy's global seed set to it"
            if args.benchmark == "tllverifybench_2023"
            else "generator: generate_properties.py with the seed"
        )
        if args.benchmark == "challenging_certified_training_2026":
            args.method += (
                ", the three networks of the 2026 repository; the three wide ones, which it does not"
                " ship, from the generator's file share"
            )
        run_generator(args, work)
        rows = generated_rows(args, work)
    manifest = write_set(args, work, rows)
    shutil.rmtree(work)
    print(json.dumps(manifest))
    return 0


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

HOME = os.path.expanduser("~")

# the generators' Python, and the benchmarks that need another one
DEFAULT_PYTHON = os.path.join(HOME, "vnncomp", "genvenv", "bin", "python")
PYTHONS = {
    # vggnet16 preprocesses with mxnet 1.9, which needs NumPy < 1.24 (Python 3.10)
    "vggnet16_2022": os.path.join(HOME, "vnncomp", "genvenv-vgg", "bin", "python"),
    # the image and audio generators: torch 2.4, OpenCV, librosa, av, transformers (docs list them)
    "collins_aerospace_benchmark": os.path.join(HOME, "vnncomp", "genvenv-vision", "bin", "python"),
    "smart_turn_multimodal_2026": os.path.join(HOME, "vnncomp", "genvenv-vision", "bin", "python"),
    "yolo_2023": os.path.join(HOME, "vnncomp", "genvenv-vision", "bin", "python"),
}

# the source repositories and commits of the 2026 benchmark repository's READMEs
SOURCES = {
    "acasxu_2023": (
        "https://github.com/kkaulen/acasxu_2023.git",
        "fb1e1899079f2d25a270c5523798e9fa1fca7750",
    ),
    "cersyve": (
        "https://github.com/intelligent-control-lab/Cersyve.jl.git",
        "d1a8e46e7de59c77ab1cd6852f853eeef7e3ce8a",
    ),
    # cgan's generator downloads its networks with gdown
    "cgan2026": (
        "https://github.com/stanleybak/cgan_benchmark2026",
        "8d2cecd10ab95c0e15524c4b81571cbd6113fee7",
    ),
    # cctsdb_yolo: no generator is public (sampled_boxes); this repository's head, with the instances
    "cctsdb_yolo_2023": (
        "https://github.com/VNN-COMP/vnncomp2023_benchmarks.git",
        "d9e7b2feeaf534dcc557729ee7c920bd5b97099c",
    ),
    "cifar100_2024": (
        "https://github.com/huanzhang12/vnncomp2024_cifar100_benchmark.git",
        "2f7b2d202ed58f260c61500b70883c7273030462",
    ),
    # collins_aerospace: YOLOv5 nano on SeaDronesSee images; the repository ships no network
    "collins_aerospace_benchmark": (
        "https://github.com/loonwerks/vnncomp2023.git",
        "98fef34dfaf4450dfc7a3becb0f15aeba387bbe3",
    ),
    "collins_rul_cnn_2022": (
        "https://github.com/loonwerks/vnncomp2022.git",
        "4422a5f1a472eb7947970a2f0404e5a9e80937a3",
    ),
    "cora_2024": (
        "https://github.com/kollerlukas/cora-vnncomp2024-benchmark.git",
        "d8d9e2e3d0712f18983ec02bd63514660212c648",
    ),
    # dist_shift's repository is not public (sampled_dist_shift)
    "dist_shift_2023": (
        "https://github.com/toladnertum/dist-shift-vnn-comp.git",
        "5946000bd3e1ba89963e2d3ae341d17b89c8659b",
    ),
    # linearizenn's generator reads its models with h5py
    "linearizenn_2024": (
        "https://github.com/aliabigdeli/LinearizeNN_benchmark2024.git",
        "d695230914a0894da859c31d9f8b0dff141406e3",
    ),
    # lsnc_relu: a Lyapunov ring c1 < V(x) < c2 of a quadrotor's neural controller and dynamics
    "lsnc_relu": (
        "https://github.com/xiangruzh/LSNC-ReLU.git",
        "3f1cb43f393cb2ef160815cf2ae1e87675499db7",
    ),
    "malbeware": (
        "https://github.com/pkrobinette/MalBeWare.git",
        "fc044fe46f4a6ed7ad7f22341e59bbf99e616c5f",
    ),
    # metaroom: the commit of the 2026 README, not the repository's head
    "metaroom_2023": (
        "https://github.com/HanjiangHu/metaroom_vnn_comp2023",
        "80233c82c13ae795d0de7a9f87875dcca13e61ff",
    ),
    # smart_turn: audio and video inputs, VNN-LIB 2.0 only; the seed draws the example clips
    "smart_turn_multimodal_2026": (
        "https://github.com/lukasmrohwer/smart-turn-multimodal-benchmark",
        "91b0caf",
    ),
    # the text benchmark, the SAT encodings and the hidden counterexamples
    "safenlp_2024": (
        "https://github.com/ANTONIONLP/safeNLP.git",
        "a88c5784bf71a9aa3689ae2bd409f356e8af163b",
    ),
    # relusplitter: its install.sh fetches uv by curl | sh; gen_props.py runs in our venv instead
    "relusplitter_2026": (
        "https://github.com/dynaroars/relusplitter_vnncomp",
        "03b28b5ae6e7d79947c7fc595d6fc65ff2937781",
    ),
    "sat_relu": ("https://github.com/emanino/neurocodebench", "ae1a535"),
    "soundnessbench_2026": (
        "https://github.com/Kevinyang555/SoundnessBench_vnncomp2026",
        "3ac608157866bc7409e37d89fcc564757037bc40",
    ),
    # traffic_signs: binarized networks; the generator reads the GTSRB test images of its tree
    "traffic_signs_recognition_2023": (
        "https://github.com/apostovan21/vnncomp2023.git",
        "3587d3b11dc4ebffcf9784a93fb35a943eec5656",
    ),
    "tinyimagenet_2024": (
        "https://github.com/huanzhang12/vnncomp2024_tinyimagenet_benchmark.git",
        "771377743f16ee30ecb00029268ba62ec7e9e78c",
    ),
    # ml4acopf: AC optimal power flow proxies; the seed perturbs each bus' loads
    "ml4acopf_2024": (
        "https://github.com/AI4OPT/ml4acopf_benchmark.git",
        "cdbde645123927ec95a3c01b66ec934077725e19",
    ),
    # nn4sys: learned indexes, cardinality estimation and video streaming (three generators)
    "nn4sys": (
        "https://github.com/kkaulen/VNNComp25_NN4Sys.git",
        "187e38d4703ba7dce900cad400f46f6366c94f29",
    ),
    # tll: two-level lattice networks; the seed draws each network's output threshold
    "tllverifybench_2023": (
        "https://github.com/jferlez/TLLVerifyBench.git",
        "1a072009a102606ed2cf533cbd3100b21256fb1f",
    ),
    # challenging_ct: CNN-7 nets of certified training; the networks from the 2026 repository
    "challenging_certified_training_2026": (
        "https://github.com/kkaulen/vnncomp_challenging_certified_training.git",
        "b4caf3d72d4f4442a640e1ef5aa1bce165815456",
    ),
    # vggnet16: ImageNet's VGG16 (its generator downloads the network from the ONNX model zoo)
    "vggnet16_2022": (
        "https://github.com/stanleybak/vggnet16_benchmark2022.git",
        "c1eece7db36277bdc9f6f36ff1940a3ad0810240",
    ),
    # yolo: Tiny YOLOv2 on 52x52 images; the seed draws the images
    "yolo_2023": (
        "https://github.com/xiangruzh/Yolo-Benchmark.git",
        "054c298edecc03c5528fc585d37ae7172302da74",
    ),
    # vit: two CIFAR-10 vision transformers; the seed shuffles each model's pool of images
    "vit_2023": (
        "https://github.com/shizhouxing/ViT_vnncomp2023.git",
        "0cc5c7f3e404e624c63643911d4350339f441dc5",
    ),
}


def sha256(path):
    """The hash of a file's content (gunzipped)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def read_rows(path):
    """The rows (onnx, vnnlib, timeout) of an instances.csv, paths without a leading ./"""
    with open(path, newline="") as stream:
        return [
            (r[0].strip().removeprefix("./"), r[1].strip().removeprefix("./"), r[2].strip())
            for r in csv.reader(stream)
            if r
        ]


def require_cora():
    """Stop before the generator runs if the cora package, which writes VNN-LIB 2.0, is missing."""
    try:
        import cora.nn.onnx_network  # noqa: F401
        import cora.nn.vnnlib  # noqa: F401
    except ImportError as error:
        raise SystemExit(
            f"make_dev_set: {sys.executable} cannot import cora ({error}); build a python preset "
            "and set PYTHONPATH=build/python"
        ) from None


def run_generator(args, work):
    """Copy the source tree to work and run its generate_properties.py with the seed there."""
    source = os.path.join(args.sources, args.benchmark)
    if not os.path.isdir(source):
        raise SystemExit(
            f"make_dev_set: clone {SOURCES[args.benchmark][0]} at "
            f"{SOURCES[args.benchmark][1]} to {source}"
        )
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(source, work, ignore=shutil.ignore_patterns(".git"))
    # the generator writes its own vnnlib/; datasets go to one shared cache
    if args.benchmark == "cora_2024":
        shutil.rmtree(os.path.join(work, "vnnlib"), ignore_errors=True)
        os.makedirs(os.path.join(work, "vnnlib"))
        os.makedirs(os.path.join(args.cache, "datasets"), exist_ok=True)
        os.symlink(os.path.join(args.cache, "datasets"), os.path.join(work, "tmp"))
    if args.benchmark == "challenging_certified_training_2026":
        _official_networks(args, work)
    if args.benchmark == "collins_aerospace_benchmark":
        # the repository ships no network (onnx/readme.txt only)
        _official_networks(args, work, "1.0")
    if args.benchmark == "vggnet16_2022":
        _cached_network(args, work, "vgg16-7.onnx")
    env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="2")
    command = [args.python, "generate_properties.py", str(args.seed)]
    if args.benchmark == "challenging_certified_training_2026":
        # the datasets by torchvision and urllib into the shared cache
        data = os.path.join(args.cache, "datasets", args.benchmark)
        command += ["--no-ctrain-download", "--data-root", data]
    if args.benchmark == "relusplitter_2026":
        command = _relusplitter(args, work, env)
    if args.benchmark == "tllverifybench_2023":
        # its properties draw from NumPy's global generator, which it never seeds
        script = (
            "import runpy, sys, numpy; numpy.random.seed(int(sys.argv[1])); "
            "sys.argv = ['generate_properties.py', sys.argv[1]]; "
            "runpy.run_path('generate_properties.py', run_name='__main__')"
        )
        command = [args.python, "-c", script, str(args.seed)]
    subprocess.run(command, cwd=work, env=env, check=True)
    if args.benchmark == "vggnet16_2022":
        _cached_network(args, work, "vgg16-7.onnx", store=True)


def _official_networks(args, work, version="1.0"):
    """The networks of the 2026 benchmark repository (decompressed into work/onnx): challenging_ct's,
    where the generator fetches the three wide ones it lacks from its file share (the password is in
    its source), and collins_aerospace's, which its repository does not ship."""
    official = os.path.join(args.official, "benchmarks", args.benchmark, version, "onnx")
    os.makedirs(os.path.join(work, "onnx"), exist_ok=True)
    for name in sorted(os.listdir(official)):
        if name.endswith(".onnx.gz"):
            with gzip.open(os.path.join(official, name), "rb") as a, open(
                os.path.join(work, "onnx", name[:-3]), "wb"
            ) as b:
                shutil.copyfileobj(a, b)


def _cached_network(args, work, name, store=False):
    """A network the generator downloads (vggnet16's 528 MB VGG16): from the cache into work/onnx
    before it runs, and into the cache after the first run (store)."""
    cached = os.path.join(args.cache, args.benchmark, name)
    target = os.path.join(work, "onnx", name)
    if store and not os.path.exists(cached) and os.path.exists(target):
        os.makedirs(os.path.dirname(cached), exist_ok=True)
        shutil.copyfile(target, cached)
    elif not store and os.path.exists(cached):
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(cached, target)


def _relusplitter(args, work, env):
    """relusplitter's gen_props.py with CPU torch in our venv (install.sh fetches uv by curl | sh
    and a CUDA torch): auto_LiRPA of the source's submodule, patched as install.sh does."""
    # beartype from genlibs, not the venv: torch 2.4's ONNX exporter fails with it installed
    lirpa = os.path.join(work, "libs", "auto_LiRPA")
    general = os.path.join(lirpa, "auto_LiRPA", "bound_general.py")
    if not os.path.exists(general):
        raise SystemExit(
            "make_dev_set: run git submodule update --init in the relusplitter source (auto_LiRPA)"
        )
    # install.sh's patch: line 865 loads the state dict with strict=False
    with open(general) as stream:
        lines = stream.readlines()
    lines[864] = lines[864].replace("self.ori_state_dict)", "self.ori_state_dict, strict=False)")
    with open(general, "w") as stream:
        stream.writelines(lines)
    paths = [lirpa, os.path.join(work, "libs"), work, os.path.join(args.libs, args.benchmark)]
    env.update(
        PYTHONPATH=os.pathsep.join(paths),
        TORCH_ONNX_EXPERIMENTAL_RUNTIME_TYPE_CHECK="DISABLED",
        CUDA_VISIBLE_DEVICES="",
        MKL_SERVICE_FORCE_INTEL="1",
    )
    return [args.python, os.path.join("scripts", "gen_props.py"), str(args.seed)]


def generated_rows(args, work):
    """The instances the generator wrote, as (onnx path, vnnlib path, timeout) in work."""
    # the generators that write bare file names: the networks' and properties' directories
    folders = {
        "collins_rul_cnn_2022": "vnnlib",  # the seed changes the files' content, not their names
        "cifar100_2024": "generated_vnnlib",
        "tinyimagenet_2024": "generated_vnnlib",
        "tllverifybench_2023": "vnnlib",
        "collins_aerospace_benchmark": "vnnlib",  # the model's bare name too
    }
    if args.benchmark in folders:
        return [
            (f"onnx/{o}", f"{folders[args.benchmark]}/{v}", t)
            for o, v, t in read_rows(os.path.join(work, "instances.csv"))
        ]
    return read_rows(os.path.join(work, "instances.csv"))


def sampled_boxes(args, work):
    """acasxu (deterministic generator) and cctsdb_yolo (none public): every official (network, property)
    gets a random sub-interval: per dimension a width of U(0.2, 1) of the original and a uniform
    position (property 6: one per case; a fixed input, such as cctsdb's image, stays fixed)."""
    import cora.nn.vnnlib

    rng = np.random.default_rng(args.seed)
    official = os.path.join(args.official, "benchmarks", args.benchmark, "1.0")
    os.makedirs(os.path.join(work, "vnnlib"), exist_ok=True)
    rows = []
    for k, (onnx, prop, timeout) in enumerate(read_rows(os.path.join(official, "instances.csv"))):
        text = cora.nn.vnnlib.read_text(os.path.join(official, prop + ".gz"))
        name = f"vnnlib/{os.path.basename(prop)[:-7]}_dev{k}.vnnlib"
        with open(os.path.join(work, name), "w") as out:
            out.write(_resample_boxes(text, rng))
        rows.append((onnx, name, timeout))
        _copy_official(official, onnx, work)
    return rows


def _resample_boxes(text, rng):
    """A 1.0 text whose input bounds (<= X_i u) and (>= X_i l) are replaced by a random sub-interval."""
    import re

    pairs = {}
    for op, i, v in re.findall(r"\((<=|>=) X_(\d+) (\S+?)\)", text):
        pairs.setdefault(i, {})[op] = float(v)
    boxes = {}
    for i, b in pairs.items():
        lo, hi = b[">="], b["<="]
        width = (hi - lo) * rng.uniform(0.2, 1.0)
        start = lo + rng.uniform(0.0, 1.0) * (hi - lo - width)
        boxes[i] = (round(start, 9), round(min(hi, start + width), 9))

    # every occurrence of a dimension gets the same new bounds (property 6 has two intervals)
    def replace(m):
        op, i = m.group(1), m.group(2)
        return f"({op} X_{i} {boxes[i][0] if op == '>=' else boxes[i][1]})"

    return re.sub(r"\((<=|>=) X_(\d+) (\S+?)\)", replace, text)


def sampled_dist_shift(args, work):
    """dist_shift, whose generator is not public: 72 random MNIST test images that the classifier
    labels correctly, each with the prior's latent interval (reconstructed from the official
    files)."""
    import onnxruntime as ort

    # an image (784 fixed inputs), latent mean +- 0.13 std (8), unsafe: runner-up >= top class

    official = os.path.join(args.official, "benchmarks", args.benchmark, "1.0")
    prior = ort.InferenceSession(_onnx_bytes(os.path.join(official, "onnx/mnist_prior.onnx")))
    classifier = ort.InferenceSession(_onnx_bytes(os.path.join(official, "onnx/mnist_concat.onnx")))
    images, labels = _mnist_test(args)
    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.join(work, "vnnlib"), exist_ok=True)
    rows = []
    for idx in rng.permutation(len(images)):
        img = images[idx].reshape(1, 1, 28, 28)
        mu, logvar = prior.run(None, {"input": img})
        x = np.concatenate([img.reshape(-1), mu[0]]).reshape(1, 792).astype(np.float32)
        y = classifier.run(None, {classifier.get_inputs()[0].name: x})[0][0]
        top, second = np.argsort(-y)[:2]
        if top != labels[idx]:
            continue
        # the interval enclosure of the latent inputs, the property of the two classes
        std = np.exp(0.5 * logvar[0].astype(np.float64))
        lo = np.concatenate([img.reshape(-1).astype(np.float64), mu[0] - 0.13 * std])
        hi = np.concatenate([img.reshape(-1).astype(np.float64), mu[0] + 0.13 * std])
        name = f"vnnlib/index{idx}_delta0.13.vnnlib"
        _write_box_property(
            os.path.join(work, name), lo, hi, 10, f"(assert (>= Y_{second} Y_{top}))"
        )
        rows.append(("onnx/mnist_concat.onnx", name, "300"))
        if len(rows) == 72:
            break
    _copy_official(official, "onnx/mnist_concat.onnx", work)
    return rows


def _mnist_test(args):
    """The MNIST test images in [0, 1] (float32, flat) and labels, via torchvision in the cache."""
    out = os.path.join(args.cache, "mnist_test.npz")
    if not os.path.exists(out):
        code = (
            "import numpy as np, torchvision, sys; d = torchvision.datasets.MNIST(sys.argv[1], "
            "train=False, download=True); np.savez(sys.argv[2], x=d.data.numpy(), y=d.targets.numpy())"
        )
        subprocess.run(
            [args.python, "-c", code, os.path.join(args.cache, "datasets"), out], check=True
        )
    data = np.load(out)
    return (data["x"].reshape(-1, 784) / np.float32(255)).astype(np.float32), data["y"]


def _write_box_property(path, lo, hi, outputs, assertion):
    """A 1.0 property of an input interval and one output assertion."""
    with open(path, "w") as out:
        out.writelines(f"(declare-const X_{i} Real)\n" for i in range(len(lo)))
        out.writelines(f"(declare-const Y_{j} Real)\n" for j in range(outputs))
        for i, (a, b) in enumerate(zip(lo, hi, strict=True)):
            out.write(
                f"(assert (<= X_{i} {repr(float(b))}))\n(assert (>= X_{i} {repr(float(a))}))\n"
            )
        out.write(assertion + "\n")


def _onnx_bytes(path):
    """The model of path or path.gz."""
    if os.path.exists(path):
        with open(path, "rb") as stream:
            return stream.read()
    with gzip.open(path + ".gz", "rb") as stream:
        return stream.read()


def _copy_official(official, onnx, work):
    """The official network into work (unzipped)."""
    target = os.path.join(work, onnx)
    if not os.path.exists(target):
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as out:
            out.write(_onnx_bytes(os.path.join(official, onnx)))


# the benchmarks that exist only in VNN-LIB 2.0 (their generator writes it; no 1.0 form)
ONLY_2_0 = {"smart_turn_multimodal_2026"}


def _numbers(text):
    """The numbers of a VNN-LIB text (indices and bounds), comments dropped."""
    import re

    body = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith(";"))
    return np.array(re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", body), dtype=np.float64)


def _close(a, b, tol=1e-5):
    """Whether two number lists are the same up to tol (the first ones decide most pairs)."""
    return a.shape == b.shape and np.allclose(a[:4096], b[:4096], 0, tol) and np.allclose(a, b, 0, tol)


def write_set(args, work, rows):
    """The set in VNN-COMP's layout, 1.0 and 2.0 (2.0 only for ONLY_2_0), the manifest and the
    expected verdicts."""
    import cora.nn.onnx_network
    import cora.nn.vnnlib

    base = os.path.join(args.out, args.benchmark)
    versions = ("2.0",) if args.benchmark in ONLY_2_0 else ("1.0", "2.0")
    official = os.path.join(args.official, "benchmarks", args.benchmark, versions[0])
    official_props, official_numbers = set(), []
    if os.path.isdir(official):
        for onnx, prop, _ in read_rows(os.path.join(official, "instances.csv")):
            net = os.path.join(official, onnx)
            net = net if os.path.exists(net) else net + ".gz"
            if not os.path.exists(net):  # a network the checkout left out matches nothing
                continue
            official_props.add((sha256(net), sha256(os.path.join(official, prop + ".gz"))))
            if args.benchmark in ONLY_2_0:
                official_numbers.append(
                    (sha256(net), _numbers(cora.nn.vnnlib.read_text(os.path.join(official, prop + ".gz"))))
                )
    shapes, overlap, expected, kept = {}, 0, [], []
    for version in ("1.0", "2.0"):
        shutil.rmtree(os.path.join(base, version), ignore_errors=True)
    # a network the source tree lacks (nn4sys' mscn_2048d_dual, a file share): left out
    missing = sorted({o for o, _, _ in rows if not os.path.exists(os.path.join(work, o))})
    # a network that is text (a saved download log in place of the model): refused, as the loader
    for onnx in sorted({o for o, _, _ in rows} - set(missing)):
        if cora.nn.onnx_network.looks_like_text(os.path.join(work, onnx)):
            raise SystemExit(f"not an ONNX model (looks like text): {os.path.join(work, onnx)}")
    for onnx, prop, timeout in rows:
        if onnx in missing:
            continue
        if "1.0" in versions:
            if onnx not in shapes:
                net = cora.nn.onnx_network.OnnxNetwork.load(os.path.join(work, onnx))
                shapes[onnx] = (net.input_shape, net.output_shape)
            # the property in 1.0 and 2.0, the network beside it
            text = cora.nn.vnnlib.read_text(os.path.join(work, prop))
            bodies = (("1.0", text), ("2.0", cora.nn.vnnlib.to_vnnlib2(text, *shapes[onnx])))
            key = (sha256(os.path.join(work, onnx)), hashlib.sha256(text.encode()).hexdigest())
        else:  # the generator's 2.0 file as it is (a network of several inputs has no 1.0 form)
            text = cora.nn.vnnlib.read_text(os.path.join(work, prop))
            bodies = (("2.0", text),)
            key = (sha256(os.path.join(work, onnx)), sha256(os.path.join(work, prop)))
            # the same clip decoded by another library version differs in the last digits only
            numbers = _numbers(text)
            if any(n == key[0] and _close(numbers, m) for n, m in official_numbers):
                official_props.add(key)
        if key in official_props:
            overlap += 1
            if not args.keep_official:  # an official instance is no dev instance
                continue
        kept.append((onnx, prop, timeout))
        for version, body in bodies:
            for rel, data in ((onnx, None), (prop, body)):
                target = os.path.join(base, version, rel)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                if data is None and not os.path.exists(target):
                    shutil.copyfile(os.path.join(work, rel), target)
                elif data is not None:
                    with open(target, "w") as out:
                        out.write(data)
        if args.benchmark == "sat_relu":  # the file names carry the ground truth
            expected.append(
                (onnx, prop, "sat" if os.path.basename(onnx).startswith("sat_") else "unsat")
            )
    # instances.csv per version, the manifest, the expected verdicts
    for version in versions:
        with open(os.path.join(base, version, "instances.csv"), "w", newline="") as out:
            csv.writer(out, lineterminator="\n").writerows(kept)
    if expected:
        with open(os.path.join(base, "expected.csv"), "w", newline="") as out:
            csv.writer(out, lineterminator="\n").writerows(expected)
    # the manifest: the seed, the source and a hash of the instances
    manifest = {
        "benchmark": args.benchmark,
        "seed": args.seed,
        "source": SOURCES[args.benchmark],
        "method": args.method,
        "instances": len(kept),
        "identical_to_official": overlap,
        "missing_networks": missing,
        "official_kept": bool(args.keep_official),
        "python": args.python,
        "instances_sha256": sha256(os.path.join(base, versions[0], "instances.csv")),
    }
    with open(os.path.join(base, "manifest.json"), "w") as out:
        json.dump(manifest, out, indent=2)
    return manifest


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
