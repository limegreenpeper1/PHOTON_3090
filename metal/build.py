"""Build the Shino Engine Metal worker for Apple Silicon macOS."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    if sys.platform != "darwin":
        raise SystemExit("metal/build.py targets Apple Silicon macOS (darwin)")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-source", type=Path, required=True,
                        help="Compatible llama.cpp checkout directory (commit 527b67126e)")
    parser.add_argument("--llama-lib", type=Path,
                        help="Directory containing prebuilt llama.cpp .dylib libraries")
    parser.add_argument("--cmake", action="store_true",
                        help="Build llama.cpp (GGML_METAL=ON, embedded metallib) and photon-core via CMake")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 8,
                        help="Parallel build jobs for CMake")
    parser.add_argument("--output", type=Path, default=ROOT / ".build" / "photon-core")
    args = parser.parse_args()

    headers = args.llama_source.resolve()
    if not (headers / "include/llama.h").is_file():
        parser.error("specify a compatible llama.cpp checkout with --llama-source")

    binary = args.output.resolve()
    binary.parent.mkdir(parents=True, exist_ok=True)

    use_cmake = args.cmake or args.llama_lib is None
    if use_cmake:
        build_dir = ROOT / ".build" / "cmake-metal"
        subprocess.run([
            "cmake", "-S", str(ROOT), "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DGGML_CUDA=OFF",
            "-DGGML_METAL=ON",
            "-DGGML_METAL_EMBED_LIBRARY=ON",
            "-DGGML_BLAS=ON",
            "-DGGML_BLAS_VENDOR=Apple",
            f"-DSHINO_LLAMA_SOURCE={headers}",
            f"-DSHINO_WORKER_DIR={binary.parent}",
            f"-DSHINO_WORKER_NAME={binary.name}",
        ], check=True)
        subprocess.run([
            "cmake", "--build", str(build_dir),
            "--target", "photon-core",
            "--parallel", str(args.jobs),
        ], check=True)
        return

    library = args.llama_lib.resolve()
    if not (library / "libllama.dylib").is_file():
        parser.error(f"libllama.dylib not found in {library}; build llama.cpp shared libs or use --cmake")

    subprocess.run([
        "clang++", "-std=c++17", "-O3", "-DACCELERATE_NEW_LAPACK",
        "-I", str(headers / "include"),
        "-I", str(headers / "ggml/include"),
        "-I", str(headers / "vendor"),
        str(ROOT / "src/convert_unlock.cpp"),
        "-L", str(library),
        f"-Wl,-rpath,{library}",
        "-lllama", "-lggml", "-lggml-base",
        "-framework", "Accelerate",
        "-o", str(binary),
    ], check=True)


if __name__ == "__main__":
    main()
