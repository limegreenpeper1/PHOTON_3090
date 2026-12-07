# PHOTON Rebuilt

> **Modified version** of [kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver): adds an RTX 3090 build note and benchmarks — see [RTX3090.md](RTX3090.md).

Dr. Yuma Ichikawa of Fujitsu's Artificial Intelligence Research Institute granted permission to publish this independent implementation for **noncommercial, no-fee use only**.

PHOTON Rebuilt was independently implemented using the published PHOTON paper as a reference.  
This is an unofficial implementation, not an official Fujitsu project.

[日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Changelog](CHANGELOG.md)

PHOTON Rebuilt converts compatible GGUF text models into `.photon` bundles for local inference with PHOTON HierGen. **Shino Engine** is the runtime that runs these bundles. A bundle contains the original model weights, hierarchy weights, and runtime configuration. The original weights are stored byte for byte.

## α1.0 (experimental)

This is an experimental version. Correct operation is not guaranteed.

Known issues:

- The model converter may not convert some models correctly, which can reduce the quality of the model's responses.
- Inference engine issues can reduce accuracy on long-document reading and comprehension tasks.

Pull requests that fix these issues are welcome.

## Linux setup (CPU)

Install Git, CMake 3.20 or later, a C/C++17 toolchain with `gcc` and `g++`, and Python 3.11 or later with `venv`. Then clone this repository and build the converter and Shino Engine's native worker with the same llama.cpp revision.

~~~sh
git clone https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver.git PHOTON-Rebuilt
cd PHOTON-Rebuilt
python3 -m venv ../photon-venv
. ../photon-venv/bin/activate
python -m pip install numpy jinja2

git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp
git -C ../llama.cpp checkout 527b67126edabbaec810786ef4ffa98046f6e7b0
python -m pip install ../llama.cpp/gguf-py
cmake -S ../llama.cpp -B ../llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF
cmake --build ../llama.cpp/build --target llama --parallel
python build.py --llama-source ../llama.cpp --llama-lib ../llama.cpp/build/bin

./shino-engine --help
./shino-engine chat --help
~~~

The same CLI provides conversion and chat. Both use the native worker at `.build/photon-core`. For another supported backend, point `--llama-source` and `--llama-lib` to matching sources and shared libraries. If you already have a compatible Shino Engine checkout with built libraries, use `python build.py --engine /path/to/ShinoEngine` instead.

The Linux CPU recipe uses publicly available llama.cpp sources. The [specialized JSON Lines benchmark worker](runtime/) is a separate entry point.

## Linux setup (CUDA)

For the public Inkling sample, build the backend from public sources with the [Linux CUDA setup guide](CUDA.md). No access to the private Shino Engine repository is required.

## Windows x64 setup (CPU)

Install Python 3.12 with the `py` launcher, Git, CMake 3.20 or later, and Visual Studio Build Tools with the Desktop development with C++ workload. In PowerShell, clone the repository and build the same native worker for Windows.

~~~powershell
git clone https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver.git PHOTON-Rebuilt
Set-Location PHOTON-Rebuilt
py -3.12 -m pip install numpy jinja2
git clone https://github.com/ggml-org/llama.cpp.git ..\llama.cpp
git -C ..\llama.cpp checkout 527b67126edabbaec810786ef4ffa98046f6e7b0
py -3.12 -m pip install ..\llama.cpp\gguf-py
py -3.12 .\build.py --llama-source ..\llama.cpp
~~~

Start the converter and enter the source path at `GGUF>`. If the input is `model.gguf` and you use the default output path, the second command opens it.

~~~powershell
py -3.12 .\shino-engine
py -3.12 .\shino-engine chat .\.photon\model.photon --device cpu
~~~

For the Linux examples below, replace `./shino-engine` with `py -3.12 .\shino-engine` on Windows.

Install PyTorch and Transformers only for the Torch calibration backend. The native backend and prebuilt bundles use the base dependencies above.

## Select a GGUF and convert it to `.photon`

1. Run `./shino-engine` in a terminal.
2. At the `GGUF>` prompt, enter the path to the GGUF file and press Enter. Enter paths with spaces directly at this prompt without adding quotes.
3. The converter prints the saved file path. For `model.gguf`, the default is `.photon/model.photon`.

You can also specify the input and output paths directly.

~~~sh
./shino-engine "/path/to/model.gguf" --output model.photon
~~~

If the hierarchy weights are stored separately, specify them with `--sidecar`.

~~~sh
./shino-engine "/path/to/model.gguf" --sidecar "/path/to/hierarchy.gguf" --output model.photon
~~~

Keep all parts of a split GGUF in the same directory and select any part. The converter merges the tensors into the `.photon` bundle without requantizing them. Allow temporary space for an additional merged GGUF while converting.

The converter checks the model's native token and latent input paths. For models with token-dependent layer inputs, it uses the backend's continuous latent path for the hierarchy and native token IDs for text. Matching hierarchy weights are verified by SHA-256. If no matching weights are available, the converter calibrates the sidecar with PyTorch or the native backend while keeping the base model fixed. For automatic backend selection use `--calibration-backend auto`. On a CUDA-enabled build, use `--calibration-device cuda` to run calibration on the GPU. Conversion ends after saving the bundle.

## Start the engine

Pass the resulting file to `chat`. You can use the same command with an existing `.photon` file.

~~~sh
./shino-engine chat .photon/model.photon
~~~

Type a message at `You>` and press Enter to stream the response under `Shino Engine>`. The runtime uses the CPU by default. With a compatible CUDA build, select the GPU as follows.

~~~sh
./shino-engine chat .photon/model.photon --device cuda
~~~

On first launch, the engine verifies the weights and extracts them to `.photon/bundles` by default. Allow space for an extra copy of the weights. Use `--bundle-cache` to change the cache location.

## Commands

| Command or option | Purpose |
| --- | --- |
| `./shino-engine --help` | Show conversion options |
| `./shino-engine chat --help` | Show launch options |
| `--output model.photon` | Name the converted file |
| `--output-dir ./models` | Set the conversion output directory |
| `--sidecar hierarchy.gguf` | Choose hierarchy weights for conversion |
| `chat ... --prompt "Hello" --max-tokens 128` | Generate one reply and exit |
| `chat ... --device cpu` / `--device cuda` | Select the inference device |
| `chat ... --threads 4 --context 8192` | Set CPU threads and the context limit |
| `chat ... --bundle-cache ./cache` | Choose an extraction cache |
| `python3 converter.py inspect model.gguf` | Show the GGUF architecture and tensor metadata |
| `/clear` | Clear the current chat history |
| `/exit` / `/quit` | Exit the chat |

[PHOTON file format](PHOTON-FORMAT.md) · [CUDA runtime for JSON Lines applications](runtime/)

## Download a sample PHOTON model

[Kiyo1130/Inkling2-mini-unlock-PHOTON](https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON)

No Hugging Face sign-in is required for the download. Build the Inkling-compatible backend using the [Linux CUDA guide](CUDA.md), or use the CPU source build above. The model download does not include an executable.

## License

The [PHOTON Rebuilt Noncommercial No-Fee License](LICENSE) applies to the project's original implementation. Noncommercial, no-fee use has no duration or scale limit. The original PHOTON research, llama.cpp, and model weights retain their respective terms.

[Fujitsu's introduction to PHOTON](https://global.fujitsu/ja-jp/technology/research/article/topics/202606-photon-architecture) · [Original paper at ACL 2026](https://aclanthology.org/2026.acl-long.1778/)
