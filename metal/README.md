# PHOTON Rebuilt — Apple Silicon Metal (M3 Ultra 512GB)

Apple Silicon macOS 向けに分離したスタンドアロン Metal 実装です。ルートの Linux CUDA / RTX 3090 実装には依存せず、`metal/` 配下で完結してビルド・変換・推論・ベンチマークを実行できます。

> 本実装は [kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver) および同 [LICENSE](../LICENSE)（非商用・無償利用のみ）に基づきます。富士通公式プロジェクトではありません。

## 特長

- **デフォルト Metal 実行**: `metal/shino-engine chat` / `metal/converter.py run` / 校正のすべてでデフォルトデバイスが `metal`（`--device cpu` で CPU フォールバック可）。
- **Unified Memory 最適化**: `llama.cpp` (`GGML_METAL=ON`, `GGML_METAL_EMBED_LIBRARY=ON`, `GGML_BLAS_VENDOR=Apple`) により、シェーダーライブラリをバイナリに埋め込み、mmap ゼロコピーで全レイヤーを Metal GPU にオフロード。
- **Accelerate BLAS 高速化**: HierGen の低ランク階層射影 (`chunk_down`/`chunk_up`, `converter_down`/`converter_up`) に macOS 標準の Accelerate (`cblas_sgemv`) を使用。

## Requirements

- Apple Silicon Mac（検証環境: Apple M3 Ultra, 512 GB Unified Memory）
- Xcode Command Line Tools（`clang++`, `metal` コンパイラ）
- CMake 3.20+
- Python 3.11+ (`numpy`, `jinja2`, `gguf-py`)

## Build

```sh
# 1. 互換リビジョンの llama.cpp を取得
git clone https://github.com/ggml-org/llama.cpp.git metal/.deps/llama.cpp
git -C metal/.deps/llama.cpp checkout --detach 527b67126edabbaec810786ef4ffa98046f6e7b0

# 2. Python 依存をインストール
python3 -m pip install numpy jinja2 ./metal/.deps/llama.cpp/gguf-py

# 3. Metal ワーカー (metal/.build/photon-core) をビルド
python3 metal/build.py --llama-source metal/.deps/llama.cpp --cmake
```

## Usage

```sh
# 対話チャット（デフォルト: --device metal, --threads 8）
./metal/shino-engine chat /path/to/Inkling2-mini-unlock-PHOTON.photon --context 4096

# 単発プロンプト実行
./metal/shino-engine chat /path/to/Inkling2-mini-unlock-PHOTON.photon \
  --context 4096 --prompt "こんにちは" --max-tokens 128

# GGUF から .photon への変換（ネイティブ Metal 校正）
./metal/shino-engine /path/to/model.gguf --output model.photon

# CPU で実行したい場合
./metal/shino-engine chat /path/to/model.photon --device cpu
```

## Tests & Benchmarks

```sh
# 合成モデルによるスモークテスト（Metal + CPU）
python3 metal/tests/smoke.py

# スループットベンチマーク
python3 metal/bench_m3ultra/bench_photon.py /path/to/Inkling2-mini-unlock-PHOTON.photon 40000

# Needle-in-a-Haystack 検証
python3 metal/bench_m3ultra/needle_photon.py /path/to/Inkling2-mini-unlock-PHOTON.photon
```

## Benchmark Results (Apple M3 Ultra 512GB)

- **Host**: Apple M3 Ultra (32 CPU cores, 512 GB Unified Memory, `MTL0` / `MTLGPUFamilyApple9`, `recommendedMaxWorkingSetSize` 522 GB)
- **Model**: [Kiyo1130/Inkling2-mini-unlock-PHOTON](https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON) (26.07B MoE, Q8_0, 16.4 GiB) — **49/49 layers offloaded to Metal GPU** (`MTL0_Mapped` 15,862.99 MiB)
- **Settings**: Greedy decoding (`temperature=0`, `seed=42`, `--device metal`, `--threads 8`), `metal/bench_m3ultra/bench_photon.py`

### PHOTON HierGen vs 通常の llama.cpp（同一重み `base.gguf`, Apple M3 Ultra Metal）

同じ重み（`base.gguf`, 16.41 GiB, 26.07B MoE Q8_0）と同一コミットの `llama.cpp` (`527b67126`, Metal + Accelerate BLAS, `-ngl 99 -t 8`) で比較した結果です。

| Metric | PHOTON HierGen (Metal) | llama.cpp full attention (`llama-bench`, Metal) | 高速化倍率 |
|---|---:|---:|---:|
| Decode | **33.9–34.3 tok/s** | 34.86 tok/s (`-fa 0`) / 20.94 tok/s (`-fa 1`) | ~0.98× (同等) |
| Prefill 4K tokens | **0.87 s** (4,138 tok) | **10.5 s** (`pp4096`: 391.42 tok/s, `-fa 1`) | **約 12×** |
| Prefill 16K tokens | **0.86 s** (16,486 tok) | **60.5 s** (`pp16384`: 270.93 tok/s, `-fa 1`) | **約 70×** |
| Prefill 32K tokens | **0.96 s** (32,937 tok) | **168.9 s** (`pp32768`: 194.06 tok/s, `-fa 1`) | **約 176×** |

### M3 Ultra (Metal) vs RTX 3090 (CUDA) 参考比較

| Metric | M3 Ultra 512GB (Metal) | RTX 3090 24GB (CUDA, 参考) |
|---|---:|---:|
| Bundle load (warm cache) | **0.75 s** | 1.5 s |
| Decode (`short` / `long 32K`) | **33.9–34.3 tok/s** | 85–88 tok/s |
| Prefill 4K tokens (4,138 tok) | **0.87 s** | 0.33 s |
| Prefill 16K tokens (16,486 tok) | **0.86 s** | 0.38 s |
| Prefill 32K tokens (32,937 tok) | **0.96 s** | 0.47 s |
| Needle-in-a-Haystack (1K–32K, 10/50/90%) | **12 / 12** (27 s) | 12 / 12 |

詳細な生データは [photon_bench_results.json](bench_m3ultra/photon_bench_results.json) を参照してください。
