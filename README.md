# vkLayer_tuning

A Vulkan layer that smooths frame delivery on VRR displays and reduces streaming and VRAM allocation stutters in games.

## Features

- **Dynamic VRR Frame Pacer:** Automatically paces frames to your display's VRR range and current GPU load, keeping frame times consistent and input latency low. Passes through untouched when VRR is off or unsupported.
- **VRAM Memory Pool:** Reuses freed GPU memory allocations (both sparse streaming pools and large VRAM slabs) instead of repeatedly allocating and freeing them, reducing hitches when loading assets or changing scenes.
- **Sparse Streaming Cache:** Cuts down redundant sparse binding work, batches unbinds, and reuses recently destroyed sparse textures and buffers. Activates automatically only when a game uses sparse resources.

## Requirements

- **Runtime:** Vulkan 1.4 driver (a VRR-capable display and compositor with present timing are needed for the frame pacer).
- **Build:** CMake 3.16+, a C++17 compiler, Vulkan 1.4 headers, and `xxhash` development headers.

## Build & Install

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build --prefix "$HOME/.local"
```

## Usage

After installing to `~/.local`, the Vulkan loader discovers the layer automatically:

```sh
VK_INSTANCE_LAYERS=vkLayer_tuning ./game
```

**Steam launch options:**

```sh
VK_INSTANCE_LAYERS=vkLayer_tuning %command%
```

**Run directly from the build directory (without installing):**

```sh
VK_ADD_LAYER_PATH="$PWD/build" VK_INSTANCE_LAYERS=vkLayer_tuning ./game
```

**Temporarily disable the layer:**

```sh
VK_TUNING_DISABLE=1 ./game
```

## Configuration

All settings are optional; defaults work automatically out of the box.

### General

| Variable | Default | Description |
| --- | --- | --- |
| `VK_TUNING_DISABLE` | `0` | Set to `1` to disable the entire layer |

### Frame Pacer

| Variable | Default | Description |
| --- | --- | --- |
| `VK_TUNING_PACER` | `1` | Set to `0` or `off` to disable the VRR frame pacer |
| `VK_TUNING_PACE_MIN_VRR_HZ` | `0` | Override your display's minimum VRR refresh rate in Hz (`0` = auto-detect) |
| `VK_TUNING_PACE_SPIN_US` | `350` | Fine-grained spin window in µs for precise wake timing (`0` disables spinning) |
| `VK_TUNING_PACE_HEADROOM_US` | `0` | Manual display/compositor headroom in µs (`0` = automatic) |

### Memory Pool & Sparse Cache

| Variable | Default | Description |
| --- | --- | --- |
| `VK_TUNING_QUARANTINE_MB` | `2048` | VRAM budget (MB) for pooled memory reuse |
| `VK_TUNING_RETAINED_MB` | `2048` | VRAM budget (MB) for deferred sparse unbinds |
| `VK_TUNING_IGNORE_ZERO_INIT` | `0` | Set to `1` to pool and reuse zero-initialized VRAM allocations (experimental; may improve hit rates in some games) |
| `VK_TUNING_DEFER_UNBIND` | `1` | Set to `0` to disable deferred sparse unbinds and redundant-bind filtering |
| `VK_TUNING_RESOURCE_CACHE` | `1` | Set to `0` to disable reusing destroyed sparse images and buffers |
| `VK_TUNING_RESOURCE_CACHE_MAX` | `512` | Maximum number of cached sparse resources |

### Logging & Statistics

| Variable | Default | Description |
| --- | --- | --- |
| `VK_TUNING_LOG` | `1` | Print startup summary and final stats to `stderr` |
| `VK_TUNING_STATS` | `1` | Write periodic stats lines to `VK_TUNING_STATS_FILE` |
| `VK_TUNING_STATS_FILE` | `/tmp/vkLayer_tuning_stats.log` | Path to the stats log file |
| `VK_TUNING_STATS_EVERY_FRAMES` | `100` | Frames between stats log entries (`0` = log on exit only) |

## Reading the Stats Log

When `VK_TUNING_STATS=1`, each line in `/tmp/vkLayer_tuning_stats.log` is split into four sections separated by `|`:

- **`mem.*`** — VRAM allocation pooling (pool hits, reused MB, current/peak pool size, evictions).
- **`sparse.*`** — Sparse binding cache activity (skipped/filtered binds, deferred unbinds, batched releases).
- **`res.*`** — Sparse image and buffer cache hits.
- **`pace.*`** — VRR frame pacer telemetry (actual/target FPS, GPU busy %, frame time average/P99/jitter, VRR range, missed targets).
