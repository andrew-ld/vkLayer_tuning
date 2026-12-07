# vkLayer_tuning

A Vulkan layer that smooths frame delivery on VRR displays, reduces VRAM allocation and streaming stutters, and provides a toggleable performance HUD.

## Features

- **Dynamic VRR Frame Pacer:** Smooths frame times and lowers latency on VRR displays by adapting to GPU load and display refresh limits. Passes through untouched when VRR is off or unsupported.
- **In-Game Performance HUD:** Overlay showing FPS, target FPS, frametime stats, GPU/pacer metrics, and memory/sparse/resource cache hit rates. Enabled by default and hidden until toggled with **`F11`** on Wayland.
- **VRAM Memory Pool:** Reuses freed GPU memory allocations to reduce stutters during asset loading and scene transitions.
- **Sparse Streaming Cache:** Filters redundant sparse binds, defers unbinds, and reuses recently destroyed sparse textures and buffers automatically when a game uses sparse resources.

## Requirements

- **Runtime:**
  - Vulkan 1.3+ driver
  - VRR-capable display and compositor (for the frame pacer)
  - Wayland session (for toggling the HUD with the keyboard)
  - `pangocairo`, `shaderc`, and `wayland-client` runtime libraries
- **Build:**
  - CMake 3.16+, a C++17 compiler, and `pkg-config`
  - Development headers/libraries for Vulkan, `xxhash`, `pangocairo`, `shaderc`, and `wayland-client`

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

**Toggle the HUD in-game:**

Press **`F11`** (configurable via `VK_TUNING_HUD_KEY`). The HUD always starts hidden so it stays out of the way until needed.

**Temporarily disable the layer:**

```sh
VK_TUNING_DISABLE=1 ./game
```

## Configuration

All environment variables are optional. Boolean flags accept `1`/`true` or `0`/`false`.

### General

| Variable | Default | Description |
| --- | --- | --- |
| `VK_TUNING_DISABLE` | `0` | Set to `1` to disable the entire layer |

### HUD Overlay

| Variable | Default | Description |
| --- | --- | --- |
| `VK_TUNING_HUD` | `1` | Set to `0` to completely disable the HUD overlay |
| `VK_TUNING_HUD_KEY` | `87` | Numeric keycode used to toggle HUD visibility (`87` = `F11`, `88` = `F12`, `68` = `F10`) |
| `VK_TUNING_HUD_REFRESH_MS` | `200` | HUD refresh interval in milliseconds (`33`–`2000`) |
| `VK_TUNING_HUD_OPACITY` | `1.0` | HUD background opacity (`0.0`–`1.0`) |

### Frame Pacer

| Variable | Default | Description |
| --- | --- | --- |
| `VK_TUNING_PACER` | `1` | Set to `0` to disable the VRR frame pacer |
| `VK_TUNING_PACE_MIN_VRR_HZ` | `0` | Override display minimum VRR refresh rate in Hz (`0` = auto-detect) |
| `VK_TUNING_PACE_SPIN_US` | `350` | Wake-timing spin window in µs (`0` disables spinning) |
| `VK_TUNING_PACE_HEADROOM_US` | `0` | Manual display/compositor headroom in µs (`0` = automatic) |

### Memory Pool & Sparse Cache

| Variable | Default | Description |
| --- | --- | --- |
| `VK_TUNING_QUARANTINE_MB` | `2048` | VRAM budget (MB) for pooled memory reuse |
| `VK_TUNING_RETAINED_MB` | `2048` | VRAM budget (MB) for deferred sparse unbinds |
| `VK_TUNING_IGNORE_ZERO_INIT` | `0` | Set to `1` to pool zero-initialized VRAM allocations (experimental) |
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
