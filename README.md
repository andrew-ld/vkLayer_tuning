# vkLayer_tuning

A Linux Vulkan layer for smoothing frame pacing on VRR displays, cutting memory and streaming stutters, and displaying a toggleable performance HUD.

## Features

- **Dynamic VRR Frame Pacer:** Adapts frame delivery to GPU load and your display's VRR range to smooth frametimes and keep latency low. Automatically steps aside when VRR is off or unsupported.
- **VRAM & Host Staging Pools:** Reuses freed GPU and host-visible staging allocations instead of hitting the driver allocator on every streaming or upload spike.
- **Persistent CPU Mappings:** Keeps frequently mapped host-visible buffers mapped in the background so repeated map/unmap cycles skip kernel work.
- **Fence Handle Pool:** Resets and recycles transient synchronization fences instead of repeatedly creating and destroying them.
- **Sparse Streaming Cache:** Drops redundant sparse binds, defers unbinds, and reuses recently destroyed sparse textures and buffers automatically when a game uses sparse resources.
- **Performance HUD:** Transparent overlay showing FPS, target FPS, frametimes (avg, P99, max, jitter), pacer status, and live hit rates for the memory, host, CPU mapping, sparse, resource, and fence caches. Starts hidden and toggles with `F11` on Wayland.

## Requirements

- **Runtime:**
  - Linux (x86-64) with a Vulkan 1.3+ driver
  - VRR-capable display and compositor (for the frame pacer)
  - Wayland session (for the keyboard HUD toggle)
  - `pangocairo`, `shaderc`, and `wayland-client`
- **Build:**
  - CMake 3.20+, GCC or Clang with C++23 support, and `pkg-config`
  - Development packages for Vulkan, `xxhash`, `pangocairo`, `shaderc`, and `wayland-client`

## Build & Install

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build --prefix "$HOME/.local"
```

## Usage

Once installed to `~/.local`, the Vulkan loader picks up the layer automatically:

```sh
VK_INSTANCE_LAYERS=vkLayer_tuning ./game
```

Steam launch options:

```sh
VK_INSTANCE_LAYERS=vkLayer_tuning %command%
```

Run directly from the build tree without installing:

```sh
VK_ADD_LAYER_PATH="$PWD/build" VK_INSTANCE_LAYERS=vkLayer_tuning ./game
```

Press `F11` in-game to show or hide the HUD (change the key with `VK_TUNING_HUD_KEY`).

To bypass the layer without changing launch options:

```sh
VK_TUNING_DISABLE=1 ./game
```

## Configuration

All environment variables are optional. Booleans accept `1`/`true` or `0`/`false`.

### General

| Variable | Default | Description |
| --- | --- | --- |
| `VK_TUNING_DISABLE` | `0` | Disable the entire layer |

### HUD

| Variable | Default | Description |
| --- | --- | --- |
| `VK_TUNING_HUD` | `1` | Enable or disable the HUD overlay |
| `VK_TUNING_HUD_KEY` | `87` | Linux keycode to toggle the HUD (`87` = `F11`, `88` = `F12`, `68` = `F10`) |
| `VK_TUNING_HUD_REFRESH_MS` | `200` | Refresh interval in milliseconds (`33`–`2000`) |
| `VK_TUNING_HUD_OPACITY` | `1.0` | Background opacity (`0.0`–`1.0`) |

### Frame Pacer

| Variable | Default | Description |
| --- | --- | --- |
| `VK_TUNING_PACER` | `1` | Enable or disable the VRR frame pacer |
| `VK_TUNING_PACE_MIN_VRR_HZ` | `0` | Override minimum VRR refresh rate in Hz (`0` = auto-detect) |
| `VK_TUNING_PACE_SPIN_US` | `350` | Wake-timing spin window in µs (`0` disables spinning) |
| `VK_TUNING_PACE_HEADROOM_US` | `0` | Manual display/compositor headroom in µs (`0` = automatic) |

### Memory, Sparse Cache & Sync

| Variable | Default | Description |
| --- | --- | --- |
| `VK_TUNING_QUARANTINE_MB` | `2048` | VRAM budget (MB) for pooled memory reuse |
| `VK_TUNING_RETAINED_MB` | `2048` | VRAM budget (MB) for deferred sparse unbinds |
| `VK_TUNING_HOST_POOL` | `1` | Enable host-visible staging pool and persistent CPU mappings |
| `VK_TUNING_HOST_POOL_MB` | `256` | Budget (MB) for pooled host-visible staging memory |
| `VK_TUNING_FENCE_POOL` | `1` | Enable fence handle pooling |
| `VK_TUNING_FENCE_POOL_MAX` | `256` | Maximum number of pooled fence handles |
| `VK_TUNING_IGNORE_ZERO_INIT` | `0` | Pool zero-initialized VRAM allocations (experimental) |
| `VK_TUNING_DEFER_UNBIND` | `1` | Enable deferred sparse unbinds and redundant-bind filtering |
| `VK_TUNING_RESOURCE_CACHE` | `1` | Reuse recently destroyed sparse images and buffers |
| `VK_TUNING_RESOURCE_CACHE_MAX` | `512` | Maximum number of cached sparse resources |

### Logging & Stats

| Variable | Default | Description |
| --- | --- | --- |
| `VK_TUNING_LOG` | `1` | Print startup summary and final stats to `stderr` |
| `VK_TUNING_STATS` | `1` | Write periodic stats to `VK_TUNING_STATS_FILE` |
| `VK_TUNING_STATS_FILE` | `/tmp/vkLayer_tuning_stats.log` | Stats log file path |
| `VK_TUNING_STATS_EVERY_FRAMES` | `100` | Frames between stats entries (`0` = log on exit only) |
