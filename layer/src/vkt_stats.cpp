// vkt_stats.cpp -- structured per-subsystem statistics line (mem.*, sparse.*, res.*, pace.*).
#include "vkt_device.h"

#include <atomic>
#include <cstdint>
#include <format>
#include <fstream>
#include <string>
#include <string_view>

#include "vkt_util.h"

namespace vktuning {

namespace {

std::string formatCacheStats(const DeviceState& ds) {
    const Stats& st = ds.stats;
    uint64_t memAllocs = 0;
    uint64_t memFrees = 0;
    uint64_t sparseCalls = 0;
    uint64_t sparseSubmitted = 0;
    uint64_t sparseSkipped = 0;
    uint64_t sparseFastPath = 0;
    uint64_t sparseOpsDropped = 0;
    uint64_t sparseOpsIn = 0;
    for (const HotStatStripe& s : st.hot) {
        memAllocs += loadRelaxed(s.memAllocs);
        memFrees += loadRelaxed(s.memFrees);
        sparseCalls += loadRelaxed(s.sparseCalls);
        sparseSubmitted += loadRelaxed(s.sparseSubmitted);
        sparseSkipped += loadRelaxed(s.sparseSkipped);
        sparseFastPath += loadRelaxed(s.sparseFastPath);
        sparseOpsDropped += loadRelaxed(s.sparseOpsDropped);
        sparseOpsIn += loadRelaxed(s.sparseOpsIn);
    }
    const uint64_t relOps = loadRelaxed(st.sparseRelOps);
    const uint64_t relTiles = loadRelaxed(st.sparseRelTiles);
    const uint64_t relCoalesced = subSat(relTiles, relOps);
    return std::format(
        "mem.allocs={} mem.uncacheable={} mem.frees={} mem.poolHits={} "
        "mem.poolBestFit={} mem.poolHitMB={} "
        "mem.pooled={} mem.evicted={} mem.evictedMB={} mem.evictBatches={} "
        "mem.evictMulti={} mem.evictMaxBatch={} mem.evictDeferred={} mem.oomRetries={} "
        "mem.poolMB={} mem.poolPeakMB={} mem.hostHits={} mem.hostMB={} "
        "mem.hostPeakMB={} mem.maps={} mem.mapHits={} mem.unmapSkip={} | "
        "sparse.calls={} sparse.submitted={} sparse.skipped={} sparse.fastPath={} "
        "sparse.opsIn={} sparse.opsDropped={} sparse.opsCoalesced={} "
        "sparse.unbindsDeferred={} sparse.relBatches={} sparse.relTiles={} "
        "sparse.relOps={} sparse.relCoalesced={} sparse.relDeferred={} sparse.relMB={} "
        "sparse.relWaits={} sparse.compactions={} sparse.retainedMB={} "
        "sparse.retainedPeakMB={} sparse.relPending={} | "
        "res.creates={} res.destroys={} res.cacheHits={} res.destroyDeferred={} "
        "res.trackerMissing={} res.trackerInvalidations={} | "
        "sync.fenceCreates={} sync.fenceHits={} sync.fencePooled={}",
        memAllocs, loadRelaxed(st.memUncacheable), memFrees, loadRelaxed(st.memPoolHits),
        loadRelaxed(st.memPoolBestFit), loadRelaxed(st.memPoolHitBytes) >> 20u,
        loadRelaxed(st.memPooled), loadRelaxed(st.memEvicted),
        loadRelaxed(st.memEvictedBytes) >> 20u, loadRelaxed(st.memEvictBatches),
        loadRelaxed(st.memEvictMulti), loadRelaxed(st.memEvictMaxBatch),
        loadRelaxed(st.memEvictDeferred), loadRelaxed(st.memOomRetries),
        loadRelaxed(ds.mem.quarantineBytes) >> 20u, loadRelaxed(st.memPoolPeakBytes) >> 20u,
        loadRelaxed(st.memHostPoolHits), loadRelaxed(ds.mem.hostPoolBytes) >> 20u,
        loadRelaxed(st.memHostPeakBytes) >> 20u, loadRelaxed(st.memMaps),
        loadRelaxed(st.memMapHits), loadRelaxed(st.memUnmapSkipped), sparseCalls, sparseSubmitted,
        sparseSkipped, sparseFastPath, sparseOpsIn, sparseOpsDropped,
        loadRelaxed(st.sparseOpsCoalesced), loadRelaxed(st.sparseUnbindsDeferred),
        loadRelaxed(st.sparseRelBatches), relTiles, relOps, relCoalesced,
        loadRelaxed(st.sparseRelDeferred), loadRelaxed(st.sparseRelBytes) >> 20u,
        loadRelaxed(st.sparseRelWaits), loadRelaxed(st.sparseCompactions),
        loadRelaxed(ds.sparse.retainedBytesAtomic) >> 20u,
        loadRelaxed(st.sparseRetainedPeakBytes) >> 20u, loadRelaxed(ds.sparse.pendingReleaseCount),
        loadRelaxed(st.resCreates), loadRelaxed(st.resDestroys), loadRelaxed(st.resCacheHits),
        loadRelaxed(st.resDestroyDeferred), loadRelaxed(st.resTrackerMissing),
        loadRelaxed(st.resTrackerInvalidations), loadRelaxed(st.fenceCreates),
        loadRelaxed(st.fencePoolHits), loadRelaxed(st.fencePooled));
}

void appendPacerStats(const DeviceState& ds, const PacerStatsSnapshot& ps, std::string& out) {
    out += std::format(
        " | pace.fps={:.2f} pace.targetFps={:.2f} pace.gpuBusy={:.1f}% pace.gpuActive={:.3f}ms "
        "pace.gpuQueueDelay={}us pace.ftAvg={:.3f}ms pace.ftP99={:.3f}ms pace.ftMax={:.3f}ms "
        "pace.ftJitter={}us pace.workAvg={:.3f}ms pace.workEnv={:.3f}ms pace.headroom={:.3f}ms "
        "pace.scanErr={}us pace.compBias={}us pace.jitDelay={:.3f}ms pace.spinTail={}us "
        "pace.depth={} pace.vrr={} pace.vrrHz={:.0f}-{:.0f} pace.btr={} pace.missed={} "
        "pace.reanchors={}",
        ps.actualFps, ps.targetFps, ps.gpuBusyPct, toMsF64(ps.gpuActiveAvg),
        toUsI64(ps.gpuQueueDelay), toMsF64(ps.ftAvg), toMsF64(ps.ftP99), toMsF64(ps.ftMax),
        toUsI64(ps.ftJitter), toMsF64(ps.gpuWorkAvg), toMsF64(ps.workEnvelope),
        toMsF64(ps.compositorHeadroom), toUsI64(ps.scanErrAvg), toUsI64(ps.compositorBias),
        toMsF64(ps.jitDelayAvg), toUsI64(ps.spinTail), ps.pipelineDepth, ps.vrrActive ? 1 : 0,
        ps.minVrrHz, ps.maxVrrHz, ps.btrActive ? 1 : 0, ps.missedTargets, ps.reanchors);
    const uint64_t tsDropped = ds.pacer.gpuTracker.droppedSubmits();
    if (tsDropped > 0) out += std::format(" pace.tsDropped={}", tsDropped);
}

// Appends one line; failures are ignored.  The frame number orders lines, so no clock is read.
void appendStatsFile(const DeviceState& ds, uint64_t frame, std::string_view line) {
    if (!ds.cfg.log.statsFile || ds.cfg.log.statsFilePath.empty()) return;
    std::ofstream f(ds.cfg.log.statsFilePath, std::ios::app);
    if (!f) return;
    f << std::format("pid={} vkdevice={:#x} frame={} {}\n", currentPid(), keyOf(ds.device), frame,
                     line);
}

} // namespace

// Called at device exit and every cfg.log.statsEveryFrames presents.
void deviceReport(DeviceState& ds) {
    std::string line = formatCacheStats(ds);
    if (const auto ps = dGetPacerStats(ds)) appendPacerStats(ds, *ps, line);
    const uint64_t frame = loadRelaxed(ds.frames);
    logMsg(ds.cfg, "stats: frame={} {}", frame, line);
    appendStatsFile(ds, frame, line);
}

} // namespace vktuning
