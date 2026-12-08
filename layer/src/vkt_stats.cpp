// vkt_stats.cpp -- structured per-subsystem statistics line (mem.*, sparse.*, res.*, pace.*).
#include "vkt_device.h"

#include <atomic>
#include <cstdint>
#include <cstdio>

#include "vkt_util.h"

namespace vktuning {

namespace {

int formatCacheStats(const DeviceState* ds, char* out, size_t n) {
    const Stats& st = ds->stats;
    uint64_t memAllocs = 0, memFrees = 0, sparseCalls = 0, sparseSubmitted = 0;
    uint64_t sparseSkipped = 0, sparseFastPath = 0, sparseOpsDropped = 0, sparseOpsIn = 0;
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
    return snprintf(
        out, n,
        "mem.allocs=%llu mem.uncacheable=%llu mem.frees=%llu mem.poolHits=%llu "
        "mem.poolBestFit=%llu mem.poolHitMB=%llu "
        "mem.pooled=%llu mem.evicted=%llu mem.evictedMB=%llu mem.evictBatches=%llu "
        "mem.evictMulti=%llu mem.evictMaxBatch=%llu mem.evictDeferred=%llu mem.oomRetries=%llu "
        "mem.poolMB=%llu mem.poolPeakMB=%llu mem.hostHits=%llu mem.hostMB=%llu "
        "mem.hostPeakMB=%llu mem.maps=%llu mem.mapHits=%llu mem.unmapSkip=%llu | "
        "sparse.calls=%llu sparse.submitted=%llu sparse.skipped=%llu sparse.fastPath=%llu "
        "sparse.opsIn=%llu sparse.opsDropped=%llu sparse.opsCoalesced=%llu "
        "sparse.unbindsDeferred=%llu sparse.relBatches=%llu sparse.relTiles=%llu "
        "sparse.relOps=%llu sparse.relCoalesced=%llu sparse.relDeferred=%llu sparse.relMB=%llu "
        "sparse.relWaits=%llu sparse.compactions=%llu sparse.retainedMB=%llu "
        "sparse.retainedPeakMB=%llu sparse.relPending=%llu | "
        "res.creates=%llu res.destroys=%llu res.cacheHits=%llu res.destroyDeferred=%llu "
        "res.trackerMissing=%llu res.trackerInvalidations=%llu | "
        "sync.fenceCreates=%llu sync.fenceHits=%llu sync.fencePooled=%llu",
        asUll(memAllocs), asUll(loadRelaxed(st.memUncacheable)), asUll(memFrees),
        asUll(loadRelaxed(st.memPoolHits)), asUll(loadRelaxed(st.memPoolBestFit)),
        asUll(loadRelaxed(st.memPoolHitBytes) >> 20), asUll(loadRelaxed(st.memPooled)),
        asUll(loadRelaxed(st.memEvicted)), asUll(loadRelaxed(st.memEvictedBytes) >> 20),
        asUll(loadRelaxed(st.memEvictBatches)), asUll(loadRelaxed(st.memEvictMulti)),
        asUll(loadRelaxed(st.memEvictMaxBatch)), asUll(loadRelaxed(st.memEvictDeferred)),
        asUll(loadRelaxed(st.memOomRetries)), asUll(loadRelaxed(ds->quarantineBytes) >> 20),
        asUll(loadRelaxed(st.memPoolPeakBytes) >> 20), asUll(loadRelaxed(st.memHostPoolHits)),
        asUll(loadRelaxed(ds->hostPoolBytes) >> 20), asUll(loadRelaxed(st.memHostPeakBytes) >> 20),
        asUll(loadRelaxed(st.memMaps)), asUll(loadRelaxed(st.memMapHits)),
        asUll(loadRelaxed(st.memUnmapSkipped)), asUll(sparseCalls), asUll(sparseSubmitted),
        asUll(sparseSkipped), asUll(sparseFastPath), asUll(sparseOpsIn), asUll(sparseOpsDropped),
        asUll(loadRelaxed(st.sparseOpsCoalesced)), asUll(loadRelaxed(st.sparseUnbindsDeferred)),
        asUll(loadRelaxed(st.sparseRelBatches)), asUll(relTiles), asUll(relOps),
        asUll(relCoalesced), asUll(loadRelaxed(st.sparseRelDeferred)),
        asUll(loadRelaxed(st.sparseRelBytes) >> 20), asUll(loadRelaxed(st.sparseRelWaits)),
        asUll(loadRelaxed(st.sparseCompactions)), asUll(loadRelaxed(ds->retainedBytesAtomic) >> 20),
        asUll(loadRelaxed(st.sparseRetainedPeakBytes) >> 20),
        asUll(loadRelaxed(ds->pendingReleaseCount)), asUll(loadRelaxed(st.resCreates)),
        asUll(loadRelaxed(st.resDestroys)), asUll(loadRelaxed(st.resCacheHits)),
        asUll(loadRelaxed(st.resDestroyDeferred)), asUll(loadRelaxed(st.resTrackerMissing)),
        asUll(loadRelaxed(st.resTrackerInvalidations)), asUll(loadRelaxed(st.fenceCreates)),
        asUll(loadRelaxed(st.fencePoolHits)), asUll(loadRelaxed(st.fencePooled)));
}

void formatPacerStats(const DeviceState* ds, const PacerStatsSnapshot& ps, char* out, size_t n) {
    const int wrote = snprintf(
        out, n,
        " | pace.fps=%.2f pace.targetFps=%.2f pace.gpuBusy=%.1f%% pace.gpuActive=%.3fms "
        "pace.gpuQueueDelay=%lluus pace.ftAvg=%.3fms pace.ftP99=%.3fms pace.ftMax=%.3fms "
        "pace.ftJitter=%lluus pace.workAvg=%.3fms pace.workEnv=%.3fms pace.headroom=%.3fms "
        "pace.scanErr=%lldus pace.compBias=%lldus pace.jitDelay=%.3fms pace.spinTail=%lluus "
        "pace.depth=%u pace.vrr=%d pace.vrrHz=%.0f-%.0f pace.btr=%d pace.missed=%llu "
        "pace.reanchors=%llu",
        ps.actualFps, ps.targetFps, ps.gpuBusyPct, double(ps.gpuActiveAvgNs) * 1e-6,
        asUll(ps.gpuQueueDelayNs / 1000), double(ps.ftAvgNs) * 1e-6, double(ps.ftP99Ns) * 1e-6,
        double(ps.ftMaxNs) * 1e-6, asUll(ps.ftJitterNs / 1000), double(ps.gpuWorkAvgNs) * 1e-6,
        double(ps.workEnvelopeNs) * 1e-6, double(ps.compositorHeadroomNs) * 1e-6,
        static_cast<long long>(ps.scanErrAvgNs / 1000),
        static_cast<long long>(ps.compositorBiasNs / 1000), double(ps.jitDelayAvgNs) * 1e-6,
        asUll(ps.spinTailNs / 1000), ps.pipelineDepth, int(ps.vrrActive), ps.minVrrHz, ps.maxVrrHz,
        int(ps.btrActive), asUll(ps.missedTargets), asUll(ps.reanchors));
    const uint64_t tsDropped = ds->pacer.gpuTracker.droppedSubmits();
    if (tsDropped > 0 && wrote > 0 && size_t(wrote) < n)
        snprintf(out + wrote, n - size_t(wrote), " pace.tsDropped=%llu", asUll(tsDropped));
}

// Appends one line; failures are ignored.  The frame number orders lines, so no clock is read.
void appendStatsFile(const DeviceState* ds, uint64_t frame, const char* line) {
    if (!ds->cfg.statsFile || ds->cfg.statsFilePath.empty()) return;
    FILE* f = fopen(ds->cfg.statsFilePath.c_str(), "a");
    if (!f) return;
    fprintf(f, "pid=%ld vkdevice=%p frame=%llu %s\n", currentPid(),
            static_cast<const void*>(ds->device), asUll(frame), line);
    fclose(f);
}

} // namespace

// Called at device exit and every cfg.statsEveryFrames presents.
void deviceReport(DeviceState* ds) {
    if (!ds) return;
    char line[4096];
    const int pos = formatCacheStats(ds, line, sizeof(line));
    PacerStatsSnapshot ps{};
    if (pos > 0 && size_t(pos) < sizeof(line) && dGetPacerStats(ds, &ps))
        formatPacerStats(ds, ps, line + pos, sizeof(line) - size_t(pos));
    const uint64_t frame = loadRelaxed(ds->frames);
    logMsg(ds->cfg, "stats: frame=%llu %s", asUll(frame), line);
    appendStatsFile(ds, frame, line);
}

} // namespace vktuning
