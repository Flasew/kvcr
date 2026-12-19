// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The caller owns the non-default stream and all descriptors. Only used on
// already-claimed immutable host slots and disjoint TP4 restore destinations.
#include <cuda.h>
#include <stddef.h>

#ifndef GD35_DMA_DRAIN_PAGES
#define GD35_DMA_DRAIN_PAGES 0
#endif
#if GD35_DMA_DRAIN_PAGES && defined(GD35_NATIVE_EVENT_SPIN)
#error "Periodic DMA drains require blocking CUDA events"
#endif

_Static_assert(sizeof(CUdeviceptr) == 8 && sizeof(size_t) == 8,
               "Expected 64-bit descriptors");

CUresult gd35_restore(CUdeviceptr *src, CUdeviceptr *dst, size_t *sizes,
                      size_t n, size_t burst, CUstream stream) {
    if (!src || !dst || !sizes || !n || !stream ||
        (burst != 4 && burst != 8 && burst != 16 && burst != 32))
        return CUDA_ERROR_INVALID_VALUE;

    if (GD35_DMA_DRAIN_PAGES % burst != 0)
        return CUDA_ERROR_INVALID_VALUE;

    // The actor only releases claims *after* the final TP acknowledgement,
    // even on a short last batch. The stream still orders GPU writes.
    CUmemcpyAttributes attrs = {.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_ANY};
    size_t idx = 0;
    CUevent fences[2] = {0};
    CUresult status = CUDA_SUCCESS;
    // The optional polling path keeps the same event order and error checks.
    // Only the reader executor waits. It holds no Python GIL in this call.
    unsigned int flags = CU_EVENT_DISABLE_TIMING;
#ifndef GD35_NATIVE_EVENT_SPIN
    flags |= CU_EVENT_BLOCKING_SYNC;
#endif
    for (size_t i = 0; i < 2; ++i) {
        status = cuEventCreate(&fences[i], flags);
        if (status != CUDA_SUCCESS)
            goto cleanup;
    }
    size_t since_drain = 0;
    for (size_t start = 0, b = 0; start < n; start += burst, ++b) {
        CUevent fence = fences[b % 2];
        // A full drain waits on the most recent record. Stream order
        // covers the other event too. Start both slots afresh afterwards.
        // With one burst per drain, no second batch may enter the queue.
        if (GD35_DMA_DRAIN_PAGES && since_drain == GD35_DMA_DRAIN_PAGES) {
            status = cuEventSynchronize(fences[(b - 1) % 2]);
            if (status != CUDA_SUCCESS)
                goto cleanup;
            since_drain = 0;
        } else if (since_drain >= 2 * burst) {
            status = cuEventSynchronize(fence);
            if (status != CUDA_SUCCESS)
                goto cleanup;
        }
        size_t count = n - start < burst ? n - start : burst;
        status = cuMemcpyBatchAsync(dst + start, src + start, sizes + start,
                                    count, &attrs, &idx, 1, stream);
        if (status != CUDA_SUCCESS)
            goto cleanup;
        since_drain += count;
        status = cuEventRecord(fence, stream);
        if (status != CUDA_SUCCESS)
            goto cleanup;
    }
    // Synchronizing the last event covers both outstanding batches, on the
    // same stream. No return to the CPython interpreter between launches.
    status = cuEventSynchronize(fences[((n - 1) / burst) % 2]);
cleanup:
    for (size_t i = 0; i < 2; ++i) {
        if (fences[i]) {
            CUresult err = cuEventDestroy(fences[i]);
            if (status == CUDA_SUCCESS)
                status = err;
        }
    }
    return status;
}
