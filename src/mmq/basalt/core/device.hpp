#pragma once
// Minimal shim for vendored Basalt-Ada MMQ sources (MIT): only
// plan_sms() (stream-k split count = SM count) is used by mmq_host.cu.
#include <cuda_runtime.h>

namespace basalt::core {

inline int plan_sms(int id) {
    int v = 1;
    cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, id);
    return v;
}

}  // namespace basalt::core
