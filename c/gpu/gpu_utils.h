#pragma once

#include "gpaw_utils.h"
#include <stddef.h>

void gpaw_device_synchronize();
void gpaw_gpu_memcpy(void* dst, const void* src, size_t nbytes,
                     bool dst_is_device, bool src_is_device);
