// Copyright 2026 The Droidloom Authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <sys/types.h>

namespace berberis {

int PtraceRegsetForGuestArm64(int request, pid_t tid, void* note_type, void* guest_iov);

}  // namespace berberis
