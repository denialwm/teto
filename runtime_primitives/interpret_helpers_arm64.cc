// Modified by the Droidloom contributors in 2026; see Git history and NOTICE.

/*
 * Copyright (C) 2026 utzcoz
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "berberis/runtime_primitives/interpret_helpers.h"

#include <signal.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>

#include "berberis/base/checks.h"
#include "berberis/base/tracing.h"
#include "berberis/guest_state/guest_addr.h"

namespace berberis {

void UndefinedInsn(GuestAddr pc) {
  auto* addr = ToHostAddr<const uint32_t>(pc);
  // ARM64 instructions are always 4 bytes.
  uint32_t code;
  memcpy(&code, addr, sizeof(code));
  TRACE_AND_ALOGE("Undefined arm64 instruction 0x%" PRIx32 " at %p", code, addr);
#ifdef __GLIBC__
  // Our old 2.17 glibc has a bug resulting in raise() failing after any CLONE_VM.
  // Work around by calling tgkill directly.
  pid_t pid = syscall(__NR_getpid);
  pid_t tid = syscall(__NR_gettid);
  syscall(SYS_tgkill, pid, tid, SIGILL);
#else
  raise(SIGILL);
#endif
}

void BreakpointInsn(GuestAddr pc) {
  // Supply architectural siginfo at the kernel boundary, not only when we
  // dispatch the guest handler: a ptrace observer sees the signal before that
  // dispatch. raise()/tgkill() instead expose SI_QUEUE/SI_TKILL and sender IDs
  // in the union where a breakpoint's faulting guest address belongs.
  // Linux permits a thread to send kernel-style siginfo to itself. Use fresh
  // syscall IDs (also after guest fork/clone), targeting this exact thread.
  auto* addr = ToHostAddr<const uint32_t>(pc);
  uint32_t code;
  memcpy(&code, addr, sizeof(code));
  TRACE("BRK arm64 instruction 0x%" PRIx32 " at %p -> SIGTRAP", code, addr);
  pid_t pid = syscall(__NR_getpid);
  pid_t tid = syscall(__NR_gettid);
  siginfo_t info {};
  info.si_signo = SIGTRAP;
  info.si_code = TRAP_BRKPT;
  info.si_addr = ToHostAddr<void>(pc);
  CHECK_EQ(syscall(__NR_rt_tgsigqueueinfo, pid, tid, SIGTRAP, &info), 0);
}

}  // namespace berberis
