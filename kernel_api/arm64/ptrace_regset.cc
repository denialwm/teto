// Copyright 2026 The Droidloom Authors
// SPDX-License-Identifier: Apache-2.0

#include "ptrace_regset.h"

#include <elf.h>
#include <signal.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>

#include "berberis/base/tracing.h"
#include "berberis/guest_state/guest_state.h"
#include "native_bridge_support/guest_state_accessor/accessor.h"

#if defined(__x86_64__)
#include <sys/user.h>
#if defined(__BIONIC__)
#include "bionic/tls_defines.h"
static_assert(TLS_SLOT_NATIVE_BRIDGE_GUEST_STATE == 10);
#endif

namespace berberis {
namespace {

// Bionic's x86_64 native-bridge slot, also consumed by debuggerd. The target
// must publish a valid ARM64 guest-state header; native x86 registers never
// escape through this API. Host tests temporarily publish this slot in their
// own stopped child, restoring it before the child executes again.
constexpr uintptr_t kGuestStateTlsOffset = 10 * sizeof(uintptr_t);
constexpr uint64_t kNzcvMask = 0xf0000000;

struct Arm64UserRegs {
  uint64_t x[31];
  uint64_t sp;
  uint64_t pc;
  uint64_t pstate;
};
static_assert(sizeof(Arm64UserRegs) == 272);
static_assert(sizeof(CPUState) % sizeof(uintptr_t) == 0);

int Error(int error) {
  errno = error;
  return -1;
}

// Access the caller's buffers through the kernel so bad guest pointers return
// EFAULT rather than taking down the translator. Never use these for the
// tracee: every remote access below retains ptrace's ownership/stop checks.
bool CopyCaller(bool write, void* caller, void* local, size_t size) {
  if (size == 0) return true;
  iovec local_iov {local, size};
  iovec caller_iov {caller, size};
  // Guest clone can bypass libc's PID-cache maintenance.
  pid_t caller_pid = syscall(__NR_getpid);
  // syscall is variadic: the sixth kernel argument is loaded as a full word
  // from the x86_64 stack. Plain int 0 can leave its upper half uninitialized
  // in Bionic builds, making process_vm_* reject nonzero flags with EINVAL.
  long result = syscall(write ? __NR_process_vm_writev : __NR_process_vm_readv,
                        caller_pid, &local_iov, 1UL, &caller_iov, 1UL, 0UL);
  if (result == static_cast<long>(size)) return true;
  int error = result < 0 ? errno : EFAULT;
  TRACE("ARM64 ptrace caller copy failed: write=%d pid=%d address=%p bytes=%zu result=%ld errno=%d",
        write, caller_pid, caller, size, result, error);
  errno = error;
  return false;
}

bool ReadRemote(pid_t tid, uintptr_t address, void* buffer, size_t size) {
  if (address > UINTPTR_MAX - size) {
    errno = EIO;
    return false;
  }
  auto* out = static_cast<uint8_t*>(buffer);
  while (size) {
    uintptr_t word;
    uintptr_t aligned = address & ~(sizeof(word) - 1);
    size_t offset = address - aligned;
    size_t count = std::min(size, sizeof(word) - offset);
    // Raw syscall convention distinguishes a valid all-ones word from error.
    if (syscall(__NR_ptrace, PTRACE_PEEKDATA, tid, aligned, &word) != 0) {
      int error = errno;
      TRACE("ARM64 ptrace state read failed: tid=%d address=0x%llx errno=%d",
            tid, static_cast<unsigned long long>(aligned), error);
      errno = error;
      return false;
    }
    memcpy(out, reinterpret_cast<uint8_t*>(&word) + offset, count);
    out += count;
    address += count;
    size -= count;
  }
  return true;
}

uint64_t GuestPstate(uint16_t flags) {
  return ((flags & CPUState::kFlagNegative) ? 1ULL << 31 : 0) |
         ((flags & CPUState::kFlagZero) ? 1ULL << 30 : 0) |
         ((flags & CPUState::kFlagCarry) ? 1ULL << 29 : 0) |
         ((flags & CPUState::kFlagOverflow) ? 1ULL << 28 : 0);
}

uint16_t HostFlags(uint64_t pstate) {
  return ((pstate & (1ULL << 31)) ? CPUState::kFlagNegative : 0) |
         ((pstate & (1ULL << 30)) ? CPUState::kFlagZero : 0) |
         ((pstate & (1ULL << 29)) ? CPUState::kFlagCarry : 0) |
         ((pstate & (1ULL << 28)) ? CPUState::kFlagOverflow : 0);
}

}  // namespace

int PtraceRegsetForGuestArm64(int request, pid_t tid, void* note_type, void* guest_iov) {
  // Start with a kernel ptrace operation: preserve ESRCH for a nonexistent,
  // running, or not-owned tracee even when the caller's iovec is also invalid.
  user_regs_struct host {};
  if (syscall(__NR_ptrace, PTRACE_GETREGS, tid, nullptr, &host) != 0) {
    int error = errno;
    TRACE("ARM64 ptrace host-register query failed: tid=%d errno=%d", tid, error);
    return Error(error);
  }
  iovec iov {};
  if (!CopyCaller(false, guest_iov, &iov, sizeof(iov))) return -1;
  if (reinterpret_cast<uintptr_t>(note_type) != NT_PRSTATUS || iov.iov_len % 8 != 0) {
    TRACE("unsupported ARM64 ptrace regset: request=0x%x note=%p length=%zu",
          request, note_type, iov.iov_len);
    return Error(EINVAL);
  }

  // A BRK interpreter slow path has fully materialized CPUState. Arbitrary
  // asynchronous/JIT/syscall stops do not, and must not return stale GPRs.
  // The host syscall identifies the precise stop even after SETREGSET changes
  // guest PC. Requiring cpu.insn_addr == si_addr would break read-after-write.
  siginfo_t info {};
  if (syscall(__NR_ptrace, PTRACE_GETSIGINFO, tid, nullptr, &info) != 0) return -1;
  if (info.si_signo != SIGTRAP || info.si_code != TRAP_BRKPT ||
      host.orig_rax != __NR_rt_tgsigqueueinfo || host.rdx != SIGTRAP ||
      host.rsi != static_cast<uint64_t>(tid)) {
    TRACE("ARM64 ptrace regset unavailable at this stop: tid=%d signal=%d code=%d syscall=%llu",
          tid, info.si_signo, info.si_code, static_cast<unsigned long long>(host.orig_rax));
    return Error(EIO);
  }
  uint32_t instruction;
  if (!ReadRemote(tid, reinterpret_cast<uintptr_t>(info.si_addr), &instruction,
                  sizeof(instruction))) return -1;
  if ((instruction & 0xffe0001f) != 0xd4200000) return Error(EIO);

  uintptr_t header_address;
  NativeBridgeGuestStateHeader header {};
  if (host.fs_base > UINTPTR_MAX - kGuestStateTlsOffset) return Error(EIO);
  if (!ReadRemote(tid, host.fs_base + kGuestStateTlsOffset, &header_address,
                  sizeof(header_address)) ||
      !ReadRemote(tid, header_address, &header, sizeof(header))) return -1;
  if (header.signature != NATIVE_BRIDGE_GUEST_STATE_SIGNATURE ||
      header.native_bridge_host_arch != NATIVE_BRIDGE_ARCH_X86_64 ||
      header.native_bridge_guest_arch != NATIVE_BRIDGE_ARCH_ARM64 ||
      header.guest_state_data_size < sizeof(ThreadState)) {
    TRACE("ARM64 ptrace invalid state header: signature=0x%llx host=%u guest=%u size=%zu",
          static_cast<unsigned long long>(header.signature), header.native_bridge_host_arch,
          header.native_bridge_guest_arch, header.guest_state_data_size);
    return Error(EIO);
  }
  uintptr_t state = reinterpret_cast<uintptr_t>(header.guest_state_data);
  if (state > UINTPTR_MAX - sizeof(ThreadState) || state % alignof(ThreadState) != 0) {
    return Error(EIO);
  }
  GuestThreadResidence residence;
  if (!ReadRemote(tid, state + offsetof(ThreadState, residence), &residence,
                  sizeof(residence))) return -1;
  if (residence != kOutsideGeneratedCode) {
    TRACE("ARM64 ptrace state not materialized: residence=%d", static_cast<int>(residence));
    return Error(EIO);
  }
  CPUState cpu;
  if (!ReadRemote(tid, state + offsetof(ThreadState, cpu), &cpu, sizeof(cpu))) return -1;

  Arm64UserRegs regs {};
  memcpy(regs.x, cpu.x, sizeof(regs.x));
  regs.sp = cpu.sp;
  regs.pc = cpu.insn_addr;
  regs.pstate = GuestPstate(cpu.flags);
  iov.iov_len = std::min(iov.iov_len, sizeof(regs));
  if (request == PTRACE_GETREGSET) {
    if (!CopyCaller(true, iov.iov_base, &regs, iov.iov_len)) return -1;
  } else {
    if (!CopyCaller(false, iov.iov_base, &regs, iov.iov_len)) return -1;
    // Only NZCV/EL0t are currently represented. Do not silently promise PSTATE
    // features (single-step, privileged modes, etc.) that the runtime lacks.
    if (regs.pstate & ~kNzcvMask) return Error(EINVAL);
    CPUState updated;
    memcpy(&updated, &cpu, sizeof(cpu));
    memcpy(updated.x, regs.x, sizeof(regs.x));
    updated.sp = regs.sp;
    updated.insn_addr = regs.pc;
    updated.flags = (cpu.flags & ~kFlagsNZCVMask) | HostFlags(regs.pstate);
    for (size_t offset = 0; offset < sizeof(cpu); offset += sizeof(uintptr_t)) {
      uintptr_t before, after;
      memcpy(&before, reinterpret_cast<uint8_t*>(&cpu) + offset, sizeof(before));
      memcpy(&after, reinterpret_cast<uint8_t*>(&updated) + offset, sizeof(after));
      if (before != after &&
          syscall(__NR_ptrace, PTRACE_POKEDATA, tid,
                  state + offsetof(ThreadState, cpu) + offset, after) != 0) return -1;
    }
  }
  // Linux updates only iov_len, and only following a successful transfer.
  if (!CopyCaller(true, reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(guest_iov) +
                                                offsetof(iovec, iov_len)),
                  &iov.iov_len, sizeof(iov.iov_len))) return -1;
  TRACE("ARM64 ptrace regset: request=0x%x tid=%d bytes=%zu pc=0x%llx",
        request, tid, iov.iov_len, static_cast<unsigned long long>(regs.pc));
  return 0;
}

}  // namespace berberis

#else
namespace berberis {
int PtraceRegsetForGuestArm64(int, pid_t, void*, void*) {
  errno = EOPNOTSUPP;
  return -1;
}
}  // namespace berberis
#endif
