# The hypervisor backend

On Windows the console's CPU can run the guest's own x86 code natively,
through the Windows Hypervisor Platform (WHPX). The interpreter and the
JIT stay the reference and run the boot code; the hypervisor takes over
once the CPU is in protected mode with paging on (the kernel), and runs
everything from then on, unless breakpoints are armed (the debugger then
uses the interpreter). It is on by default where the host offers it
(`xbox run`: `--hv` insists on it, `--no-hv` turns it off).

## Crates

- **`crates/hv` (`xbox-hv`)** wraps WHPX: a partition with one virtual
  processor, page-aligned guest memory (`GuestMemory`), mapping and
  unmapping guest-physical ranges, the processor's state (`VcpuState`:
  registers, segments with their attributes, descriptor tables, control
  and debug registers, x87, SSE, SYSENTER), running it, interrupt
  injection and interrupt windows, and Windows' instruction emulator
  (`WinHvEmulation.dll`) for the accesses that exit, which it turns into
  calls on a safe `Devices` trait. Its `whp.rs` is the only `unsafe` code
  (foreign calls over raw memory, approved by the owner for speed), each
  block with its reason.
- **`crates/system/src/hv.rs`** is the console's side: the run loop, the
  conversion between the CPU model's `Arch` (`xbox_cpu::Arch`, everything
  a program can see) and `VcpuState`, and the machine as `Devices`.

## How it runs

- **Memory.** The console's RAM is page-aligned host memory
  (`crates/system/src/ram.rs`), mapped into the partition at 0 and again
  at the NV2A's aperture (`0xF000_0000`): the guest, the devices and the
  renderer share it. Everything else (device registers, flash) exits, and
  the emulator does the access on the machine's bus.
- **Time.** The console's time advances by the host time the guest
  actually runs, at 733.33 MHz; it stands still while an exit is handled,
  as it does while the interpreter runs a device access. A run the alarm
  ended is charged the slice it was given; one an exit ended, its time
  less what entering and leaving the partition costs (10 to 30 µs a round
  trip, a running average), at most 20 µs, plus half a microsecond, about
  a real PCI register access: the host's noise (another thread on the
  core, a hot laptop's clock) never reaches the guest's time. (Charged in full, it made the
  kernel's GPU interrupt work, which polls the GPU's registers hundreds
  of times, run past the next vblank, and the dashboard lost most of its
  frames.) A thread cancels the run at the next device deadline (the
  PIT, vblank, APU frames); it spins while the guest runs, since sleeps
  are only as precise as Windows' timer resolution (up to 15.6 ms). A
  halted guest skips to the next event.
- **Idle.** The Xbox kernel never halts: its idle loop spins (`sti; nop;
  nop; cli`, then looks for work), and the dashboard polls memory for
  what its vblank interrupt will change. A run that reaches its deadline
  with the general registers as the last such run left them, and EIP
  within 64 bytes (the alarm stops the idle loop at any of its seven
  instructions), is such a wait, and the time goes straight to the next
  event, as the JIT's idle skip does (`--no-idle-skip` turns it off).
  While the guest idles, a run gets about 20 µs, not the whole way to the
  deadline: enough to see whether an interrupt gave it work. Before
  these, the idle loop took more than half of the dashboard's run time. So does a device poll: the same
  instruction reading the same register 16 times in a row with nothing
  between. The dashboard's DirectSound code waits for space in the APU's
  FIFO, which only grows at its 0.67 ms frames; each poll is an exit
  costing 10 to 30 µs of the host's time and half a microsecond of the
  guest's, so one frame's wait took over a thousand exits, and runs lost
  stretches of frames.
- **Interrupts** from the PIC are injected when the guest can take them
  (IF set, no interrupt shadow, or halted) and no injected one is still
  waiting (overwriting it would lose it, with the PIC keeping it in
  service); otherwise the partition is asked for an interrupt window.
  The NV2A's and the APU's inputs are level triggered, as on the chipset:
  an event raised while the line is already high would be lost on an
  edge-triggered input, which the native guest's timing makes common.
- **Caching.** The guest's MTRR writes exit to the CPU model, so the
  processor's own MTRRs would stay off (everything uncached); they are
  set to write-back for all memory.
- **CPUID, RDMSR/WRMSR and RDTSC** exit and are answered by the CPU model:
  the Pentium III's CPUID, its MSRs, and a time stamp counter that follows
  the console's time.
- **The renderer's results.** The NV2A's renderer keeps the results of
  draws on the GPU until something needs them. The pages it holds are
  unmapped from the partition (`Raster::held`); if the guest touches one,
  everything is brought back into RAM, the pages are mapped again, and the
  instruction runs again. (Bringing everything back before every run
  instead read back 959 MiB a second in the BIOS dashboard.)
- **Leaving it.** At the end of each `Xbox::run` the state goes back to
  the CPU model (`Cpu::set_arch`) and RAM is marked changed, so save
  states, the debugger, screenshots and compiled code see what the guest
  did.

VT-x refuses an unusable task register in protected mode, which is what TR
is until the kernel loads one; a busy 32-bit TSS stands in until then.

- **Answers that came too soon.** Devices answer in the same exit as
  the access that asked, and the interrupt is injected before the guest
  runs another instruction. The APU reported a stopped voice that way,
  while DirectSound marks the voice as stopping only after sending the
  command: its interrupt found nothing to clear, DirectSound then waited
  for ever at raised IRQL, the NV2A's deferred work never ran and the
  dashboard froze after a few frames, in one run out of three. The voice
  processor now reports stops at its next frame, as the hardware does.

## Speed

Headless runs print vblanks a second and the pictures the game finished
(`Nv2a::presented`: the 3D flip counter's increments): with idle skipping,
vblanks alone say little about a game's frame rate. The window's title
shows the pictures as its fps.


The BIOS dashboard from the same save state, three emulated seconds, on a
6-core laptop (i7-8750H): the JIT presents every frame at 11.5 real fps;
the hypervisor presents every frame too, at 21–22 real fps. The guest's own code is then about a tenth of the emulation
thread; the NV2A's command processing and the renderer are the rest. A
cold boot to the boot animation runs at about 38 fps.

## Tests

`crates/hv/tests/run.rs` runs real guest code (a port write and a device
write through the emulator, CPUID, HLT); `crates/system/tests/hypervisor.rs`
runs a paged protected-mode program on the interpreter and on the
hypervisor and compares RAM, the POST code and the registers. Both skip
where there is no hypervisor.
