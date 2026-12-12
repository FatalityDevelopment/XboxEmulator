# The CPU JIT

The Pentium III is emulated by an interpreter (`crates/cpu`), which is
the reference. The JIT compiles blocks of x86 code to host code for speed.
It is off by default (`Cpu::set_jit`, `xbox run --jit`, `xbox bench
--jit`), and it must give the same results as the interpreter: the same
registers, flags, memory, device accesses and their times, faults and
interrupts, at the same instructions. The tests in
`crates/cpu/tests/jit.rs` check this by running each program on both.

The design follows QEMU's TCG, as used by xemu: translation blocks in a
cache, chained to each other, an inline software TLB with a helper slow
path, helper calls for complex instructions, lazy condition codes known at
translation time, and translations dropped when their code is written.
xemu and QEMU are GPL and were read to learn the design. None of their
code is used here.

## Layers

- **`crates/jit` (`xbox-jit`)** is the backend, ported from the
  Ps2Emulator backend. It holds a small register-machine IR (`Op`: 64-bit
  temporaries, state slots, two memories, labels, helper calls and link
  exits) and an x86-64 emitter. It is the only crate allowed `unsafe`
  (approved by the owner), and only in `memory.rs`. That file maps
  executable memory (W^X: writable only while a block is copied in), holds
  the entry trampoline and the helper callback, and enters blocks through
  a safe API: `Arena::run(id, &mut impl Context)`. Blocks are sound by
  construction:
  - every slot is checked against the layout,
  - every memory access is masked or bounds-checked against its memory's
    size,
  - jumps stay inside the block or go through the arena's link table to
    blocks of the same layout.

  A helper call stores its arguments in a frame and calls back into Rust
  with the frame. The callback hands the `Context` to the helper, then
  derives the state and memory pointers again (lengths checked), so the
  generated code never holds a pointer across the helper's `&mut` access.
  Panics in helpers abort rather than unwind through generated code.
- **The front end, `crates/cpu/src/jit/`**:
  - `lower.rs` turns decoded instructions into `Op`s.
  - `mod.rs` is the runtime: the block cache, code-page tracking, helpers
    and the dispatch loop (`Cpu::run_jit`).

## Blocks

A block starts at an EIP and runs to the first control transfer, an
instruction it cannot compile, the end of the page, or 64 instructions.
An instruction that runs on into the next page ends its block: the whole
interpreter runs it through `EXEC`, after checking that the next page is
still mapped where it was when the block was compiled (else the block
leaves it to the interpreter), and writes to either page drop the block.
A kernel loop in the boot had one; the dispatch loop stopped there
262,000 times in the first 400 ms, and stops for code with no block went
from 451,000 to 173,000.
It is keyed by physical address and EIP, and compiled for the code
segment's limit, on the third time the dispatch loop meets its address
without a block (`COMPILE_AFTER`). Until then the interpreter runs the
code there, on to the next jump, a device access or a block's worth of
instructions. In the 400 ms boot a third of the blocks ran once and a
tenth two or three times, and compiling one costs about 40 µs, the time to
interpret a thousand instructions: the boot compiles 5,700 blocks instead
of 11,700, in 0.17 s instead of 0.39, for 160,000 more instructions
interpreted. Instructions come from the interpreter's own decoder
(`decode_op`, the decoded-instruction path). Each one is compiled in one of
three ways:

- **Inline**: MOV, LEA, the ALU group, TEST, INC/DEC, NEG/NOT, SHL/SHR/SAR
  by a constant, IMUL, MOVZX/MOVSX, SETcc, CMOVcc, PUSH/POP, Jcc, JMP,
  CALL, RET, and indirect CALL/JMP. And the common x87 instructions
  (see "x87" below): FLD and FST/FSTP of m32, m64 and ST(i), FXCH,
  FADD/FSUB/FSUBR/FMUL/FDIV/FDIVR of m32, m64 and the registers (with the
  popping forms), FCOM/FCOMP of m32, m64 and ST(i), FCOMPP, FCHS, FABS,
  FLD1, FLDZ and FNSTSW AX, each with `EXEC` behind it for the cases it
  does not handle.
  MOVQ and MOVNTQ, the MMX moves, likewise: their fast path needs CR0.EM
  and TS clear, no x87 exception pending and RAM through the fast TLB.
  LEAVE, and PREFETCHh and the hint NOPs (`0F 18`–`1F`, which touch
  nothing), are plain inline instructions.
- **Through the `EXEC` helper**, which runs the instruction on the CPU
  inside the block. This covers the other decoded-path instructions (MUL,
  DIV, rotates, shifts by CL, x87, accesses through FS or with 16-bit
  addressing), and a whitelist the whole interpreter runs from the bytes:
  - MMX and SSE,
  - BT, BSF/BSR, SHLD/SHRD, CMPXCHG, XADD, BSWAP, XCHG,
  - CDQ, CWDE, LAHF/SAHF, CLD/STD/CLC/STC/CMC, LEAVE.
- **Not at all**: the block ends before the instruction and the
  interpreter runs it. This covers I/O, string instructions, segment and
  control-register loads, CLI/STI/POPF/IRET/INT/HLT, far transfers and
  LOCK.

A block runs only where its assumptions hold, which the dispatch loop
checks before entering it:
- protected mode, ring 0, no V86 or single-step;
- no interrupt shadow, and no pending interrupt with IF set;
- CS based at 0 and 32-bit (any limit);
- DS, ES and SS flat (base 0, 4 GiB, writable, not expand-down), SS
  32-bit;
- EIP's page in the TLB and in RAM.

The instructions blocks compile cannot change any of these.

## x87

While blocks run, the x87 registers, TOP, the empty bits, the status word
and the last-instruction pointers live in slots (`slot::FPU_*`). The
dispatch loop copies them in before each block it enters, and takes them
back afterwards only if a block changed them (`FPU_DIRTY`); an `EXEC` of
an instruction that may touch them (x87, FWAIT, MMX, FXSAVE/FXRSTOR, any
`0F` instruction but the SSE ones on XMM registers only) syncs them
around the call. The selectors of the pointers are kept as "this segment
register's", resolved when they go back.

Inline x87 instructions (`jit/lower/x87.rs`) work on doubles: the
physical registers are also kept as doubles in slots (`FPU_D`), made
from the 80-bit registers when a block is entered and taken back only
for the registers a block wrote (a bit each in `FPU_D_DIRTY`), so a
register nothing inline wrote keeps all 80 bits. A load from memory
widens to a double (`Op::SingleToDouble`), arithmetic is one SSE2
operation (`Op::Float`), a store narrows (`Op::DoubleToSingle`): the
interpreter computes in doubles rounded to nearest too, so the values are
the same. Compares order the two doubles as integers (sign and magnitude
turned into two's complement, so both zeros are equal).

The fast path runs while `FPU_FAST` is set: CR0.EM and TS clear, no
exception pending and every one masked, worked out on entry and after
each `EXEC`. It keeps what programs look at (the stack, TOP and the tags,
the values, C0, C2 and C3 of compares) and, for speed over exactness,
skips the rest: it does not check the tags (a program reading an empty
register gets its old value, not the indefinite NaN), and leaves the
exception flags, C1 and the last-instruction pointers alone. Anything
else (an unmasked exception, a NaN compared, memory not in RAM through
the fast TLB) goes to `EXEC`, which runs the instruction from scratch,
saving and restoring the flag slots around the call, since x87
instructions leave EFLAGS alone and the block's flag mode must not
change. An x87 instruction that went through `EXEC` puts its operand's
page in the fast TLB after it, as the `LOAD` and `STORE` helpers do: a
page only x87 instructions read (a table of constants) otherwise never
got there.

The BIOS dashboard spends most of its CPU time in 4×4 matrix code
(FLD, FMUL, FADDP, FSTP), where the earlier fast path, which converted
between the 80-bit form and doubles at every instruction and checked
every tag, took about 1 KB of host code per guest instruction; on
doubles it went from 7.3 to 9.2 fps. The random x87 test drives every
form through both paths with well-formed stack use and compares
everything but what the fast path skips
(`Cpu::forget_x87_bookkeeping`).

## Slow paths

The slow paths of memory accesses (the helper call when the fast TLB
misses) and of inline x87 and MMX instructions (`EXEC`) are emitted after
the block's last instruction (`Lower::cold`): the fast path keeps a
conditional jump to them and they jump back. The fast paths are then
dense in the host's instruction cache; with the x87 change above, 9.4
fps became 11.2.

`XBOX_JIT_MAP=file` notes each compiled block's host address and length
and its guest EIP (and with `XBOX_JIT_MAP_CODE` its instructions), to map
a profile's samples in generated code back to guest code.

## State and flags

Blocks work on state slots: the eight registers and the lazy flags in the
interpreter's own form (`flags.rs`: operands, result and mode). The
lowering knows the mode at each point at compile time, as QEMU knows
`cc_op`. So `cmp; jz` becomes "result == 0", and `cmp; jb` becomes
"a < b". The mode is written to its slots only where the block leaves or
calls `EXEC`. The dispatch loop hands a block the CPU's flags in their
lazy form. A block that reads the flags before setting any (an `inc` at
a loop's head keeps the carry from before), whose mode is then known only
at run time, starts by turning them into their explicit form itself: a
short prologue does what `Flags::arith` does. So every block can be
chained and dispatched to.

## Memory: the softmmu

Segments are flat inside blocks, so an operand's offset is its linear
address. The TLB (`mmu.rs`) has **fast entries**, a read table and a write
table of `phys_page << 32 | linear_page | 1` per index, which blocks read
as their second memory. A fast entry is a subset of the CPU TLB entry at
its index: it covers supervisor rights only, pages of RAM only, and for
writes only pages without blocks. Whatever drops or replaces a TLB entry
also drops its fast entries.

The inline lookup compares the tag of the access's **last** byte, so an
access that crosses a page misses. A hit indexes RAM, the block's memory,
directly. A miss calls the `LOAD` or `STORE` helper. The helper translates
the address as the interpreter does (`read_linear`/`write_linear`, which
walk the page tables and set A/D bits), reaches devices through the bus,
and fills the fast entry when the page is RAM. If the access faults, the
helper notes the fault and the block leaves.

## Precise faults

As in the interpreter, an instruction does every access that can fault
before it commits anything, and does at most one memory write, as its
last access. When an access faults, the block leaves through the fault
exit for that instruction: EIP is the instruction, the flag mode is the one
before it, and the instructions that did not run are given back to the
budget. The runtime then delivers the fault with `deliver_event`, exactly
as `Cpu::step` does. A jump past the CS limit leaves before the jump (exit
kind `REDO`), and the interpreter raises the #GP.

## Time, devices and interrupts

The console's run loop (`Xbox::run`) gives `run_jit` a **budget**: the
cycles until the next device deadline (timer, vblank, audio frame). Each
block subtracts its length on entry, refuses to start if that would go
negative, and gives back what it did not run when it leaves early. So no
block passes a deadline, and events fire at the same instruction as with
the interpreter. This is QEMU's icount idea, used for exactness.

Helpers tell the bus the time of their instruction (`Bus::set_now`). After
a device access the block goes on, unless the access raised an interrupt
the CPU would take, or a device asked for the run loop's attention
(`Bus::needs_service`: a reprogrammed timer, an SMC request). In those
cases the block stops after the instruction, and the run loop does what it
does after every interpreted instruction. Interrupts are taken between
blocks, so they land on the same boundaries.

## Chaining and lookup

An exit to a constant target on the block's own page is a link exit. The
first time it is taken it returns to the dispatch loop, which links the
exit to the target if it is compiled (else it is visited, as above), so
later passes jump straight there. Linking stays within a page, as in QEMU, because the page's mapping
was checked when the chain was entered (the target's physical address is
found by translating its EIP afresh: a run may have left the page it
started on).

Returns, indirect jumps and jumps to other pages go through the arena's
**dispatch table**, like QEMU's `lookup_and_goto_ptr`: a direct-mapped
table of EIP → block, looked up by the generated code, which jumps
straight to the block on a hit and returns to the dispatch loop on a miss.
The loop registers each block it enters there. A block found in the table
relies on what the loop checked when it was registered: the mapping of
its EIP (the TLB's generation), the segments, CR0 and the privilege level.
So the table is emptied when any of those changes (checked at each
`run_jit`), and when blocks are dropped. Blocks that end after an STI
return instead, so interrupts are looked at.

Between them, links and dispatch keep the boot in generated code: about
280,000 returns to the dispatch loop in the first 400 ms, down from 32
million. The loop itself looks blocks up in a direct-mapped cache in
front of a hash map.

## Self-modifying code and DMA

Pages that hold blocks are tracked in a per-page bitmap, as QEMU's
`PageDesc` and the not-dirty TLB bit do:
- **Stores from blocks**: the fast write table never maps a code page, so
  these stores go through the `STORE` helper. The helper notes the page,
  and the block stops after the instruction (a block that writes its own
  code stops there).
- **Interpreter writes**: while the JIT has blocks, `Cpu::step` runs on a
  `Watch` bus that notes writes to code pages. Helpers use the same bus.
- **DMA**: the IDE's bus-master transfers record the ranges they write,
  and the bus hands them over (`Bus::device_writes`). Loaders and save
  states mark all of RAM.

Noted pages lose their blocks before anything runs again, and every link
into those blocks is undone.

**Gap:** the NV2A and the APU write RAM (surfaces, notifiers, voice
structures) without telling the JIT. They do not write code. Hooking them
needs a change to `crates/gpu` and `crates/apu`.

## Spin loops (idle skipping)

On by default with the JIT; off with `Cpu::set_idle_skip(false)` or
`xbox run --no-idle-skip`, which makes the run instruction-for-instruction
the interpreter's again (the differential tests run that way).

A loop that spins waiting for something outside the CPU changes nothing
from one iteration to the next. The kernel's idle loop (`sti; nop; nop;
cli; cmp …; je`) and its vblank wait (reading the VGA status register)
are like this. The dispatch loop recognizes such an iteration: a block run
that wrote no memory and no FPU or SIMD state (slot `WROTE`) and left EIP,
the registers and EFLAGS as the previous run left them. It then moves time
ahead instead of running more iterations:
- **No device read** (`DEVICE` clear): up to the next device event. Only
  an event (an interrupt, a timer) can change what the loop waits for, as
  with HLT.
- **A device read**: at most 2,048 cycles. The device's value may move
  with time; the shortest window a poll could miss is the NV2A's
  horizontal blank, about 4,600 cycles.

The loop then runs fewer iterations than on the hardware, for the same
console time.

To make spins visible, two kinds of exit return to the dispatch loop
instead of chaining:
- In a block that writes no memory, a loop back to itself compares the
  registers it writes with their values on entry (slots `SAVED`), and
  returns when they are equal.
- Its other link exits return after a device access.

CLI and STI run in blocks through the `EXEC` helper. An STI ends its block
right after the next instruction, which runs in its interrupt shadow, and
that exit never chains, so interrupts are taken exactly where the
interpreter takes them.

Measured: the first 95 ms of the boot use 38% less CPU time (38.6 million
cycles skipped). The final state is still the interpreter's (registers,
display, screenshot), here and at 400 ms. From about 300 ms the boot is
bound by the NV2A's software drawing, which the skipping cannot help.

## The debugger

The debugger works like Ps2Emulator's: it runs compiled blocks, and
switches to the interpreter only while something needs every instruction
(an armed breakpoint, a run-to target; memory watches, when they come).
`Debugger::run` calls `Xbox::run` (blocks, when the JIT is on) when
nothing is armed and `Xbox::run_until` (the interpreter, asking at each
instruction) when something is; stepping is the interpreter's. The debug
server turns the JIT on by default (`xbox run --debug-server … --no-jit`
for the interpreter alone). The test
`with_the_jit_breakpoints_stop_where_the_interpreter_does` in
`crates/debug/tests/engine.rs` checks that breakpoints land exactly as
without the JIT.

## The interpreter's speed

The JIT must not slow the interpreter down. Compiling the JIT's code for
the console's own bus type (`Machine`) did, by about 8% on the boot: the
interpreter for `Machine` is compiled in the same unit, and the extra
instances changed how LLVM laid out its hot loop (forcing the bus methods
inline did not help, nor did aligning branches for the JCC erratum).
So the JIT reaches every bus through one type, `DynBus` (a `&mut dyn
Bus`), and the interpreter's loops (`Xbox::run_until`, `Cpu::run`) are
kept apart from the JIT's (`Xbox::run` with the JIT on, `Cpu::run_jit`).
Measured as CPU time of the two binaries run side by side (to cancel the
laptop's clock changes): interpreted boot 1.015× the pre-JIT build, bench
0.98×; the JIT pays about 7% on the boot for the indirect calls (one per
device access through a helper), which stage 2 can win back.

## Measurements (stage 1)

Measured on the owner's machine, release build, interleaved runs:
- **`xbox bench`**: about 35 MIPS interpreted, 280 to 460 MIPS with
  `--jit`.
- **First 95 ms of the real boot** (Complex 4627 BIOS, retail MCPX,
  EEPROM, HDD): 2.4 to 2.8 s interpreted, 1.2 to 1.5 s with `--jit`. Text
  output and screenshot are identical.
- **First 400 ms**: 54.8 s interpreted, 24.3 s with `--jit`, identical.

Most of the remaining boot time is not in compiled code:
- In the first 95 ms the kernel polls the VGA input status register
  (`0xFD6013DA`) about 14 million times while it waits for vblank. That is
  about 56 of the 70 million instructions.
- Later, the kernel's idle loop (`sti; nop; nop; cli`) and REP string
  copies run in the interpreter. The NV2A's drawing takes about 40% of the
  main thread, plus its worker threads.

## Stage 2

- **Idle loops.** Spinning on a device register or in the idle loop could
  skip ahead to the next event. That gives up bit-identical instruction
  counts against the interpreter, so it needs the owner's decision. It is
  the largest win left for the boot.
- **REP string instructions** in blocks: done (2026-12-12). String
  instructions (but INS and OUTS) run through `EXEC`; a REP one runs one
  slice of its loop (4096 iterations at most, as an interpreter step
  does), and while it is not done the helper says so (`REPEAT`) and the
  block leaves at it, counted as run. In one second of the boot animation
  the dispatch loop handed instructions to the interpreter 2.57 million
  times, nearly all MOVSD and REP MOVSD (Direct3D copying vertex data
  into the push buffer); now 10,000 times. The run is 3 to 8% faster:
  the hand-backs were cheaper than they looked, and the copies are still
  done an element at a time.
- **STI/CLI and PUSHF/POPF** inline, with STI's interrupt shadow ending
  the block after the next instruction.
- **Cross-page dispatch from generated code**, through a lookup table like
  QEMU's `lookup_and_goto_ptr`, so returns and calls to other pages stop
  coming back to Rust.
- **Register allocation across instructions**, plus constant folding and
  dead flag elimination. Today each instruction loads and stores its
  registers.
- **Cheaper compilation.** Each block costs about 40 µs: two
  `VirtualProtect` calls and the first writes to its pages (16 µs),
  emitting about 3 KB of code from some 400 operations (15 µs) and
  lowering (8 µs). Allocating code in larger writable chunks would cut the
  first part, but not under W^X.
- **GPU/APU RAM writes** reported to the JIT (see the gap above).
- **More inline instructions**, in the order the profile asks: the common
  SSE moves, and the x87 forms still through `EXEC` (FILD/FIST, compares,
  FNSTSW, FLDZ/FLD1, FCHS/FABS). With the inline x87 the 400 ms boot went
  from about 9.5 s to about 8.3 s; the x87 left in the profile is small.
- **Smaller x87 code.** An inline x87 instruction is long (checks,
  conversions and the fallback call), which made compiling about twice
  as slow and needed the 64 MiB arena; sharing the conversions out of
  line would help.
