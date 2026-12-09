#!/usr/bin/env python3
"""Checks `xbox disasm` against llvm-objdump.

Assembles a corpus of x86 instructions with LLVM (every instruction the
CPU tests use, from their `// asm` comments, plus the extra forms below),
disassembles the bytes with both, and reports every instruction where the
texts differ after normalizing whitespace, label annotations, comments and
objdump's separate `lock` line. Exits non-zero on any mismatch.

Usage:
    scripts/disasm-roundtrip.py            # builds xbox in release first
"""

import glob
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module  # noqa: E402

encoder = import_module("x86-encode")

EXTRA = """
add eax, 0x12345678
sub esp, 0x100
and al, 0x7f
cmp word ptr [esi + 2], 0x10
test byte ptr [eax], 1
xor ecx, ecx
inc word ptr [eax]
dec byte ptr [ebx]
not eax
neg dword ptr [eax]
mul ecx
imul dword ptr [eax]
div bl
idiv word ptr [eax]
push eax
push word ptr [eax]
pop dword ptr [eax]
push es
pop ds
push fs
pop gs
pushal
popal
pushfd
popfd
lea esi, [esi]
lea eax, [ebp - 0x80]
mov eax, dword ptr [esp]
mov eax, dword ptr [esp + 0x4]
mov eax, dword ptr [ebp + 8*eax + 0x12345678]
mov byte ptr [ecx + edx], al
mov ax, word ptr es:[ebx]
movsx eax, al
movzx ecx, word ptr [eax]
xchg eax, eax
xchg dword ptr [eax], ecx
cmpxchg dword ptr [ebx], ecx
xadd eax, ebx
bswap edx
bsf eax, ecx
bsr eax, dword ptr [ebx]
bts eax, 5
btr dword ptr [eax], 31
shld eax, ebx, cl
shrd eax, ebx, 4
rol byte ptr [eax], 1
rcr eax, cl
sar eax, 0x1f
seto al
setge byte ptr [eax]
cmovg eax, dword ptr [ebx]
jmp eax
call dword ptr [eax + 8]
ljmp fword ptr [eax]
lcall fword ptr [ebx]
ret
retf
retf 4
iretd
int3
into
hlt
cli
sti
cld
std
clc
stc
cmc
sahf
lahf
cbw
cwd
cdq
leave
nop
pause
ud2
cpuid
rdtsc
rdmsr
wrmsr
sysenter
clts
invd
wbinvd
lgdt [eax]
sidt [0x1000]
lldt ax
ltr word ptr [eax]
sldt eax
str eax
smsw eax
lmsw ax
invlpg byte ptr [eax]
mov eax, cr3
mov cr4, ebx
mov eax, dr7
mov dr0, ecx
in eax, 0x60
out dx, ax
insb byte ptr es:[edi], dx
outsd dx, dword ptr [esi]
stosd dword ptr es:[edi], eax
lodsb al, byte ptr [esi]
cmpsd dword ptr [esi], dword ptr es:[edi]
movsw word ptr es:[edi], word ptr [esi]
lss esp, fword ptr [eax]
les eax, fword ptr [ebx]
bound eax, dword ptr [ebx]
arpl word ptr [eax], cx
aam
aad
daa
das
aaa
aas
xlatb
fild dword ptr [eax]
fist word ptr [eax]
fisub dword ptr [eax]
ficomp word ptr [eax]
fsub dword ptr [eax]
fdivr qword ptr [eax]
fld st(2)
fst st(3)
fucom st(1)
fucompp
fcomi st, st(2)
fucomip st, st(3)
ffree st(4)
fxch st(1)
faddp st(2), st
fmul st(2), st
fsubp st(1), st
fdivrp st(1), st
fcmovnbe st, st(2)
fnclex
fldenv [eax]
fnstcw word ptr [eax]
fldcw word ptr [eax]
fsin
fcos
fsincos
fpatan
fyl2x
f2xm1
fscale
fxtract
fprem1
fincstp
fdecstp
fnop
paddd mm0, mm1
pmaddwd mm2, qword ptr [eax]
psrlw mm3, 4
psraw mm1, qword ptr [eax]
punpckhdq mm0, mm7
pcmpeqb mm1, mm2
pinsrw mm1, eax, 2
pavgb mm0, mm1
psadbw mm1, mm2
pminsw mm3, mm4
movntq qword ptr [eax], mm1
movd eax, mm1
movups xmmword ptr [eax], xmm1
movlps qword ptr [eax], xmm2
movhps xmm3, qword ptr [eax]
movlhps xmm1, xmm2
unpckhps xmm0, xmm1
andnps xmm1, xmmword ptr [eax]
orps xmm2, xmm3
maxss xmm0, dword ptr [eax]
minps xmm1, xmm2
rcpps xmm0, xmm1
rsqrtss xmm0, xmm1
cmpneqss xmm0, xmm1
cmpunordps xmm1, xmmword ptr [eax]
ucomiss xmm0, xmm1
cvtpi2ps xmm0, mm1
cvtps2pi mm0, xmm1
cvttps2pi mm1, qword ptr [eax]
cvtss2si eax, dword ptr [ebx]
movntps xmmword ptr [eax], xmm0
sfence
stmxcsr dword ptr [eax]
fxrstor [eax]
prefetchnta byte ptr [eax]
prefetcht0 byte ptr [eax]
""".strip().splitlines()


def tool(name):
    return encoder.tool(name)


def corpus():
    lines = list(EXTRA)
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    for path in glob.glob(os.path.join(root, "crates", "cpu", "tests", "*.rs")):
        for row in open(path, encoding="utf-8"):
            m = re.search(r"\], // (.+)$", row)
            if m:
                lines.append(m.group(1).strip())
    seen, out = set(), []
    for line in lines:
        # SSE2 and later: the Pentium III has none of them.
        if re.match(r"[a-z]+pd(?: |$)", line):
            continue
        if line not in seen:
            seen.add(line)
            out.append(line)
    return out


def normalize(text):
    text = re.sub(r"<[^>]*>", "", text)
    text = text.split("#")[0]
    return " ".join(text.split())


def llvm(obj):
    dump = subprocess.run([tool("llvm-objdump"), "-d", "-M", "intel", "--no-show-raw-insn", obj],
                          check=True, capture_output=True, text=True).stdout
    out, pending = {}, None
    for row in dump.splitlines():
        m = re.match(r"^\s*([0-9a-f]+):\s+(.*)$", row)
        if not m:
            continue
        addr, text = int(m.group(1), 16), normalize(m.group(2))
        if text == "lock":
            pending = addr
            continue
        if pending is not None:
            out[pending] = "lock " + text
            pending = None
        else:
            out[addr] = text
    return out


def ours(binary):
    run = subprocess.run(["cargo", "run", "-q", "--release", "-p", "xbox", "--", "disasm", binary],
                         check=True, capture_output=True, text=True).stdout
    out = {}
    for row in run.splitlines():
        m = re.match(r"^([0-9a-f]{8}): ((?:[0-9a-f]{2} )+)\s*(.*)$", row)
        if m:
            out[int(m.group(1), 16)] = normalize(m.group(3))
    return out


def main():
    lines = corpus()
    with tempfile.TemporaryDirectory() as tmp:
        src, obj, binary = (os.path.join(tmp, n) for n in ("in.s", "in.o", "in.bin"))
        with open(src, "w") as f:
            f.write(".intel_syntax noprefix\n")
            for i, line in enumerate(lines):
                f.write(f"L{i}:\n{encoder.source_line(i, line)}\n")
        subprocess.run([tool("clang"), "--target=i686-unknown-none-elf", "-c", src, "-o", obj], check=True)
        codes = encoder.encode(lines, False)
        with open(binary, "wb") as f:
            f.write(bytes(int(b, 16) for code in codes for b in code))
        expected, got = llvm(obj), ours(binary)
    bad = 0
    for addr in sorted(expected):
        if got.get(addr) != expected[addr]:
            bad += 1
            print(f"{addr:#06x}: llvm  {expected[addr]}\n        ours  {got.get(addr)}")
    print(f"{len(expected)} instructions, {bad} mismatched")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
