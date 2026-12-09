#!/usr/bin/env python3
"""Print x86 encodings for Intel-syntax instructions, one per line.

Uses LLVM's assembler (clang) and llvm-objdump, which every LLVM install
has (the Windows release ships no llvm-mc). Output lines are ready to
paste into tests:

    &[0x01, 0xd8], // add eax, ebx

Usage:
    scripts/x86-encode.py 'add eax, ebx' 'mov ax, 1'
    scripts/x86-encode.py 'jmp $+0x10' 'jne $-2'   # $ = the instruction's own address
    scripts/x86-encode.py --code16 'mov ax, bx'     # real-mode encodings
    echo 'push ebp' | scripts/x86-encode.py -
    scripts/x86-encode.py --expand crates/cpu/tests/alu.rs

--expand rewrites test sources in place: each line holding only
ENC("asm"), or ENC16("asm") for real mode, becomes the encoded bytes with
the assembly as a trailing comment. Write new tests with the markers, one
per line, then expand them.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

LLVM_DIRS = (r"C:\Program Files\LLVM\bin", "/usr/lib/llvm/bin", "/opt/homebrew/opt/llvm/bin")


def tool(name):
    found = shutil.which(name)
    if found:
        return found
    for base in LLVM_DIRS:
        path = os.path.join(base, name + (".exe" if os.name == "nt" else ""))
        if os.path.exists(path):
            return path
    sys.exit(f"{name} not found: install LLVM")


def source_line(index, line):
    """LLVM's Intel syntax has no "current address": use the line's label."""
    return re.sub(r"\$(?=\s*(?:[-+]|$))", f"L{index}", line)


def encode(lines, code16):
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in.s")
        obj = os.path.join(tmp, "in.o")
        with open(src, "w") as f:
            f.write(".intel_syntax noprefix\n")
            if code16:
                f.write(".code16\n")
            for i, line in enumerate(lines):
                f.write(f"L{i}:\n{source_line(i, line)}\n")
        subprocess.run([tool("clang"), "--target=i686-unknown-none-elf", "-c", src, "-o", obj],
                       check=True)
        # Slice the section's raw bytes at the labels' addresses: unlike a
        # disassembly, this does not depend on the code being 32-bit.
        objdump = tool("llvm-objdump")
        symbols = subprocess.run([objdump, "-t", obj],
                                 check=True, capture_output=True, text=True).stdout
        contents = subprocess.run([objdump, "-s", "--section=.text", obj],
                                  check=True, capture_output=True, text=True).stdout
    starts = {}
    for row in symbols.splitlines():
        m = re.match(r"^([0-9a-f]+)\s.*\.text\s+[0-9a-f]+\s+L(\d+)$", row.strip())
        if m:
            starts[int(m.group(2))] = int(m.group(1), 16)
    data = bytearray()
    for row in contents.splitlines():
        m = re.match(r"^\s*([0-9a-f]{4,})\s((?:[0-9a-f]{2,8}\s?){1,4})", row)
        if m and not row.startswith("Contents"):
            data += bytes.fromhex("".join(m.group(2).split()))
    bounds = [starts[i] for i in range(len(lines))] + [len(data)]
    groups = {i: [f"{b:02x}" for b in data[bounds[i]:bounds[i + 1]]] for i in range(len(lines))}
    return [groups.get(i, []) for i in range(len(lines))]


MARKER = re.compile(r'ENC(16)?[(]"([^"]*)"[)],?')


def expand(paths):
    for path in paths:
        with open(path) as f:
            src = f.read()
        found = MARKER.findall(src)
        if not found:
            continue
        codes = {
            False: iter(encode([a for m, a in found if not m], False)),
            True: iter(encode([a for m, a in found if m], True)),
        }

        def replace(match):
            code = next(codes[bool(match.group(1))])
            return "&[" + ", ".join("0x" + b for b in code) + "], // " + match.group(2)

        with open(path, "w") as f:
            f.write(MARKER.sub(replace, src))
        print(f"{path}: {len(found)} instructions encoded")


def main(argv):
    if argv[:1] == ["--expand"]:
        expand(argv[1:])
        return
    code16 = "--code16" in argv
    lines = [a for a in argv if a != "--code16"]
    if lines in (["-"], []):
        lines = [l.strip() for l in sys.stdin if l.strip()]
    for line, code in zip(lines, encode(lines, code16)):
        print("&[" + ", ".join("0x" + b for b in code) + "], // " + line)


if __name__ == "__main__":
    main(sys.argv[1:])
