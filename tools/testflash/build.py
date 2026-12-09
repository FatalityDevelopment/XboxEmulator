#!/usr/bin/env python3
"""Builds tests/flash/demo.bin from demo.S with LLVM (clang and llvm-objcopy):
the 64 KiB program at the top of a 256 KiB flash image, 0xFF below it."""

import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "tests", "flash", "demo.bin")
FLASH = 256 << 10


def tool(name: str) -> str:
    found = shutil.which(name) or shutil.which(name, path=r"C:\Program Files\LLVM\bin")
    if not found:
        sys.exit(f"{name} not found: install LLVM")
    return found


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        obj = os.path.join(tmp, "demo.o")
        raw = os.path.join(tmp, "demo.raw")
        subprocess.run([tool("clang"), "--target=i386-none-elf", "-c",
                        os.path.join(HERE, "demo.S"), "-o", obj], check=True)
        subprocess.run([tool("llvm-objcopy"), "-O", "binary", "--only-section=.text",
                        obj, raw], check=True)
        code = open(raw, "rb").read()
    if len(code) != 0x10000:
        sys.exit(f"the program is {len(code):#x} bytes, not 64 KiB")
    image = b"\xff" * (FLASH - len(code)) + code
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as f:
        f.write(image)
    print(f"wrote {os.path.normpath(OUT)} ({len(image)} bytes)")


if __name__ == "__main__":
    main()
