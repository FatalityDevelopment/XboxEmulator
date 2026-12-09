# A demo flash image: no BIOS, no kernel. From the reset vector it enters
# 32-bit protected mode, programs the NV2A's CRTC for 640x480 at 32 bits
# per pixel with the framebuffer at 0x10000, and draws a moving colour
# pattern for ever. Built by build.py (tools/testflash) into tests/flash/demo.bin; the image
# is the last 64 KiB of the flash (mapped at 0xFFFF0000).

    .intel_syntax noprefix
    .set BASE, 0xFFFF0000
    .set NV2A, 0xFD000000
    .set CRX, NV2A + 0x6013D4         # VGA CRTC index; data is the next byte
    .set CRTC_START, NV2A + 0x600800  # scan-out start address
    .set FB, 0x10000
    .set WIDTH, 640
    .set HEIGHT, 480

    .text
    .code16
start:
    cli
    .att_syntax
    lgdtl %cs:(gdtr - start)
    .intel_syntax noprefix
    mov eax, cr0
    or al, 1
    mov cr0, eax
    # A far jump with a 32-bit offset into the flat code segment.
    .byte 0x66, 0xEA
    .long BASE + (pm32 - start)
    .word 0x08

    .code32
pm32:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov esp, 0x8000

    # CRTC: width 80 characters (640), height 480 (0x1DF with its 9th bit
    # in the overflow register), pitch 2560 bytes (0x140 * 8), 32 bpp.
    # (AT&T here: Intel syntax takes no label differences in operands.)
    .att_syntax
    movl $(BASE + (crtc_table - start)), %esi
    movl $((crtc_end - crtc_table) / 2), %ecx
    .intel_syntax noprefix
1:
    mov al, [esi]
    mov [CRX], al
    mov al, [esi + 1]
    mov [CRX + 1], al
    add esi, 2
    loop 1b
    mov dword ptr [CRTC_START], FB

    xor ebp, ebp                      # the frame number
frame:
    mov edi, FB
    xor edx, edx                      # y
row:
    xor ecx, ecx                      # x
pixel:
    # blue = x + t, green = y + t, red = (x ^ y) + 2t
    lea eax, [ecx + ebp]
    movzx eax, al
    lea ebx, [edx + ebp]
    movzx ebx, bl
    shl ebx, 8
    or eax, ebx
    mov ebx, ecx
    xor ebx, edx
    lea ebx, [ebx + 2 * ebp]
    movzx ebx, bl
    shl ebx, 16
    or eax, ebx
    stosd
    inc ecx
    cmp ecx, WIDTH
    jne pixel
    inc edx
    cmp edx, HEIGHT
    jne row
    add ebp, 4
    jmp frame

crtc_table:
    .byte 0x01, 79                    # horizontal display end
    .byte 0x12, 0xDF                  # vertical display end, low 8 bits
    .byte 0x07, 0x02                  # overflow: bit 8 of the display end
    .byte 0x13, 0x40                  # offset (pitch / 8), low 8 bits
    .byte 0x19, 0x20                  # offset bits 8-10
    .byte 0x28, 0x03                  # pixel depth: 32 bits
crtc_end:

    .p2align 3
gdt:
    .quad 0                           # null
    # Accessed bits set: the GDT is in flash, which ignores the CPU's
    # write setting them.
    .quad 0x00CF9B000000FFFF          # 0x08: flat 32-bit code
    .quad 0x00CF93000000FFFF          # 0x10: flat data
gdtr:
    .word gdtr - gdt - 1
    .long BASE + (gdt - start)

    # The reset vector, 16 bytes below the top.
    .org 0xFFF0
    # jmp short to IP 0: 0xFFF2 + 0x0E wraps to 0 in the 16-bit IP (the
    # assembler does not wrap, so the bytes are given).
    .byte 0xEB, 0x0E
    .org 0x10000, 0xF4
