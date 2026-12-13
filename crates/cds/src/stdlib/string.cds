// strlen(s): the length of a zero-terminated string.
strlen:
    mov ecx, dword ptr [esp + 4]
    xor eax, eax
strlen_loop:
    cmp byte ptr [ecx + eax], 0
    je :strlen_done
    inc eax
    jmp :strlen_loop
strlen_done:
    ret
