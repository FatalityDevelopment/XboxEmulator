// memcpy(dst, src, count): copies count bytes; returns dst.
memcpy:
    push esi
    push edi
    mov edi, dword ptr [esp + 12]
    mov esi, dword ptr [esp + 16]
    mov ecx, dword ptr [esp + 20]
    mov eax, edi
    rep movsb
    pop edi
    pop esi
    ret

// memset(dst, value, count): fills count bytes with value's low byte;
// returns dst.
memset:
    push edi
    mov edi, dword ptr [esp + 8]
    mov eax, dword ptr [esp + 12]
    mov ecx, dword ptr [esp + 16]
    mov edx, edi
    rep stosb
    mov eax, edx
    pop edi
    ret
