# GNU as, Linux x86-64-v3. All per-image data live on the stack.
# One 96-input dense layer with 1-bit weights and ReLU, followed by
# ten linear scores with 4-bit weights. Ties go to the lower class.
.intel_syntax noprefix
.include "settings.inc"
.equ cells, COLS*ROWS
.equ hist, 0
.equ field, hist+32*cells
.equ frame, field+4*784
.equ M,64-80
.equ X,36-80
.equ Y,32-80
.equ XX,48-80
.equ YY,40-80
.equ XY,44-80
.equ U,68-80
.equ V,52-80
.equ TX,56-80
.equ TY,60-80
.section .rodata
constants:
three: .word 3
five: .word 5
floor: .float 50.59644256
ink: .float 6.32455532
rt2: .float 1.41421356

parameters
weights: .incbin "model.bin"
.if (. - weights) != WIDTH*16 + 10*(WIDTH/2+4)
    .error "Invalid model size"
.endif
.if WIDTH < 2 || WIDTH > 128 || WIDTH % 2
    .error "WIDTH must be even and in 2..128"
.endif

.equ k_three,three-constants
.equ k_five,five-constants
.equ k_floor,floor-constants
.equ k_ink,ink-constants
.equ k_rt2,rt2-constants
.equ k_stepX,stepX-constants
.equ k_stepY,stepY-constants
.equ k_startX,startX-constants
.equ k_startY,startY-constants
.text
.global _start
_start:
    enter frame+80+784+8,0
    jmp next
write:
    mov byte ptr [rdi+1],10
    push rdi
    pop rsi
    push 2
    pop rdx
    push 1
    pop rdi
    mov eax,edi
    syscall
    sub eax,edx
    jne exit
next:
    push rsp
    pop rsi
    mov edx,784
    mov ebx,edx
read:
    xor edi,edi
    xor eax,eax
    syscall
    test eax,eax
    jg more
    sub edx,ebx
    or edx,eax
    setne dil
exit:
    push 60
    pop rax
    syscall
more:
    add rsi,rax
    sub edx,eax
    jnz read
    xchg eax,edi                   # fd 0 becomes the fill value
    # The input starts at rsp. Its end marks the scratch workspace.
    lea rbp,[rsi+80]
    push rsi
    pop rdi
    mov ecx,ebx
    mov cl,((frame+80)/4) & 255
    rep stosd
    # Measure all 28x28 pixels with reflected coordinates 27..0.
    push rsp
    pop rsi
    mov dl,27
momentrow:
    mov cl,27
moment:
    xor eax,eax
    lodsb
    add [rbp+M],eax
    mov ebx,eax
    mul cl
    add [rbp+X],eax
    imul eax,ecx
    add [rbp+XX],eax
    xchg eax,ebx
    mul dl
    add [rbp+Y],eax
    mov ebx,eax
    imul eax,ecx
    add [rbp+XY],eax
    imul ebx,edx
    add [rbp+YY],ebx
    dec cl
    jns moment
    dec dl
    jns momentrow
    # Retain exact sixteenth-level ink. The upper word of each
    # pixel starts at 65280 so the first flood pass lowers it.
    lea rsi,[rsp+29]
    lea rdi,[rbp+field+116]
    push rdi
    push rdi
    mov dl,26
smoothrow:
    mov cl,26
smooth:
    xor eax,eax
    lodsb
    imul ebx,eax,12
    .irp delta,-2,0,-29,27
        mov al,[rsi+\delta]
        add ebx,eax
    .endr
    xchg eax,ebx
    stosd
    dec byte ptr [rdi-1]
    loop smooth
    lodsw
    scasq
    dec edx
    jnz smoothrow
    # Forward uses the updated left and upper levels. Reverse uses right and lower.
    # Relax in both directions. RDI references the flood level,
    # raw values are two bytes earlier in the same four-byte pixel.
    pop rdi
    scasw
    mov dl,4
repeat:
    xor esi,esi
pass:
    neg rdx
    imul rax,rdx,28
    mov cx,726
flood:
    movzx ebx,word ptr [rdi+rdx]
    cmp bx,[rdi+rax]
    cmova ebx,[rdi+rax]
    cmp bx,[rdi-2]
    cmovb ebx,[rdi-2]
    cmp bx,[rdi]
    jae unchanged
    mov [rdi],bx
    inc esi
unchanged:
    sub rdi,rdx
    dec ecx
    jnz flood
    add rdi,rdx
    jc pass                       # Adding -4 to a stack pointer sets carry
    test esi,esi
    jnz repeat
    # ESI is zero once flood converges. Clamp the denominator to one.
    cmp dword ptr [rbp+M],1
    adc [rbp+M],esi
    pop rsi
    mov ebx,offset constants
    fld1                            # Lower bound for vertical variance
    mov cl,5
norm:
    fild dword ptr [rbp+rcx*4+28-80]
    fidiv dword ptr [rbp+M]
    loop norm
    # x87 holds E[y], E[x], E[y*y], E[x*y], E[x*x], 1.
    fst dword ptr [rbp+Y]
    fld st(0)
    fmul st(0),st(2)
    fsubp st(4),st(0)
    fmul st(0),st(0)
    fsubp st(2),st(0)
    fst dword ptr [rbp+X]
    fmul st(0),st(0)
    fsubp st(3),st(0)
    fcomi st(0),st(3)
    fcmovb st(0),st(3)
    fdiv st(1),st(0)
    fxch
    fst dword ptr [rbp+XY]
    fmul st(0),st(0)
    fmul st(0),st(1)
    fsubp st(2),st(0)
    fsqrt
    fstp dword ptr [rbp+YY]
    fild word ptr [rbx+k_five]
    fcomi st(0),st(1)
    fcmovb st(0),st(1)
    fstp st(1)
    fsqrt
    fstp dword ptr [rbp+XX]
    fldz
    xorps xmm2,xmm2
    mov byte ptr [rbp+TY],26
row:
    mov byte ptr [rbp+TX],26
pixel:
    # Skip a pixel if it has no ink, filling or nonzero neighbours.
    mov eax,[rsi]
    or eax,[rsi-4]
    or eax,[rsi+4]
    or eax,[rsi-112]
    or eax,[rsi+112]
    jz advance

    fst qword ptr [rbp-80]
    fst qword ptr [rbp-72]
    fild word ptr [rsi+2]
    fisub word ptr [rsi]
    fadd st(0),st(0)
    fmul dword ptr [rbx+k_ink]
    fstp dword ptr [rbp+16-80]
    fild word ptr [rsi]
    fmul dword ptr [rbx+k_ink]
    fstp dword ptr [rbp+20-80]
    # Deskew and rotate the gradient. Four direction bins.
    # All channels share a 16*sqrt(10) scale. It cancels during normalization.
    fild word ptr [rsi+4]
    fisub word ptr [rsi-4]
    fld st(0)
    fmul dword ptr [rbp+XY]
    fiadd word ptr [rsi+112]
    fisub word ptr [rsi-112]
    fmul dword ptr [rbp+YY]
    fxch
    fmul dword ptr [rbp+XX]
    fld st(0)
    fimul word ptr [rbx+k_three]
    fadd st(0),st(2)
    fxch st(2)
    fimul word ptr [rbx+k_three]
    fsubrp st(1),st(0)
    # V, U, 0, 1. A negative product selects the other diagonal.
    fld st(0)
    fmul st(0),st(2)
    fcomip st(0),st(3)
    # ECX starts at zero after both the norm and pooling loops.
    adc ecx,ecx
    fabs
    fxch
    fabs
    fld st(0)
    fcomi st(0),st(2)
    fcmovnb st(0),st(2)
    fmul dword ptr [rbx+k_rt2]
    fstp dword ptr [rbp+rcx*8+4-80]
    setb dl
    fsubrp st(1),st(0)
    fabs
    fstp dword ptr [rbp+rdx*8-80]
    # Fractional coordinates relative to the upper left cell.
    # Keep zero and one at the base of the x87 stack for clipping.
    fild dword ptr [rbp+TY]
    fsubr dword ptr [rbp+Y]
    fld st(0)
    fmul dword ptr [rbp+XY]
    fiadd dword ptr [rbp+TX]
    fsubr dword ptr [rbp+X]
    fdiv dword ptr [rbp+XX]
    fadd dword ptr [rbx+k_startX]
    fxch
    fdiv dword ptr [rbp+YY]
    fadd dword ptr [rbx+k_startY]
    push rbp
    pop rdi
    mov al,ROWS
poolrow:
    fld st(0)
    fabs
    fsubr st(0),st(4)
    fcomi st(0),st(3)
    fcmovb st(0),st(3)
    fld st(2)
    mov cl,COLS
poolcol:
    fld st(0)
    fabs
    fsubr st(0),st(6)
    fcomi st(0),st(5)
    jbe skipcol
    fmul st(0),st(2)
    fst dword ptr [rbp+U]
    vbroadcastss ymm0,[rbp+U]
    vmulps ymm0,ymm0,[rbp-80]
    vaddps ymm2,ymm2,ymm0
    vaddps ymm0,ymm0,[rdi]
    vmovups [rdi],ymm0
skipcol:
    fstp st(0)
    fsub dword ptr [rbx+k_stepX]
    add rdi,32
    dec ecx
    jnz poolcol
    fcompp
    fsub dword ptr [rbx+k_stepY]
    dec al
    jnz poolrow
    fcompp                        # Pop both scratch values
advance:
    lodsd
    dec byte ptr [rbp+TX]
    jnz pixel
    lodsq
    dec byte ptr [rbp+TY]
    jnz row
    fcompp
    # Sum the pooled directional contributions. Normalize all six channels.
    vhaddps xmm2,xmm2,xmm2
    vhaddps xmm2,xmm2,xmm2
    vmaxss xmm2,xmm2,[rbx+k_floor]
    vbroadcastss ymm2,xmm2
    # Compact six normalized channels per cell in place.
    push rbp
    pop rsi
    push rbp
    pop rdi
    mov cl,cells
normalize:
    vmovups ymm0,[rsi]
    vdivps ymm0,ymm0,ymm2
    vsqrtps ymm0,ymm0
    vsqrtps ymm0,ymm0
    vmovups [rdi],ymm0
    add rdi,24
    add rsi,32
    loop normalize
    # The first 96 floats now contain the image features.
    # Hidden activations reuse the remaining histogram and flood storage.
    # BH counts from -WIDTH to -1, then contains the ASCII class code.
    # BL holds the input count. EDX holds the negative selector mask.
    # Save the hidden activation base. RDI will also point to the output buffer.
    push rdi
    lea esi,[rbx+(weights-constants)]
    mov bx,((256-WIDTH)<<8)+96
    mov ch,1
    push -1
    pop rdx
neuron:
    push rdi
    push rbp
    pop rdi
    push rbx
    xorps xmm0,xmm0
dot:
    # BEXTR reads CH bits starting from offset CL. Rows are LSB first.
    # The signed weight is twice this value minus the mask.
    bextr eax,[rsi],ecx
    lea eax,[rdx+rax*2]
    cvtsi2ss xmm1,eax
    vfmadd231ss xmm0,xmm1,[rdi]
    scasd
    add cl,ch
    and cl,7
    jnz same
    lodsb
same:
    dec bl
    jnz dot
    pop rbx
    pop rdi
    # The next two float16 values are gain and bias. The 8-byte load
    # may extend 4 bytes into the code after the final weight row.
    vcvtph2ps xmm1,qword ptr [rsi]
    movshdup xmm4,xmm1
    vfmadd213ss xmm0,xmm1,xmm4
    lodsd
    test bh,bh
    jns output
    # Scratch pad bytes 24..31 always stay zero.
    maxss xmm0,[rbp+24-80]
    movss [rdi],xmm0
    scasd
    inc bh
    jnz neuron
    # The ten final neurons use 4-bit selectors and no ReLU.
    pop rbp
    mov bx,(48<<8)+WIDTH
    mov ch,4
    mov dl,-15
    jmp neuron
output:
    cmp bh,48
    je better
    comiss xmm0,xmm3
    jbe keep
better:
    movaps xmm3,xmm0
    mov [rdi],bh
keep:
    inc bh
    cmp bh,58
    jne neuron
    jmp write
