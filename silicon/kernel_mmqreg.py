"""Pure raw ARM64 + NEON 128-bit FP64 SIMD `mmqreg` machine-code kernel emitter.

Emits a standalone, ad-hoc SHA-256 signed macOS ARM64 Mach-O executable directly from
Python stdlib: zero clang, zero as, zero ld, zero codesign, zero libc/libm calls.
All OS interaction uses direct XNU kernel traps (`svc #0x80`).

Implements the complete Machado & Santos Silva (2019) multi-quantile 2-way HDFE `mmqreg`
pipeline on `MMQREG01`:
  1. Direct XNU open + lseek(SEEK_END) + mmap(PROT_READ) + mmap(MAP_ANON) workspace
  2. Iterative cascading singleton dropping + compaction + active FE/cluster remapping
  3. Exact bipartite connected components via Union-Find -> df_a + nested-FE -> df_a_nn
  4. Symmetric Halperin Method of Alternating Projections on X (K) and Y (1)
  5. NEON `.2d` + `fmla.2d` Gram matrix (X'X, X'y_dm), Gauss-Jordan inversion, beta_loc,
     and NEON `fmls.2d` location residual e1
  6. Scale MAP on |e1|, gamma_scale, scale residual e2, positivity check sigma > 1e-12,
     NEON `fdiv.2d` standardized residual U = e1 / sigma, 1/sigma, and FE projection p_hat
  7. Bottom-up MergeSort on U + NEON SD/IQR + Silverman bandwidth (exp(-0.2*ln(N_eff)))
  8. Pure 128-bit NEON FP64 Gaussian KDE (`exp_2d`) + exact MSS (2019) analytical
     HC1 & CRV1 multi-quantile asymptotic covariance + hardware CNTVCT_EL0 timing
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import SP, XZR, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    MAP_PRIVATE,
    PROT_READ,
    SEEK_END,
    SYS_CLOSE,
    SYS_LSEEK,
    SYS_MMAP,
    SYS_MUNMAP,
    SYS_OPEN,
    emit_exit,
    emit_mmap_anon,
    emit_print_f64_subroutine,
    emit_print_newline,
    emit_print_u64_subroutine,
    emit_write_literal,
)

MAGIC_U64 = struct.unpack("<Q", b"MMQREG01")[0]
HDR_BYTES = 64

# State control block on stack (X28 = STATE)
STATE_SIZE = 640
S_FILE_PTR = 0
S_FILE_SIZE = 8
S_N = 16
S_K = 24
S_Q = 32
S_G1 = 40
S_G2 = 48
S_GCL = 56
S_MAX_ITERS = 64

S_IN_TAUS = 72
S_IN_Y = 80
S_IN_X = 88
S_IN_FE1 = 96
S_IN_FE2 = 104
S_IN_CL = 112

S_WS_PTR = 120
S_WS_SIZE = 128

# Workspace pointers (relocated by adding S_WS_PTR)
S_ACTIVE = 136
S_CNT1 = 144
S_CNT2 = 152
S_MAP1 = 160
S_MAP2 = 168
S_MAPC = 176
S_COLS = 184
S_FE1_EFF = 192
S_FE2_EFF = 200
S_CL_EFF = 208
S_PARENT = 216
S_SEEN1 = 224
S_SEEN2 = 232
S_INV1 = 240
S_INV2 = 248
S_GSUM = 256
S_XTX = 264
S_XTX_INV = 272
S_TMP_MAT = 280
S_XTY = 288
S_BETA_LOC = 296
S_GAMMA_SCALE = 304
S_VBAR = 312
S_XTX_INV_VBAR = 320
S_TMP_X = 328
S_X_INV = 336
S_E1 = 344
S_ABS_E1 = 352
S_ABS_E1_DM = 360
S_E2 = 368
S_U_VEC = 376
S_U_SORTED = 384
S_SORT_TMP = 392
S_INV_SIGMA = 400
S_INV_SIGMA_DM = 408
S_P_HAT = 416
S_V_XI1 = 424
S_V_XI2 = 432
S_XI1 = 440
S_XI2 = 448
S_CL_SUMS = 456
S_DIAG_HC1 = 464
S_DIAG_CL = 472
S_QVALS = 480
S_FVALS = 488
WS_SLOT_FIRST = S_ACTIVE
WS_SLOT_LAST = S_FVALS

# Computed scalars
S_N_EFF = 496
S_N_DROPPED = 504
S_G1_ACT = 512
S_G2_ACT = 520
S_GCL_ACT = 528
S_DF_A = 536
S_DF_A_NN = 544
S_MAP_ITERS_LOC = 552
S_MAP_ITERS_SCALE = 560
S_BW = 568
S_INV_BW = 576
S_T0 = 584
S_TICKS_TOTAL = 592
S_CNTFRQ = 600
S_SCALE_HC1 = 608
S_SCALE_CL = 616

STATE = 28


def _ld_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.ldr(reg, STATE, off)


def _st_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.str(reg, STATE, off)


def _ld_sd(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.ldr_d(dreg, STATE, off)


def _st_sd(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.str_d(dreg, STATE, off)


def _emit_reserve(asm: Arm64Asm, size_reg: int, slot_off: int) -> None:
    _st_s(asm, 21, slot_off)
    asm.add(21, 21, size_reg)
    asm.add_imm(21, 21, 15)
    asm.movn(8, 15)
    asm.and_reg(21, 21, 8)


def _emit_rodata_constants(asm: Arm64Asm) -> None:
    asm.add_f64_const("k_zero", 0.0)
    asm.add_f64_const("k_one", 1.0)
    asm.add_f64_const("k_neg_0p2", -0.2)
    asm.add_f64_const("k_0p9", 0.9)
    asm.add_f64_const("k_0p75", 0.75)
    asm.add_f64_const("k_0p25", 0.25)
    asm.add_f64_const("k_iqr_norm", 1.3489795003921634)
    asm.add_f64_const("k_inv_sqrt_2pi", 0.3989422804014327)
    asm.add_f64_const("k_tol_map", 1e-11)
    asm.add_f64_const("k_sig_eps", 1e-12)
    asm.add_f64_const("k_piv_eps", 1e-14)
    asm.add_f64_const("k_dens_eps", 1e-15)

    asm.add_f64x2_const("v_zero", 0.0, 0.0)
    asm.add_f64x2_const("v_one", 1.0, 1.0)
    asm.add_f64x2_const("v_two", 2.0, 2.0)
    asm.add_f64x2_const("v_neg_half", -0.5, -0.5)

    # exp_2d constants
    asm.add_f64x2_const("v_exp_lo", -708.0)
    asm.add_f64x2_const("v_exp_hi", 708.0)
    asm.add_f64x2_const("v_inv_ln2", 1.44269504088896340736)
    asm.add_f64x2_const("v_ln2_hi", 0.693147180369123816490)
    asm.add_f64x2_const("v_ln2_lo", 1.90821492927058770002e-10)
    asm.add_u64x2_const("v_exp_bias", 1023)
    for name, val in (
        ("v_ec12", 1.0 / 479001600.0),
        ("v_ec11", 1.0 / 39916800.0),
        ("v_ec10", 1.0 / 3628800.0),
        ("v_ec9", 1.0 / 362880.0),
        ("v_ec8", 1.0 / 40320.0),
        ("v_ec7", 1.0 / 5040.0),
        ("v_ec6", 1.0 / 720.0),
        ("v_ec5", 1.0 / 120.0),
        ("v_ec4", 1.0 / 24.0),
        ("v_ec3", 1.0 / 6.0),
        ("v_ec2", 0.5),
    ):
        asm.add_f64x2_const(name, val)

    # log_2d constants
    asm.add_u64x2_const("v_log_magic", 0x00095F619980C433)
    for d in (19, 17, 15, 13, 11, 9, 7, 5, 3):
        asm.add_f64x2_const(f"v_lc{d}", 1.0 / float(d))


def _emit_exp_2d_subroutine(asm: Arm64Asm) -> None:
    """Vectorized 128-bit NEON FP64 exp(V0.2D) -> V0.2D (< 5e-16 rel err)."""
    asm.label("_exp_2d")
    asm.ldr_q_lit(16, "v_exp_lo")
    asm.fcmgt_2d(17, 0, 16)
    asm.fmax_2d(0, 0, 16)
    asm.ldr_q_lit(18, "v_exp_hi")
    asm.fmin_2d(0, 0, 18)

    asm.ldr_q_lit(19, "v_inv_ln2")
    asm.fmul_2d(1, 0, 19)
    asm.frintn_2d(1, 1)

    asm.orr_v16b(2, 0, 0)
    asm.ldr_q_lit(19, "v_ln2_hi")
    asm.fmls_2d(2, 1, 19)
    asm.ldr_q_lit(19, "v_ln2_lo")
    asm.fmls_2d(2, 1, 19)

    asm.ldr_q_lit(3, "v_ec12")
    cur = 3
    for cname in (
        "v_ec11",
        "v_ec10",
        "v_ec9",
        "v_ec8",
        "v_ec7",
        "v_ec6",
        "v_ec5",
        "v_ec4",
        "v_ec3",
        "v_ec2",
        "v_one",
        "v_one",
    ):
        nxt = 4 if cur == 3 else 3
        asm.ldr_q_lit(nxt, cname)
        asm.fmla_2d(nxt, 2, cur)
        cur = nxt

    asm.fcvtns_2d(5, 1)
    asm.ldr_q_lit(6, "v_exp_bias")
    asm.add_2d(5, 5, 6)
    asm.shl_2d(5, 5, 52)
    asm.fmul_2d(0, cur, 5)
    asm.and_v16b(0, 0, 17)
    asm.ret()


def _emit_log_2d_subroutine(asm: Arm64Asm) -> None:
    """Vectorized 128-bit NEON FP64 log(V0.2D) -> V0.2D (< 3e-16 rel err)."""
    asm.label("_log_2d")
    asm.ldr_q_lit(1, "v_log_magic")
    asm.add_2d(2, 0, 1)
    asm.sshr_2d(2, 2, 52)
    asm.ldr_q_lit(3, "v_exp_bias")
    asm.sub_2d(2, 2, 3)
    asm.shl_2d(4, 2, 52)
    asm.sub_2d(5, 0, 4)

    asm.ldr_q_lit(6, "v_one")
    asm.fsub_2d(16, 5, 6)
    asm.fadd_2d(17, 5, 6)
    asm.fdiv_2d(16, 16, 17)
    asm.fmul_2d(17, 16, 16)

    asm.ldr_q_lit(3, "v_lc19")
    cur = 3
    for cname in (
        "v_lc17",
        "v_lc15",
        "v_lc13",
        "v_lc11",
        "v_lc9",
        "v_lc7",
        "v_lc5",
        "v_lc3",
        "v_one",
    ):
        nxt = 4 if cur == 3 else 3
        asm.ldr_q_lit(nxt, cname)
        asm.fmla_2d(nxt, 17, cur)
        cur = nxt

    asm.ldr_q_lit(18, "v_two")
    asm.fmul_2d(16, 16, 18)
    asm.fmul_2d(16, 16, cur)

    asm.scvtf_2d(2, 2)
    asm.ldr_q_lit(19, "v_ln2_lo")
    asm.fmla_2d(16, 2, 19)
    asm.ldr_q_lit(20, "v_ln2_hi")
    asm.fmla_2d(16, 2, 20)
    asm.orr_v16b(0, 16, 16)
    asm.ret()


def _emit_zero_f64_buf(asm: Arm64Asm, ptr_reg: int, count_reg: int, tag: str) -> None:
    asm.movi_2d_zero(0)
    asm.mov(0, ptr_reg)
    asm.lsr_imm(1, count_reg, 1)
    asm.cbz(1, f"_zf_tail_chk_{tag}")
    asm.label(f"_zf_loop_{tag}")
    asm.str_q(0, 0, 0)
    asm.add_imm(0, 0, 16)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", f"_zf_loop_{tag}")
    asm.label(f"_zf_tail_chk_{tag}")
    asm.movz(2, 1)
    asm.and_reg(2, count_reg, 2)
    asm.cbz(2, f"_zf_done_{tag}")
    asm.str_d(0, 0, 0)
    asm.label(f"_zf_done_{tag}")


def _emit_zero_u32_buf(asm: Arm64Asm, ptr_reg: int, count_reg: int, tag: str) -> None:
    asm.movi_2d_zero(0)
    asm.mov(0, ptr_reg)
    asm.lsr_imm(1, count_reg, 2)
    asm.cbz(1, f"_zu_tail_chk_{tag}")
    asm.label(f"_zu_loop_{tag}")
    asm.str_q(0, 0, 0)
    asm.add_imm(0, 0, 16)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", f"_zu_loop_{tag}")
    asm.label(f"_zu_tail_chk_{tag}")
    asm.movz(2, 3)
    asm.and_reg(2, count_reg, 2)
    asm.cbz(2, f"_zu_done_{tag}")
    asm.label(f"_zu_tail_{tag}")
    asm.str_w(XZR, 0, 0)
    asm.add_imm(0, 0, 4)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", f"_zu_tail_{tag}")
    asm.label(f"_zu_done_{tag}")


def _emit_fill_u32_neg1(asm: Arm64Asm, ptr_reg: int, count_reg: int, tag: str) -> None:
    asm.mov(0, ptr_reg)
    asm.mov(1, count_reg)
    asm.movn(2, 0)
    asm.cbz(1, f"_f32_done_{tag}")
    asm.label(f"_f32_loop_{tag}")
    asm.str_w(2, 0, 0)
    asm.add_imm(0, 0, 4)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", f"_f32_loop_{tag}")
    asm.label(f"_f32_done_{tag}")


def _emit_copy_f64_buf(asm: Arm64Asm, src_reg: int, dst_reg: int, count_reg: int, tag: str) -> None:
    asm.mov(0, src_reg)
    asm.mov(1, dst_reg)
    asm.lsr_imm(2, count_reg, 1)
    asm.cbz(2, f"_cp_tail_{tag}")
    asm.label(f"_cp_loop_{tag}")
    asm.ldur_q(0, 0, 0)
    asm.stur_q(0, 1, 0)
    asm.add_imm(0, 0, 16)
    asm.add_imm(1, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", f"_cp_loop_{tag}")
    asm.label(f"_cp_tail_{tag}")
    asm.movz(3, 1)
    asm.and_reg(3, count_reg, 3)
    asm.cbz(3, f"_cp_done_{tag}")
    asm.ldr_d(0, 0, 0)
    asm.str_d(0, 1, 0)
    asm.label(f"_cp_done_{tag}")


def _emit_dot_f64_neon(
    asm: Arm64Asm, a_reg: int, b_reg: int, len_reg: int, out_d: int, tag: str
) -> None:
    asm.mov(0, a_reg)
    asm.mov(1, b_reg)
    asm.movi_2d_zero(0)
    asm.lsr_imm(2, len_reg, 1)
    asm.cbz(2, f"_dot_tail_{tag}")
    asm.label(f"_dot_loop_{tag}")
    asm.ldur_q(1, 0, 0)
    asm.ldur_q(2, 1, 0)
    asm.fmla_2d(0, 1, 2)
    asm.add_imm(0, 0, 16)
    asm.add_imm(1, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", f"_dot_loop_{tag}")
    asm.label(f"_dot_tail_{tag}")
    asm.faddp_d(out_d, 0)
    asm.movz(3, 1)
    asm.and_reg(3, len_reg, 3)
    asm.cbz(3, f"_dot_done_{tag}")
    asm.ldr_d(1, 0, 0)
    asm.ldr_d(2, 1, 0)
    asm.fmadd_d(out_d, 1, 2, out_d)
    asm.label(f"_dot_done_{tag}")


def _emit_stage0_open_and_alloc(asm: Arm64Asm) -> None:
    """Open MMQREG01 binary, validate header/size/NaNs, mmap RO, allocate RW workspace."""
    asm.cmp_imm(0, 2)
    asm.b_cond("ge", "_argc_ok")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    asm.sub_imm(SP, SP, STATE_SIZE)
    asm.mov(STATE, SP)
    asm.ldr(19, 1, 8)

    asm.isb()
    asm.mrs_cntvct(9)
    _st_s(asm, 9, S_T0)
    asm.mrs_cntfrq(9)
    _st_s(asm, 9, S_CNTFRQ)

    # open(argv[1], O_RDONLY, 0)
    asm.mov(0, 19)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", "_open_ok")
    emit_exit(asm, 2)

    asm.label("_open_ok")
    asm.mov(19, 0)
    asm.movz(1, 0)
    asm.movz(2, SEEK_END)
    asm.movz(16, SYS_LSEEK)
    asm.svc(0x80)
    asm.b_cond("cc", "_lseek_ok")
    emit_exit(asm, 2)

    asm.label("_lseek_ok")
    asm.cmp_imm(0, HDR_BYTES)
    asm.b_cond("ge", "_size_ok")
    emit_exit(asm, 4)

    asm.label("_size_ok")
    _st_s(asm, 0, S_FILE_SIZE)
    asm.mov(1, 0)
    asm.movz(0, 0)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 19)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    asm.b_cond("cc", "_mmap_ok")
    emit_exit(asm, 3)

    asm.label("_mmap_ok")
    asm.mov(20, 0)
    _st_s(asm, 20, S_FILE_PTR)
    asm.mov(0, 19)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    asm.ldr(9, 20, 0)
    asm.mov_imm64(10, MAGIC_U64)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 4)

    asm.label("_magic_ok")
    asm.ldr(19, 20, 8)   # n
    asm.ldr(22, 20, 16)  # k
    asm.ldr(23, 20, 24)  # q
    asm.ldr(24, 20, 32)  # g1
    asm.ldr(25, 20, 40)  # g2
    asm.ldr(26, 20, 48)  # gcl
    asm.ldr(27, 20, 56)  # max_iters

    asm.cmp_imm(19, 3)
    asm.b_cond("hs", "_n_ok")
    emit_exit(asm, 4)
    asm.label("_n_ok")
    asm.cbnz(22, "_k_ok")
    emit_exit(asm, 4)
    asm.label("_k_ok")
    asm.cbnz(23, "_q_ok")
    emit_exit(asm, 4)
    asm.label("_q_ok")
    asm.cbnz(24, "_g1_ok")
    emit_exit(asm, 4)
    asm.label("_g1_ok")
    asm.cbnz(25, "_g2_ok")
    emit_exit(asm, 4)
    asm.label("_g2_ok")
    asm.cbnz(26, "_gcl_ok")
    emit_exit(asm, 4)
    asm.label("_gcl_ok")
    asm.cbnz(27, "_mi_ok")
    emit_exit(asm, 4)
    asm.label("_mi_ok")

    # Overflow-safe cardinality & dimension bounds BEFORE multiplying
    asm.mov_imm64(11, 4096)
    asm.cmp(22, 11)
    asm.b_cond("ls", "_k_bound_ok")
    emit_exit(asm, 4)
    asm.label("_k_bound_ok")
    asm.mov_imm64(11, 1 << 23)
    asm.cmp(24, 11)
    asm.b_cond("ls", "_g1_bound_ok")
    emit_exit(asm, 4)
    asm.label("_g1_bound_ok")
    asm.cmp(25, 11)
    asm.b_cond("ls", "_g2_bound_ok")
    emit_exit(asm, 4)
    asm.label("_g2_bound_ok")
    asm.cmp(26, 11)
    asm.b_cond("ls", "_gcl_bound_ok")
    emit_exit(asm, 4)
    asm.label("_gcl_bound_ok")
    asm.mul(12, 26, 22)
    asm.mov_imm64(11, 1 << 24)
    asm.cmp(12, 11)
    asm.b_cond("ls", "_gclk_bound_ok")
    emit_exit(asm, 4)
    asm.label("_gclk_bound_ok")

    # Overflow-free exact file size verification against S_FILE_SIZE:
    # rem = file_size - 64
    _ld_s(asm, 10, S_FILE_SIZE)
    asm.sub_imm(10, 10, HDR_BYTES)
    # q <= rem / 8
    asm.lsr_imm(11, 10, 3)
    asm.cmp(23, 11)
    asm.b_cond("ls", "_q_fit_ok")
    emit_exit(asm, 4)
    asm.label("_q_fit_ok")
    asm.lsl_imm(11, 23, 3)
    asm.sub(10, 10, 11)
    # n <= rem / 28 (since y:8 + X:>=8 + fe1/fe2/cl:12 = 28 bytes/obs min)
    asm.movz(11, 28)
    asm.udiv(12, 10, 11)
    asm.cmp(19, 12)
    asm.b_cond("ls", "_n_fit_ok")
    emit_exit(asm, 4)
    asm.label("_n_fit_ok")
    asm.movz(11, 20)
    asm.mul(12, 19, 11)
    asm.sub(10, 10, 12)
    # rem == k * (8 * n) checked via udiv + msub without multiplying k * n first
    asm.lsl_imm(11, 19, 3)  # stride_x = 8 * n (safe since 28*n <= fsize)
    asm.udiv(12, 10, 11)
    asm.cmp(22, 12)
    asm.b_cond("eq", "_k_fit_ok")
    emit_exit(asm, 4)
    asm.label("_k_fit_ok")
    asm.msub(13, 12, 11, 10)
    asm.cbz(13, "_fsize_rem_ok")
    emit_exit(asm, 4)
    asm.label("_fsize_rem_ok")

    _st_s(asm, 19, S_N)
    _st_s(asm, 22, S_K)
    _st_s(asm, 23, S_Q)
    _st_s(asm, 24, S_G1)
    _st_s(asm, 25, S_G2)
    _st_s(asm, 26, S_GCL)
    _st_s(asm, 27, S_MAX_ITERS)

    # File layout offsets (all products proven <= S_FILE_SIZE)
    asm.add_imm(9, 20, HDR_BYTES)
    _st_s(asm, 9, S_IN_TAUS)
    asm.add(9, 9, 23, 3)
    _st_s(asm, 9, S_IN_Y)
    asm.add(9, 9, 19, 3)
    _st_s(asm, 9, S_IN_X)
    asm.mul(10, 22, 19)
    asm.add(9, 9, 10, 3)
    _st_s(asm, 9, S_IN_FE1)
    asm.add(9, 9, 19, 2)
    _st_s(asm, 9, S_IN_FE2)
    asm.add(9, 9, 19, 2)
    _st_s(asm, 9, S_IN_CL)
    asm.add(9, 9, 19, 2)
    asm.sub(9, 9, 20)
    _ld_s(asm, 10, S_FILE_SIZE)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_fsize_ok")
    emit_exit(asm, 4)

    asm.label("_fsize_ok")
    # Validate taus (finite + 0 < tau < 1, NaN-safe fcmp branches)
    _ld_s(asm, 9, S_IN_TAUS)
    asm.ldr_d_lit(1, "k_one")
    asm.movz(10, 0)
    asm.label("_val_taus")
    asm.ldr_reg_lsl3(11, 9, 10)
    asm.ubfx(12, 11, 52, 11)
    asm.cmp_imm(12, 0x7FF)
    asm.b_cond("ne", "_val_tau_fin")
    emit_exit(asm, 4)
    asm.label("_val_tau_fin")
    asm.fmov_d_x(0, 11)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_val_tau_gt0")
    emit_exit(asm, 4)
    asm.label("_val_tau_gt0")
    asm.fcmp_d(0, 1)
    asm.b_cond("lo", "_val_tau_lt1")
    emit_exit(asm, 4)
    asm.label("_val_tau_lt1")
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 23)
    asm.b_cond("lo", "_val_taus")

    # Validate y finite and fe1, fe2, cl in bounds
    _ld_s(asm, 9, S_IN_Y)
    _ld_s(asm, 13, S_IN_FE1)
    _ld_s(asm, 14, S_IN_FE2)
    _ld_s(asm, 15, S_IN_CL)
    asm.movz(10, 0)
    asm.label("_val_rows")
    asm.ldr_reg_lsl3(11, 9, 10)
    asm.ubfx(12, 11, 52, 11)
    asm.cmp_imm(12, 0x7FF)
    asm.b_cond("ne", "_val_y_fin")
    emit_exit(asm, 4)
    asm.label("_val_y_fin")
    asm.ldr_w_reg_lsl2(11, 13, 10)
    asm.cmp(11, 24)
    asm.b_cond("lo", "_val_fe1_ok")
    emit_exit(asm, 4)
    asm.label("_val_fe1_ok")
    asm.ldr_w_reg_lsl2(11, 14, 10)
    asm.cmp(11, 25)
    asm.b_cond("lo", "_val_fe2_ok")
    emit_exit(asm, 4)
    asm.label("_val_fe2_ok")
    asm.ldr_w_reg_lsl2(11, 15, 10)
    asm.cmp(11, 26)
    asm.b_cond("lo", "_val_cl_ok")
    emit_exit(asm, 4)
    asm.label("_val_cl_ok")
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 19)
    asm.b_cond("lo", "_val_rows")

    # Validate X finite
    _ld_s(asm, 9, S_IN_X)
    asm.mul(13, 22, 19)
    asm.movz(10, 0)
    asm.label("_val_x")
    asm.ldr_reg_lsl3(11, 9, 10)
    asm.ubfx(12, 11, 52, 11)
    asm.cmp_imm(12, 0x7FF)
    asm.b_cond("ne", "_val_x_fin")
    emit_exit(asm, 4)
    asm.label("_val_x_fin")
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 13)
    asm.b_cond("lo", "_val_x")

    # Reserve workspace offsets in X21
    asm.movz(21, 0)
    _emit_reserve(asm, 19, S_ACTIVE)

    asm.lsl_imm(9, 24, 2)
    _emit_reserve(asm, 9, S_CNT1)
    _emit_reserve(asm, 9, S_MAP1)
    _emit_reserve(asm, 9, S_SEEN1)

    asm.lsl_imm(9, 25, 2)
    _emit_reserve(asm, 9, S_CNT2)
    _emit_reserve(asm, 9, S_MAP2)
    _emit_reserve(asm, 9, S_SEEN2)

    asm.lsl_imm(9, 26, 2)
    _emit_reserve(asm, 9, S_MAPC)

    asm.add_imm(11, 22, 1)
    asm.mul(11, 11, 19)
    asm.add_imm(11, 11, 2)
    asm.lsl_imm(11, 11, 3)  # ((k + 1) * n + 2) * 8
    _emit_reserve(asm, 11, S_COLS)

    asm.lsl_imm(9, 19, 2)  # n * 4
    _emit_reserve(asm, 9, S_FE1_EFF)
    _emit_reserve(asm, 9, S_FE2_EFF)
    _emit_reserve(asm, 9, S_CL_EFF)

    asm.add(9, 24, 25)
    asm.lsl_imm(9, 9, 3)
    _emit_reserve(asm, 9, S_PARENT)

    asm.lsl_imm(9, 24, 3)
    _emit_reserve(asm, 9, S_INV1)
    asm.lsl_imm(9, 25, 3)
    _emit_reserve(asm, 9, S_INV2)

    asm.cmp(24, 25)
    asm.b_cond("ge", "_gmax_1")
    asm.mov(9, 25)
    asm.b("_gmax_done")
    asm.label("_gmax_1")
    asm.mov(9, 24)
    asm.label("_gmax_done")
    asm.lsl_imm(9, 9, 3)
    _emit_reserve(asm, 9, S_GSUM)

    asm.mul(12, 22, 22)
    asm.lsl_imm(12, 12, 3)  # k * k * 8
    _emit_reserve(asm, 12, S_XTX)
    _emit_reserve(asm, 12, S_XTX_INV)
    _emit_reserve(asm, 12, S_TMP_MAT)

    asm.lsl_imm(9, 22, 3)  # k * 8
    for slot in (
        S_XTY,
        S_BETA_LOC,
        S_GAMMA_SCALE,
        S_VBAR,
        S_XTX_INV_VBAR,
        S_TMP_X,
        S_X_INV,
        S_DIAG_HC1,
        S_DIAG_CL,
    ):
        _emit_reserve(asm, 9, slot)

    asm.add_imm(10, 19, 2)
    asm.lsl_imm(10, 10, 3)  # (n + 2) * 8
    for slot in (
        S_E1,
        S_ABS_E1,
        S_ABS_E1_DM,
        S_E2,
        S_U_VEC,
        S_U_SORTED,
        S_SORT_TMP,
        S_INV_SIGMA,
        S_INV_SIGMA_DM,
        S_P_HAT,
        S_V_XI1,
        S_V_XI2,
    ):
        _emit_reserve(asm, 10, slot)

    asm.mul(9, 19, 22)
    asm.add_imm(9, 9, 4)
    asm.lsl_imm(9, 9, 3)  # (n * k + 4) * 8
    _emit_reserve(asm, 9, S_XI1)
    _emit_reserve(asm, 9, S_XI2)

    asm.mul(9, 26, 22)
    asm.lsl_imm(9, 9, 3)  # gcl * k * 8
    _emit_reserve(asm, 9, S_CL_SUMS)

    asm.lsl_imm(9, 23, 3)  # q * 8
    _emit_reserve(asm, 9, S_QVALS)
    _emit_reserve(asm, 9, S_FVALS)

    asm.mov_imm64(9, 16383)
    asm.add(21, 21, 9)
    asm.mov_imm64(9, ~16383)
    asm.and_reg(21, 21, 9)
    _st_s(asm, 21, S_WS_SIZE)

    emit_mmap_anon(asm, 21, 20)
    _st_s(asm, 20, S_WS_PTR)

    for off in range(WS_SLOT_FIRST, WS_SLOT_LAST + 8, 8):
        _ld_s(asm, 9, off)
        asm.add(9, 9, 20)
        _st_s(asm, 9, off)


def _emit_stage1_singletons_and_compact(asm: Arm64Asm) -> None:
    """Cascading singleton dropping + compaction into cols (X, Y) and remapping FEs/clusters."""
    _ld_s(asm, 19, S_N)
    _ld_s(asm, 20, S_ACTIVE)
    asm.movz(9, 1)
    asm.movz(10, 0)
    asm.label("_init_act_loop")
    asm.strb_reg(9, 20, 10)
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 19)
    asm.b_cond("lt", "_init_act_loop")

    _ld_s(asm, 21, S_IN_FE1)
    _ld_s(asm, 22, S_IN_FE2)
    _ld_s(asm, 23, S_CNT1)
    _ld_s(asm, 24, S_CNT2)
    _ld_s(asm, 25, S_G1)
    _ld_s(asm, 26, S_G2)

    asm.label("_sing_outer")
    _emit_zero_u32_buf(asm, 23, 25, "cnt1")
    _emit_zero_u32_buf(asm, 24, 26, "cnt2")

    asm.movz(10, 0)
    asm.label("_sing_cnt_loop")
    asm.ldrb_reg(9, 20, 10)
    asm.cbz(9, "_sing_cnt_next")
    asm.ldr_w_reg_lsl2(11, 21, 10)
    asm.ldr_w_reg_lsl2(12, 23, 11)
    asm.add_imm(12, 12, 1)
    asm.str_w_reg_lsl2(12, 23, 11)

    asm.ldr_w_reg_lsl2(11, 22, 10)
    asm.ldr_w_reg_lsl2(12, 24, 11)
    asm.add_imm(12, 12, 1)
    asm.str_w_reg_lsl2(12, 24, 11)

    asm.label("_sing_cnt_next")
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 19)
    asm.b_cond("lt", "_sing_cnt_loop")

    asm.movz(13, 0)
    asm.movz(10, 0)
    asm.label("_sing_drop_loop")
    asm.ldrb_reg(9, 20, 10)
    asm.cbz(9, "_sing_drop_next")
    asm.ldr_w_reg_lsl2(11, 21, 10)
    asm.ldr_w_reg_lsl2(12, 23, 11)
    asm.cmp_imm(12, 1)
    asm.b_cond("le", "_sing_do_drop")
    asm.ldr_w_reg_lsl2(11, 22, 10)
    asm.ldr_w_reg_lsl2(12, 24, 11)
    asm.cmp_imm(12, 1)
    asm.b_cond("gt", "_sing_drop_next")

    asm.label("_sing_do_drop")
    asm.strb_reg(XZR, 20, 10)
    asm.movz(13, 1)

    asm.label("_sing_drop_next")
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 19)
    asm.b_cond("lt", "_sing_drop_loop")
    asm.cbnz(13, "_sing_outer")

    asm.movz(14, 0)
    asm.movz(10, 0)
    asm.label("_count_neff")
    asm.ldrb_reg(9, 20, 10)
    asm.add(14, 14, 9)
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 19)
    asm.b_cond("lt", "_count_neff")

    asm.cmp_imm(14, 3)
    asm.b_cond("ge", "_neff_ok")
    emit_exit(asm, 5)
    asm.label("_neff_ok")
    _st_s(asm, 14, S_N_EFF)
    asm.sub(9, 19, 14)
    _st_s(asm, 9, S_N_DROPPED)

    _ld_s(asm, 9, S_MAP1)
    _emit_fill_u32_neg1(asm, 9, 25, "map1")
    _ld_s(asm, 9, S_MAP2)
    _emit_fill_u32_neg1(asm, 9, 26, "map2")
    _ld_s(asm, 9, S_MAPC)
    _ld_s(asm, 10, S_GCL)
    _emit_fill_u32_neg1(asm, 9, 10, "mapc")

    asm.movz(15, 0)  # g1_act
    asm.movz(16, 0)  # g2_act
    asm.movz(17, 0)  # gcl_act
    asm.movz(27, 0)  # pos = 0

    asm.movz(10, 0)
    asm.label("_compact_loop")
    asm.ldrb_reg(9, 20, 10)
    asm.cbz(9, "_compact_next")

    _ld_s(asm, 1, S_K)
    _ld_s(asm, 2, S_IN_X)
    _ld_s(asm, 3, S_COLS)
    asm.movz(4, 0)
    asm.label("_cmp_x_loop")
    asm.mul(5, 4, 19)
    asm.add(5, 5, 10)
    asm.ldr_d_reg_lsl3(0, 2, 5)
    asm.mul(6, 4, 14)
    asm.add(6, 6, 27)
    asm.str_d_reg_lsl3(0, 3, 6)
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 1)
    asm.b_cond("lt", "_cmp_x_loop")

    # Y goes to cols[k * n_eff + pos]
    _ld_s(asm, 11, S_IN_Y)
    asm.ldr_d_reg_lsl3(0, 11, 10)
    asm.mul(6, 1, 14)
    asm.add(6, 6, 27)
    asm.str_d_reg_lsl3(0, 3, 6)

    # fe1 remap
    asm.ldr_w_reg_lsl2(0, 21, 10)
    _ld_s(asm, 1, S_MAP1)
    asm.ldr_w_reg_lsl2(2, 1, 0)
    asm.mov_imm64(3, 0xFFFFFFFF)
    asm.cmp(2, 3)
    asm.b_cond("ne", "_m1_exists")
    asm.mov(2, 15)
    asm.str_w_reg_lsl2(2, 1, 0)
    asm.add_imm(15, 15, 1)
    asm.label("_m1_exists")
    _ld_s(asm, 3, S_FE1_EFF)
    asm.str_w_reg_lsl2(2, 3, 27)

    # fe2 remap
    asm.ldr_w_reg_lsl2(0, 22, 10)
    _ld_s(asm, 1, S_MAP2)
    asm.ldr_w_reg_lsl2(2, 1, 0)
    asm.mov_imm64(3, 0xFFFFFFFF)
    asm.cmp(2, 3)
    asm.b_cond("ne", "_m2_exists")
    asm.mov(2, 16)
    asm.str_w_reg_lsl2(2, 1, 0)
    asm.add_imm(16, 16, 1)
    asm.label("_m2_exists")
    _ld_s(asm, 3, S_FE2_EFF)
    asm.str_w_reg_lsl2(2, 3, 27)

    # cl remap
    _ld_s(asm, 4, S_IN_CL)
    asm.ldr_w_reg_lsl2(0, 4, 10)
    _ld_s(asm, 1, S_MAPC)
    asm.ldr_w_reg_lsl2(2, 1, 0)
    asm.mov_imm64(3, 0xFFFFFFFF)
    asm.cmp(2, 3)
    asm.b_cond("ne", "_mc_exists")
    asm.mov(2, 17)
    asm.str_w_reg_lsl2(2, 1, 0)
    asm.add_imm(17, 17, 1)
    asm.label("_mc_exists")
    _ld_s(asm, 3, S_CL_EFF)
    asm.str_w_reg_lsl2(2, 3, 27)

    asm.add_imm(27, 27, 1)
    asm.label("_compact_next")
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 19)
    asm.b_cond("lt", "_compact_loop")

    _st_s(asm, 15, S_G1_ACT)
    _st_s(asm, 16, S_G2_ACT)
    _st_s(asm, 17, S_GCL_ACT)


def _emit_stage2_connected_components(asm: Arm64Asm) -> None:
    """Union-Find connected components -> df_a, nested-FE -> df_a_non_nested, check DoF."""
    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_G1_ACT)
    _ld_s(asm, 21, S_G2_ACT)
    asm.add(22, 20, 21)
    _ld_s(asm, 23, S_PARENT)

    asm.movz(9, 0)
    asm.label("_uf_init")
    asm.str_reg_lsl3(9, 23, 9)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 22)
    asm.b_cond("lt", "_uf_init")

    asm.mov(24, 22)
    _ld_s(asm, 25, S_FE1_EFF)
    _ld_s(asm, 26, S_FE2_EFF)
    asm.movz(10, 0)

    asm.label("_uf_loop")
    asm.ldr_w_reg_lsl2(0, 25, 10)
    asm.label("_uf_find1")
    asm.ldr_reg_lsl3(1, 23, 0)
    asm.cmp(1, 0)
    asm.b_cond("eq", "_uf_find1_done")
    asm.ldr_reg_lsl3(2, 23, 1)
    asm.str_reg_lsl3(2, 23, 0)
    asm.mov(0, 2)
    asm.b("_uf_find1")
    asm.label("_uf_find1_done")

    asm.ldr_w_reg_lsl2(3, 26, 10)
    asm.add(3, 3, 20)
    asm.label("_uf_find2")
    asm.ldr_reg_lsl3(1, 23, 3)
    asm.cmp(1, 3)
    asm.b_cond("eq", "_uf_find2_done")
    asm.ldr_reg_lsl3(2, 23, 1)
    asm.str_reg_lsl3(2, 23, 3)
    asm.mov(3, 2)
    asm.b("_uf_find2")
    asm.label("_uf_find2_done")

    asm.cmp(0, 3)
    asm.b_cond("eq", "_uf_same")
    asm.str_reg_lsl3(0, 23, 3)
    asm.sub_imm(24, 24, 1)
    asm.label("_uf_same")

    asm.add_imm(10, 10, 1)
    asm.cmp(10, 19)
    asm.b_cond("lt", "_uf_loop")

    asm.sub(9, 22, 24)
    _st_s(asm, 9, S_DF_A)

    _ld_s(asm, 23, S_SEEN1)
    _emit_fill_u32_neg1(asm, 23, 20, "seen1")
    _ld_s(asm, 24, S_SEEN2)
    _emit_fill_u32_neg1(asm, 24, 21, "seen2")

    _ld_s(asm, 27, S_CL_EFF)
    asm.movz(13, 1)
    asm.movz(14, 1)
    asm.mov_imm64(15, 0xFFFFFFFF)
    asm.movz(10, 0)
    asm.label("_nest_loop")
    asm.ldr_w_reg_lsl2(0, 27, 10)
    asm.ldr_w_reg_lsl2(1, 25, 10)
    asm.ldr_w_reg_lsl2(2, 23, 1)
    asm.cmp(2, 15)
    asm.b_cond("ne", "_nest1_chk")
    asm.str_w_reg_lsl2(0, 23, 1)
    asm.b("_nest2")
    asm.label("_nest1_chk")
    asm.cmp(2, 0)
    asm.b_cond("eq", "_nest2")
    asm.movz(13, 0)

    asm.label("_nest2")
    asm.ldr_w_reg_lsl2(1, 26, 10)
    asm.ldr_w_reg_lsl2(2, 24, 1)
    asm.cmp(2, 15)
    asm.b_cond("ne", "_nest2_chk")
    asm.str_w_reg_lsl2(0, 24, 1)
    asm.b("_nest_next")
    asm.label("_nest2_chk")
    asm.cmp(2, 0)
    asm.b_cond("eq", "_nest_next")
    asm.movz(14, 0)

    asm.label("_nest_next")
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 19)
    asm.b_cond("lt", "_nest_loop")

    asm.movz(9, 0)
    asm.cbnz(13, "_dfnn_chk1")
    asm.cbnz(14, "_dfnn_only1")
    _ld_s(asm, 9, S_DF_A)
    asm.b("_dfnn_store")
    asm.label("_dfnn_only1")
    asm.mov(9, 20)
    asm.b("_dfnn_store")
    asm.label("_dfnn_chk1")
    asm.cbnz(14, "_dfnn_store")
    asm.mov(9, 21)
    asm.label("_dfnn_store")
    _st_s(asm, 9, S_DF_A_NN)

    # Validate clusters >= 2 and residual DoF > 0, and precompute scale_hc1, scale_cl
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 9, S_DF_A)
    asm.sub(10, 19, 20)
    asm.sub(10, 10, 9)
    asm.cmp_imm(10, 1)
    asm.b_cond("ge", "_hc1_df_ok")
    emit_exit(asm, 6)
    asm.label("_hc1_df_ok")
    asm.ucvtf_d_x(0, 19)
    asm.ucvtf_d_x(1, 10)
    asm.fdiv_d(0, 0, 1)
    _st_sd(asm, 0, S_SCALE_HC1)

    _ld_s(asm, 9, S_DF_A_NN)
    _ld_s(asm, 11, S_GCL_ACT)
    asm.cmp_imm(11, 2)
    asm.b_cond("ge", "_cl_g_ok")
    emit_exit(asm, 6)
    asm.label("_cl_g_ok")
    asm.sub(10, 19, 20)
    asm.sub(10, 10, 9)
    asm.cmp_imm(10, 1)
    asm.b_cond("ge", "_cl_df_ok")
    emit_exit(asm, 6)
    asm.label("_cl_df_ok")
    asm.ucvtf_d_x(0, 11)
    asm.sub_imm(12, 11, 1)
    asm.ucvtf_d_x(1, 12)
    asm.fdiv_d(0, 0, 1)
    asm.sub_imm(12, 19, 1)
    asm.ucvtf_d_x(1, 12)
    asm.ucvtf_d_x(2, 10)
    asm.fdiv_d(1, 1, 2)
    asm.fmul_d(0, 0, 1)
    _st_sd(asm, 0, S_SCALE_CL)


def _emit_project_fe_block(
    asm: Arm64Asm,
    col_reg: int,
    fe_reg: int,
    inv_reg: int,
    gact_reg: int,
    n_reg: int,
    gsum_reg: int,
    max_delta_d: int,
    tag: str,
) -> None:
    _emit_zero_f64_buf(asm, gsum_reg, gact_reg, f"gs_{tag}")
    asm.movz(0, 0)
    asm.label(f"_pj_acc_{tag}")
    asm.ldr_w_reg_lsl2(1, fe_reg, 0)
    asm.ldr_d_reg_lsl3(0, gsum_reg, 1)
    asm.ldr_d_reg_lsl3(1, col_reg, 0)
    asm.fadd_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, gsum_reg, 1)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, n_reg)
    asm.b_cond("lt", f"_pj_acc_{tag}")

    asm.mov(0, gsum_reg)
    asm.mov(1, inv_reg)
    asm.lsr_imm(2, gact_reg, 1)
    asm.cbz(2, f"_pj_inv_tail_{tag}")
    asm.label(f"_pj_inv_loop_{tag}")
    asm.ldur_q(0, 0, 0)
    asm.ldur_q(1, 1, 0)
    asm.fmul_2d(0, 0, 1)
    asm.stur_q(0, 0, 0)
    asm.add_imm(0, 0, 16)
    asm.add_imm(1, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", f"_pj_inv_loop_{tag}")
    asm.label(f"_pj_inv_tail_{tag}")
    asm.movz(2, 1)
    asm.and_reg(2, gact_reg, 2)
    asm.cbz(2, f"_pj_sub_start_{tag}")
    asm.ldr_d(0, 0, 0)
    asm.ldr_d(1, 1, 0)
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, 0, 0)

    asm.label(f"_pj_sub_start_{tag}")
    asm.movz(0, 0)
    asm.label(f"_pj_sub_{tag}")
    asm.ldr_w_reg_lsl2(1, fe_reg, 0)
    asm.ldr_d_reg_lsl3(0, gsum_reg, 1)
    asm.fabs_d(1, 0)
    asm.fmax_d(max_delta_d, max_delta_d, 1)
    asm.ldr_d_reg_lsl3(1, col_reg, 0)
    asm.fsub_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, col_reg, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, n_reg)
    asm.b_cond("lt", f"_pj_sub_{tag}")


def _emit_map_demean_subroutine(asm: Arm64Asm) -> None:
    """Subroutine `_map_demean`: X0 = base ptr of columns (each length n_eff), X1 = n_cols -> X0 = iters."""
    asm.label("_map_demean")
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 30, SP, -16)

    asm.mov(15, 0)  # base_ptr
    asm.mov(11, 1)  # n_cols
    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_G1_ACT)
    _ld_s(asm, 21, S_G2_ACT)
    _ld_s(asm, 22, S_FE1_EFF)
    _ld_s(asm, 23, S_FE2_EFF)
    _ld_s(asm, 24, S_INV1)
    _ld_s(asm, 25, S_INV2)
    _ld_s(asm, 26, S_GSUM)
    _ld_s(asm, 12, S_MAX_ITERS)

    asm.movz(13, 0)  # iter = 0
    asm.ldr_d_lit(9, "k_tol_map")

    asm.label("_map_iter_loop")
    asm.add_imm(13, 13, 1)
    asm.ldr_d_lit(8, "k_zero")
    asm.movz(14, 0)  # c = 0

    asm.label("_map_col_loop")
    asm.mul(16, 14, 19)
    asm.add(27, 15, 16, 3)  # x27 = &base[c * n_eff]

    _emit_project_fe_block(asm, 27, 22, 24, 20, 19, 26, 8, "m_fe1_fwd")
    _emit_project_fe_block(asm, 27, 23, 25, 21, 19, 26, 8, "m_fe2")
    _emit_project_fe_block(asm, 27, 22, 24, 20, 19, 26, 8, "m_fe1_bwd")

    asm.add_imm(14, 14, 1)
    asm.cmp(14, 11)
    asm.b_cond("lt", "_map_col_loop")

    asm.fcmp_d(8, 9)
    asm.b_cond("ls", "_map_done")
    asm.cmp(13, 12)
    asm.b_cond("lo", "_map_iter_loop")

    asm.label("_map_done")
    asm.mov(0, 13)
    asm.ldp_post(27, 30, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ret()


def _emit_invert_matrix_subroutine(asm: Arm64Asm) -> None:
    """Invert S_XTX (K x K) into S_XTX_INV via partial-pivot Gauss-Jordan."""
    asm.label("_invert_xtx")
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    _ld_s(asm, 19, S_K)
    _ld_s(asm, 20, S_TMP_MAT)
    _ld_s(asm, 21, S_XTX_INV)
    _ld_s(asm, 22, S_XTX)

    asm.mul(9, 19, 19)
    _emit_copy_f64_buf(asm, 22, 20, 9, "inv_cp")
    _emit_zero_f64_buf(asm, 21, 9, "inv_eye")
    asm.ldr_d_lit(8, "k_one")
    asm.movz(0, 0)
    asm.label("_inv_eye_loop")
    asm.mul(1, 0, 19)
    asm.add(1, 1, 0)
    asm.str_d_reg_lsl3(8, 21, 1)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lt", "_inv_eye_loop")

    asm.ldr_d_lit(9, "k_zero")
    asm.movz(0, 0)
    asm.label("_inv_maxd_loop")
    asm.mul(1, 0, 19)
    asm.add(1, 1, 0)
    asm.ldr_d_reg_lsl3(0, 20, 1)
    asm.fabs_d(0, 0)
    asm.fmax_d(9, 9, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_inv_maxd_loop")
    asm.ldr_d_lit(0, "k_tol_map")
    asm.fmul_d(9, 9, 0)
    asm.ldr_d_lit(0, "k_piv_eps")
    asm.fmax_d(9, 9, 0)

    asm.movz(10, 0)
    asm.label("_inv_col_loop")
    asm.mov(11, 10)
    asm.mul(0, 10, 19)
    asm.add(0, 0, 10)
    asm.ldr_d_reg_lsl3(10, 20, 0)
    asm.fabs_d(10, 10)

    asm.add_imm(12, 10, 1)
    asm.label("_inv_piv_search")
    asm.cmp(12, 19)
    asm.b_cond("ge", "_inv_piv_done")
    asm.mul(0, 12, 19)
    asm.add(0, 0, 10)
    asm.ldr_d_reg_lsl3(11, 20, 0)
    asm.fabs_d(11, 11)
    asm.fcmp_d(11, 10)
    asm.b_cond("ls", "_inv_piv_next")
    asm.fmov_d(10, 11)
    asm.mov(11, 12)
    asm.label("_inv_piv_next")
    asm.add_imm(12, 12, 1)
    asm.b("_inv_piv_search")

    asm.label("_inv_piv_done")
    asm.fcmp_d(10, 9)
    asm.b_cond("gt", "_inv_piv_nonzero")
    emit_exit(asm, 5)

    asm.label("_inv_piv_nonzero")
    asm.cmp(11, 10)
    asm.b_cond("eq", "_inv_no_swap")
    asm.movz(12, 0)
    asm.label("_inv_swap_loop")
    asm.mul(0, 10, 19)
    asm.add(0, 0, 12)
    asm.mul(1, 11, 19)
    asm.add(1, 1, 12)
    asm.ldr_d_reg_lsl3(0, 20, 0)
    asm.ldr_d_reg_lsl3(1, 20, 1)
    asm.str_d_reg_lsl3(1, 20, 0)
    asm.str_d_reg_lsl3(0, 20, 1)
    asm.ldr_d_reg_lsl3(0, 21, 0)
    asm.ldr_d_reg_lsl3(1, 21, 1)
    asm.str_d_reg_lsl3(1, 21, 0)
    asm.str_d_reg_lsl3(0, 21, 1)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 19)
    asm.b_cond("lt", "_inv_swap_loop")

    asm.label("_inv_no_swap")
    asm.mul(0, 10, 19)
    asm.add(0, 0, 10)
    asm.ldr_d_reg_lsl3(11, 20, 0)
    asm.fdiv_d(11, 8, 11)

    asm.movz(12, 0)
    asm.label("_inv_scale_row")
    asm.mul(0, 10, 19)
    asm.add(0, 0, 12)
    asm.ldr_d_reg_lsl3(0, 20, 0)
    asm.fmul_d(0, 0, 11)
    asm.str_d_reg_lsl3(0, 20, 0)
    asm.ldr_d_reg_lsl3(0, 21, 0)
    asm.fmul_d(0, 0, 11)
    asm.str_d_reg_lsl3(0, 21, 0)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 19)
    asm.b_cond("lt", "_inv_scale_row")

    asm.movz(13, 0)
    asm.label("_inv_elim_row")
    asm.cmp(13, 10)
    asm.b_cond("eq", "_inv_elim_next_r")
    asm.mul(0, 13, 19)
    asm.add(0, 0, 10)
    asm.ldr_d_reg_lsl3(12, 20, 0)
    asm.fcmp_d_zero(12)
    asm.b_cond("eq", "_inv_elim_next_r")

    asm.movz(12, 0)
    asm.label("_inv_elim_col")
    asm.mul(0, 13, 19)
    asm.add(0, 0, 12)
    asm.mul(1, 10, 19)
    asm.add(1, 1, 12)

    asm.ldr_d_reg_lsl3(0, 20, 0)
    asm.ldr_d_reg_lsl3(1, 20, 1)
    asm.fmsub_d(0, 12, 1, 0)
    asm.str_d_reg_lsl3(0, 20, 0)

    asm.ldr_d_reg_lsl3(0, 21, 0)
    asm.ldr_d_reg_lsl3(1, 21, 1)
    asm.fmsub_d(0, 12, 1, 0)
    asm.str_d_reg_lsl3(0, 21, 0)

    asm.add_imm(12, 12, 1)
    asm.cmp(12, 19)
    asm.b_cond("lt", "_inv_elim_col")

    asm.label("_inv_elim_next_r")
    asm.add_imm(13, 13, 1)
    asm.cmp(13, 19)
    asm.b_cond("lt", "_inv_elim_row")

    asm.add_imm(10, 10, 1)
    asm.cmp(10, 19)
    asm.b_cond("lt", "_inv_col_loop")
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ret()


def _emit_solve_xtx_subroutine(asm: Arm64Asm) -> None:
    """Subroutine `_solve_xtx`: X0 = y_col_ptr (len n_eff), X1 = dst_coef_ptr (len k)."""
    asm.label("_solve_xtx")
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 30, SP, -16)

    asm.mov(21, 0)  # y_col_ptr
    asm.mov(22, 1)  # dst_coef_ptr
    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 23, S_COLS)
    _ld_s(asm, 14, S_XTY)

    asm.movz(15, 0)
    asm.label("_sx_xty")
    asm.mul(0, 15, 19)
    asm.add(0, 23, 0, 3)
    _emit_dot_f64_neon(asm, 0, 21, 19, 0, "sxty")
    asm.str_d_reg_lsl3(0, 14, 15)
    asm.add_imm(15, 15, 1)
    asm.cmp(15, 20)
    asm.b_cond("lt", "_sx_xty")

    _ld_s(asm, 13, S_XTX_INV)
    asm.movz(15, 0)
    asm.label("_sx_matv_i")
    asm.ldr_d_lit(0, "k_zero")
    asm.movz(9, 0)
    asm.label("_sx_matv_j")
    asm.mul(0, 15, 20)
    asm.add(0, 0, 9)
    asm.ldr_d_reg_lsl3(1, 13, 0)
    asm.ldr_d_reg_lsl3(2, 14, 9)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 20)
    asm.b_cond("lt", "_sx_matv_j")
    asm.str_d_reg_lsl3(0, 22, 15)
    asm.add_imm(15, 15, 1)
    asm.cmp(15, 20)
    asm.b_cond("lt", "_sx_matv_i")

    asm.ldp_post(23, 30, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ret()


def _emit_neon_residual(
    asm: Arm64Asm,
    y_ptr_reg: int,
    coef_ptr_reg: int,
    out_res_ptr_reg: int,
    tag: str,
) -> None:
    """Compute `out_res = y - X_dm * coef` using NEON `fmls.2d`. Preserves callee-saved regs."""
    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 21, S_COLS)
    _emit_copy_f64_buf(asm, y_ptr_reg, out_res_ptr_reg, 19, f"cp_{tag}")

    asm.movz(13, 0)
    asm.label(f"_res_col_{tag}")
    asm.ldr_d_reg_lsl3(8, coef_ptr_reg, 13)
    asm.dup_2d_elem0(8, 8)
    asm.mul(0, 13, 19)
    asm.add(9, 21, 0, 3)
    asm.mov(10, out_res_ptr_reg)
    asm.lsr_imm(11, 19, 1)
    asm.cbz(11, f"_res_tail_{tag}")
    asm.label(f"_res_pair_{tag}")
    asm.ldur_q(0, 10, 0)
    asm.ldur_q(1, 9, 0)
    asm.fmls_2d(0, 1, 8)
    asm.stur_q(0, 10, 0)
    asm.add_imm(9, 9, 16)
    asm.add_imm(10, 10, 16)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", f"_res_pair_{tag}")
    asm.label(f"_res_tail_{tag}")
    asm.movz(11, 1)
    asm.and_reg(11, 19, 11)
    asm.cbz(11, f"_res_next_{tag}")
    asm.ldr_d(0, 10, 0)
    asm.ldr_d(1, 9, 0)
    asm.fmsub_d(0, 1, 8, 0)
    asm.str_d(0, 10, 0)
    asm.label(f"_res_next_{tag}")
    asm.add_imm(13, 13, 1)
    asm.cmp(13, 20)
    asm.b_cond("lt", f"_res_col_{tag}")


def _emit_stage3_location_and_scale_map(asm: Arm64Asm) -> None:
    """Compute inv1/inv2, Location MAP, X'X, beta_loc, e1, Scale MAP, gamma_scale, e2, U, p_hat, v_bar."""
    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_G1_ACT)
    _ld_s(asm, 21, S_G2_ACT)
    _ld_s(asm, 22, S_FE1_EFF)
    _ld_s(asm, 23, S_FE2_EFF)
    _ld_s(asm, 24, S_INV1)
    _ld_s(asm, 25, S_INV2)

    _emit_zero_f64_buf(asm, 24, 20, "inv1")
    _emit_zero_f64_buf(asm, 25, 21, "inv2")
    asm.ldr_d_lit(8, "k_one")

    asm.movz(0, 0)
    asm.label("_cnt_inv_loop")
    asm.ldr_w_reg_lsl2(1, 22, 0)
    asm.ldr_d_reg_lsl3(0, 24, 1)
    asm.fadd_d(0, 0, 8)
    asm.str_d_reg_lsl3(0, 24, 1)
    asm.ldr_w_reg_lsl2(1, 23, 0)
    asm.ldr_d_reg_lsl3(0, 25, 1)
    asm.fadd_d(0, 0, 8)
    asm.str_d_reg_lsl3(0, 25, 1)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lt", "_cnt_inv_loop")

    for ptr_reg, cnt_reg, tag in ((24, 20, "i1"), (25, 21, "i2")):
        asm.movz(0, 0)
        asm.label(f"_recip_{tag}")
        asm.ldr_d_reg_lsl3(0, ptr_reg, 0)
        asm.fdiv_d(0, 8, 0)
        asm.str_d_reg_lsl3(0, ptr_reg, 0)
        asm.add_imm(0, 0, 1)
        asm.cmp(0, cnt_reg)
        asm.b_cond("lt", f"_recip_{tag}")

    # Location MAP on cols (K + 1 columns)
    _ld_s(asm, 0, S_COLS)
    _ld_s(asm, 1, S_K)
    asm.add_imm(1, 1, 1)
    asm.bl("_map_demean")
    _st_s(asm, 0, S_MAP_ITERS_LOC)

    # NEON X'X
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 21, S_COLS)
    _ld_s(asm, 22, S_XTX)
    asm.movz(23, 0)
    asm.label("_xtx_a")
    asm.mul(0, 23, 19)
    asm.add(25, 21, 0, 3)
    asm.mov(24, 23)
    asm.label("_xtx_b")
    asm.mul(0, 24, 19)
    asm.add(26, 21, 0, 3)
    _emit_dot_f64_neon(asm, 25, 26, 19, 0, "xtx")
    asm.mul(0, 23, 20)
    asm.add(0, 0, 24)
    asm.str_d_reg_lsl3(0, 22, 0)
    asm.mul(0, 24, 20)
    asm.add(0, 0, 23)
    asm.str_d_reg_lsl3(0, 22, 0)
    asm.add_imm(24, 24, 1)
    asm.cmp(24, 20)
    asm.b_cond("lt", "_xtx_b")
    asm.add_imm(23, 23, 1)
    asm.cmp(23, 20)
    asm.b_cond("lt", "_xtx_a")

    asm.bl("_invert_xtx")

    # Solve beta_loc from cols[k]
    asm.mul(0, 20, 19)
    asm.add(0, 21, 0, 3)
    _ld_s(asm, 1, S_BETA_LOC)
    asm.bl("_solve_xtx")

    # e1 = y_dm - X_dm * beta_loc
    asm.mul(0, 20, 19)
    asm.add(22, 21, 0, 3)  # y_dm
    _ld_s(asm, 23, S_BETA_LOC)
    _ld_s(asm, 24, S_E1)
    _emit_neon_residual(asm, 22, 23, 24, "e1")

    # abs_e1 = |e1|, abs_e1_dm = |e1|
    _ld_s(asm, 25, S_ABS_E1)
    _ld_s(asm, 26, S_ABS_E1_DM)
    asm.movz(9, 0)
    asm.label("_abs_loop")
    asm.ldr_d_reg_lsl3(0, 24, 9)
    asm.fabs_d(0, 0)
    asm.str_d_reg_lsl3(0, 25, 9)
    asm.str_d_reg_lsl3(0, 26, 9)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 19)
    asm.b_cond("lt", "_abs_loop")

    # Scale MAP on abs_e1_dm (1 col)
    asm.mov(0, 26)
    asm.movz(1, 1)
    asm.bl("_map_demean")
    _st_s(asm, 0, S_MAP_ITERS_SCALE)

    # Solve gamma_scale from abs_e1_dm
    _ld_s(asm, 0, S_ABS_E1_DM)
    _ld_s(asm, 1, S_GAMMA_SCALE)
    asm.bl("_solve_xtx")

    # e2 = abs_e1_dm - X_dm * gamma_scale
    _ld_s(asm, 22, S_ABS_E1_DM)
    _ld_s(asm, 23, S_GAMMA_SCALE)
    _ld_s(asm, 24, S_E2)
    _emit_neon_residual(asm, 22, 23, 24, "e2")

    # sigma = abs_e1 - e2; check > 1e-12 & finite (NaN-safe!)
    _ld_s(asm, 22, S_ABS_E1)
    _ld_s(asm, 23, S_E2)
    _ld_s(asm, 24, S_E1)
    _ld_s(asm, 25, S_U_VEC)
    _ld_s(asm, 26, S_INV_SIGMA)
    _ld_s(asm, 27, S_INV_SIGMA_DM)
    asm.ldr_d_lit(8, "k_sig_eps")
    asm.ldr_d_lit(9, "k_one")

    asm.movz(10, 0)
    asm.label("_sig_loop")
    asm.ldr_d_reg_lsl3(0, 22, 10)  # abs_e1
    asm.ldr_d_reg_lsl3(1, 23, 10)  # e2
    asm.fsub_d(0, 0, 1)            # sigma
    asm.fmov_x_d(11, 0)
    asm.ubfx(12, 11, 52, 11)
    asm.cmp_imm(12, 0x7FF)
    asm.b_cond("ne", "_sig_fin")
    emit_exit(asm, 6)
    asm.label("_sig_fin")
    asm.fcmp_d(0, 8)
    asm.b_cond("gt", "_sig_pos")
    emit_exit(asm, 6)
    asm.label("_sig_pos")
    asm.ldr_d_reg_lsl3(1, 24, 10)  # e1
    asm.fdiv_d(1, 1, 0)            # u = e1 / sigma
    asm.str_d_reg_lsl3(1, 25, 10)
    asm.fdiv_d(2, 9, 0)            # 1 / sigma
    asm.str_d_reg_lsl3(2, 26, 10)
    asm.str_d_reg_lsl3(2, 27, 10)
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 19)
    asm.b_cond("lt", "_sig_loop")

    # MAP on inv_sigma_dm -> p_hat = inv_sigma - inv_sigma_dm (NEON fsub.2d)
    asm.mov(0, 27)
    asm.movz(1, 1)
    asm.bl("_map_demean")

    _ld_s(asm, 24, S_P_HAT)
    asm.mov(9, 26)
    asm.mov(10, 27)
    asm.mov(11, 24)
    asm.lsr_imm(12, 19, 1)
    asm.cbz(12, "_phat_tail")
    asm.label("_phat_pair")
    asm.ldur_q(0, 9, 0)
    asm.ldur_q(1, 10, 0)
    asm.fsub_2d(0, 0, 1)
    asm.stur_q(0, 11, 0)
    asm.add_imm(9, 9, 16)
    asm.add_imm(10, 10, 16)
    asm.add_imm(11, 11, 16)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_phat_pair")
    asm.label("_phat_tail")
    asm.movz(12, 1)
    asm.and_reg(12, 19, 12)
    asm.cbz(12, "_phat_done")
    asm.ldr_d(0, 9, 0)
    asm.ldr_d(1, 10, 0)
    asm.fsub_d(0, 0, 1)
    asm.str_d(0, 11, 0)
    asm.label("_phat_done")

    # v_bar[a] = dot(X_dm[a], inv_sigma) / n_eff
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 21, S_COLS)
    _ld_s(asm, 22, S_VBAR)
    asm.ucvtf_d_x(8, 19)
    asm.movz(23, 0)
    asm.label("_vbar_loop")
    asm.mul(0, 23, 19)
    asm.add(0, 21, 0, 3)
    _emit_dot_f64_neon(asm, 0, 26, 19, 0, "vbar")
    asm.fdiv_d(0, 0, 8)
    asm.str_d_reg_lsl3(0, 22, 23)
    asm.add_imm(23, 23, 1)
    asm.cmp(23, 20)
    asm.b_cond("lt", "_vbar_loop")


def _emit_type7_quantile_subroutine(asm: Arm64Asm) -> None:
    """Compute Type-7 quantile from S_U_SORTED for D0 = tau -> D0 = q_tau."""
    asm.label("_type7_q")
    _ld_s(asm, 0, S_N_EFF)
    asm.sub_imm(1, 0, 1)
    asm.ucvtf_d_x(1, 1)
    asm.fmul_d(1, 0, 1)
    asm.fcvtzs_x_d(2, 1)
    asm.cmp(2, 0)
    asm.b_cond("lo", "_tq_lo_ok")
    asm.sub_imm(2, 0, 1)
    asm.label("_tq_lo_ok")
    asm.add_imm(3, 2, 1)
    asm.cmp(3, 0)
    asm.b_cond("lo", "_tq_hi_ok")
    asm.mov(3, 2)
    asm.label("_tq_hi_ok")

    _ld_s(asm, 4, S_U_SORTED)
    asm.ldr_d_reg_lsl3(2, 4, 2)
    asm.ldr_d_reg_lsl3(3, 4, 3)
    asm.ucvtf_d_x(4, 2)
    asm.fsub_d(1, 1, 4)
    asm.fsub_d(3, 3, 2)
    asm.fmadd_d(0, 1, 3, 2)
    asm.ret()


def _emit_stage4_sort_and_bw(asm: Arm64Asm) -> None:
    """Bottom-up MergeSort U_VEC -> U_SORTED, NEON mean/SD/IQR, Silverman bandwidth."""
    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_U_VEC)
    _ld_s(asm, 21, S_U_SORTED)
    _ld_s(asm, 22, S_SORT_TMP)

    _emit_copy_f64_buf(asm, 20, 21, 19, "usort_init")

    asm.movz(23, 1)
    asm.mov(24, 21)
    asm.mov(25, 22)

    asm.label("_ms_width_loop")
    asm.cmp(23, 19)
    asm.b_cond("ge", "_ms_done")
    asm.movz(9, 0)

    asm.label("_ms_left_loop")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_ms_swap")
    asm.add(10, 9, 23)
    asm.cmp(10, 19)
    asm.b_cond("le", "_ms_mid_ok")
    asm.mov(10, 19)
    asm.label("_ms_mid_ok")

    asm.add(11, 10, 23)
    asm.cmp(11, 19)
    asm.b_cond("le", "_ms_right_ok")
    asm.mov(11, 19)
    asm.label("_ms_right_ok")

    asm.mov(12, 9)
    asm.mov(13, 10)
    asm.mov(14, 9)

    asm.label("_ms_merge")
    asm.cmp(12, 10)
    asm.b_cond("ge", "_ms_copy_right")
    asm.cmp(13, 11)
    asm.b_cond("ge", "_ms_copy_left")
    asm.ldr_d_reg_lsl3(0, 24, 12)
    asm.ldr_d_reg_lsl3(1, 24, 13)
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_ms_take_r")
    asm.str_d_reg_lsl3(0, 25, 14)
    asm.add_imm(12, 12, 1)
    asm.add_imm(14, 14, 1)
    asm.b("_ms_merge")
    asm.label("_ms_take_r")
    asm.str_d_reg_lsl3(1, 25, 14)
    asm.add_imm(13, 13, 1)
    asm.add_imm(14, 14, 1)
    asm.b("_ms_merge")

    asm.label("_ms_copy_left")
    asm.cmp(12, 10)
    asm.b_cond("ge", "_ms_next_chunk")
    asm.ldr_d_reg_lsl3(0, 24, 12)
    asm.str_d_reg_lsl3(0, 25, 14)
    asm.add_imm(12, 12, 1)
    asm.add_imm(14, 14, 1)
    asm.b("_ms_copy_left")

    asm.label("_ms_copy_right")
    asm.cmp(13, 11)
    asm.b_cond("ge", "_ms_next_chunk")
    asm.ldr_d_reg_lsl3(1, 24, 13)
    asm.str_d_reg_lsl3(1, 25, 14)
    asm.add_imm(13, 13, 1)
    asm.add_imm(14, 14, 1)
    asm.b("_ms_copy_right")

    asm.label("_ms_next_chunk")
    asm.add(9, 9, 23, 1)
    asm.b("_ms_left_loop")

    asm.label("_ms_swap")
    asm.mov(9, 24)
    asm.mov(24, 25)
    asm.mov(25, 9)
    asm.lsl_imm(23, 23, 1)
    asm.b("_ms_width_loop")

    asm.label("_ms_done")
    asm.cmp(24, 21)
    asm.b_cond("eq", "_ms_sorted_ready")
    _emit_copy_f64_buf(asm, 24, 21, 19, "usort_back")
    asm.label("_ms_sorted_ready")

    # NEON sum -> mean in D8
    asm.movi_2d_zero(0)
    asm.mov(0, 20)
    asm.lsr_imm(1, 19, 1)
    asm.cbz(1, "_umean_tail")
    asm.label("_umean_loop")
    asm.ldur_q(1, 0, 0)
    asm.fadd_2d(0, 0, 1)
    asm.add_imm(0, 0, 16)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_umean_loop")
    asm.label("_umean_tail")
    asm.faddp_d(8, 0)
    asm.movz(2, 1)
    asm.and_reg(2, 19, 2)
    asm.cbz(2, "_umean_div")
    asm.ldr_d(1, 0, 0)
    asm.fadd_d(8, 8, 1)
    asm.label("_umean_div")
    asm.ucvtf_d_x(1, 19)
    asm.fdiv_d(8, 8, 1)

    # NEON (U - mean)^2 -> SD in D9
    asm.dup_2d_elem0(9, 8)
    asm.movi_2d_zero(0)
    asm.mov(0, 20)
    asm.lsr_imm(1, 19, 1)
    asm.cbz(1, "_um2_tail")
    asm.label("_um2_loop")
    asm.ldur_q(1, 0, 0)
    asm.fsub_2d(1, 1, 9)
    asm.fmla_2d(0, 1, 1)
    asm.add_imm(0, 0, 16)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_um2_loop")
    asm.label("_um2_tail")
    asm.faddp_d(9, 0)
    asm.movz(2, 1)
    asm.and_reg(2, 19, 2)
    asm.cbz(2, "_um2_div")
    asm.ldr_d(1, 0, 0)
    asm.fsub_d(1, 1, 8)
    asm.fmadd_d(9, 1, 1, 9)
    asm.label("_um2_div")
    asm.sub_imm(2, 19, 1)
    asm.ucvtf_d_x(1, 2)
    asm.fdiv_d(9, 9, 1)
    asm.fsqrt_d(9, 9)

    asm.ldr_d_lit(0, "k_0p75")
    asm.bl("_type7_q")
    asm.fmov_d(10, 0)
    asm.ldr_d_lit(0, "k_0p25")
    asm.bl("_type7_q")
    asm.fsub_d(10, 10, 0)
    asm.ldr_d_lit(1, "k_iqr_norm")
    asm.fdiv_d(10, 10, 1)

    # NaN-safe: if (iqr_scale > 0 && iqr_scale < sd) scale = iqr_scale
    asm.fcmp_d_zero(10)
    asm.b_cond("ls", "_use_sd")
    asm.fcmp_d(10, 9)
    asm.b_cond("ge", "_use_sd")
    asm.fmov_d(9, 10)
    asm.label("_use_sd")

    asm.ucvtf_d_x(0, 19)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_log_2d")
    asm.ldr_d_lit(1, "k_neg_0p2")
    asm.fmul_d(0, 0, 1)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_exp_2d")

    asm.ldr_d_lit(1, "k_0p9")
    asm.fmul_d(0, 0, 1)
    asm.fmul_d(0, 0, 9)
    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp_imm(10, 0x7FF)
    asm.b_cond("ne", "_bw_fin")
    emit_exit(asm, 5)
    asm.label("_bw_fin")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_bw_pos")
    emit_exit(asm, 5)
    asm.label("_bw_pos")
    _st_sd(asm, 0, S_BW)
    asm.ldr_d_lit(1, "k_one")
    asm.fdiv_d(1, 1, 0)
    _st_sd(asm, 1, S_INV_BW)


def _emit_print_kv_f64(asm: Arm64Asm, label: str, text: bytes) -> None:
    emit_write_literal(asm, label, text)
    asm.bl("_print_f64")
    emit_print_newline(asm)


def _emit_print_kv_u64(asm: Arm64Asm, label: str, text: bytes, reg: int) -> None:
    emit_write_literal(asm, label, text)
    asm.mov(0, reg)
    asm.bl("_print_u64")
    emit_print_newline(asm)


def _emit_print_idx_kv_f64(
    asm: Arm64Asm, prefix: bytes, idx1_reg: int, idx2_reg: int | None, d_val: int, tag: str
) -> None:
    emit_write_literal(asm, f"p_{tag}", prefix)
    asm.mov(0, idx1_reg)
    asm.bl("_print_u64")
    if idx2_reg is not None:
        emit_write_literal(asm, f"u_{tag}", b"_")
        asm.mov(0, idx2_reg)
        asm.bl("_print_u64")
    emit_write_literal(asm, f"eq_{tag}", b"=")
    asm.fmov_d(0, d_val)
    asm.bl("_print_f64")
    emit_print_newline(asm)


def _emit_stage5_xi_and_quantiles(asm: Arm64Asm) -> None:
    """Precompute xi1, xi2, v_xi1, v_xi2, print headers, then loop over quantiles for KDE + MSS VCE."""
    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 21, S_COLS)
    _ld_s(asm, 22, S_XTX_INV)

    # xtx_inv_vbar = XTX_INV * VBAR
    _ld_s(asm, 23, S_VBAR)
    _ld_s(asm, 24, S_XTX_INV_VBAR)
    asm.movz(9, 0)
    asm.label("_xiv_i")
    asm.ldr_d_lit(0, "k_zero")
    asm.movz(10, 0)
    asm.label("_xiv_j")
    asm.mul(0, 9, 20)
    asm.add(0, 0, 10)
    asm.ldr_d_reg_lsl3(1, 22, 0)
    asm.ldr_d_reg_lsl3(2, 23, 10)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 20)
    asm.b_cond("lt", "_xiv_j")
    asm.str_d_reg_lsl3(0, 24, 9)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 20)
    asm.b_cond("lt", "_xiv_i")

    # Precompute xi1, xi2, v_xi1, v_xi2 per observation i
    _ld_s(asm, 23, S_TMP_X)
    _ld_s(asm, 25, S_X_INV)
    _ld_s(asm, 26, S_XI1)
    _ld_s(asm, 27, S_XI2)

    asm.movz(11, 0)  # i = 0
    asm.label("_xi_obs_loop")
    asm.ldr_d_lit(8, "k_zero")  # xdot_v
    asm.movz(9, 0)
    asm.label("_xi_gather")
    asm.mul(0, 9, 19)
    asm.add(0, 0, 11)
    asm.ldr_d_reg_lsl3(0, 21, 0)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.ldr_d_reg_lsl3(1, 24, 9)
    asm.fmadd_d(8, 0, 1, 8)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 20)
    asm.b_cond("lt", "_xi_gather")

    _ld_s(asm, 12, S_E1)
    asm.ldr_d_reg_lsl3(9, 12, 11)   # d9 = e1[i]
    _ld_s(asm, 12, S_E2)
    asm.ldr_d_reg_lsl3(10, 12, 11)  # d10 = e2[i]

    asm.fmul_d(0, 9, 8)
    _ld_s(asm, 12, S_V_XI1)
    asm.str_d_reg_lsl3(0, 12, 11)
    asm.fmul_d(0, 10, 8)
    _ld_s(asm, 12, S_V_XI2)
    asm.str_d_reg_lsl3(0, 12, 11)

    # x_inv = XTX_INV * tmp_x; xi1[i,a] = x_inv[a]*e1[i]; xi2[i,a] = x_inv[a]*e2[i]
    asm.mul(13, 11, 20)  # base idx = i * k
    asm.movz(9, 0)
    asm.label("_xi_matv_a")
    asm.ldr_d_lit(0, "k_zero")
    asm.movz(10, 0)
    asm.label("_xi_matv_b")
    asm.mul(0, 9, 20)
    asm.add(0, 0, 10)
    asm.ldr_d_reg_lsl3(1, 22, 0)
    asm.ldr_d_reg_lsl3(2, 23, 10)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 20)
    asm.b_cond("lt", "_xi_matv_b")

    asm.add(0, 13, 9)
    asm.fmul_d(1, 0, 9)
    asm.str_d_reg_lsl3(1, 26, 0)
    asm.fmul_d(2, 0, 10)
    asm.str_d_reg_lsl3(2, 27, 0)

    asm.add_imm(9, 9, 1)
    asm.cmp(9, 20)
    asm.b_cond("lt", "_xi_matv_a")

    asm.add_imm(11, 11, 1)
    asm.cmp(11, 19)
    asm.b_cond("lt", "_xi_obs_loop")

    # Print header scalars
    _ld_s(asm, 9, S_N_EFF)
    _emit_print_kv_u64(asm, "k_neff", b"N_EFF=", 9)
    _ld_s(asm, 9, S_N_DROPPED)
    _emit_print_kv_u64(asm, "k_ndrop", b"N_DROPPED=", 9)
    _ld_s(asm, 9, S_DF_A)
    _emit_print_kv_u64(asm, "k_dfa", b"DF_A=", 9)
    _ld_s(asm, 9, S_DF_A_NN)
    _emit_print_kv_u64(asm, "k_dfann", b"DF_A_NN=", 9)
    _ld_s(asm, 9, S_MAP_ITERS_LOC)
    _emit_print_kv_u64(asm, "k_mitl", b"MAP_ITERS_LOC=", 9)
    _ld_s(asm, 9, S_MAP_ITERS_SCALE)
    _emit_print_kv_u64(asm, "k_mits", b"MAP_ITERS_SCALE=", 9)
    _ld_sd(asm, 0, S_BW)
    _emit_print_kv_f64(asm, "k_bw", b"BANDWIDTH=")

    # Print BETA_LOC_j and GAMMA_j
    asm.movz(23, 0)
    asm.label("_pr_loc_loop")
    _ld_s(asm, 9, S_BETA_LOC)
    asm.ldr_d_reg_lsl3(15, 9, 23)
    _emit_print_idx_kv_f64(asm, b"BETA_LOC_", 23, None, 15, "bloc")
    _ld_s(asm, 9, S_GAMMA_SCALE)
    asm.ldr_d_reg_lsl3(15, 9, 23)
    _emit_print_idx_kv_f64(asm, b"GAMMA_", 23, None, 15, "gam")
    asm.add_imm(23, 23, 1)
    asm.cmp(23, 20)
    asm.b_cond("lt", "_pr_loc_loop")

    # Quantile loop: x27 = qi
    asm.movz(27, 0)
    asm.label("_q_outer_loop")
    _ld_s(asm, 9, S_IN_TAUS)
    asm.ldr_d_reg_lsl3(13, 9, 27)  # d13 = tau
    asm.fmov_d(0, 13)
    asm.bl("_type7_q")
    asm.fmov_d(14, 0)  # d14 = q_tau
    _ld_s(asm, 9, S_QVALS)
    asm.str_d_reg_lsl3(14, 9, 27)

    # NEON 2-wide Gaussian KDE on S_U_VEC
    asm.dup_2d_elem0(8, 14)       # V8 = [q_tau, q_tau]
    _ld_sd(asm, 9, S_INV_BW)
    asm.dup_2d_elem0(9, 9)        # V9 = [inv_bw, inv_bw]
    asm.movi_2d_zero(10)          # V10 = sum_k
    asm.ldr_q_lit(11, "v_neg_half")

    _ld_s(asm, 9, S_U_VEC)
    asm.lsr_imm(10, 19, 1)
    asm.cbz(10, "_kde_tail")
    asm.label("_kde_loop")
    asm.ldur_q(0, 9, 0)
    asm.add_imm(9, 9, 16)
    asm.fsub_2d(0, 0, 8)
    asm.fmul_2d(0, 0, 9)
    asm.fmul_2d(0, 0, 0)
    asm.fmul_2d(0, 0, 11)
    asm.bl("_exp_2d")
    asm.fadd_2d(10, 10, 0)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_kde_loop")

    asm.label("_kde_tail")
    asm.faddp_d(12, 10)
    asm.movz(11, 1)
    asm.and_reg(11, 19, 11)
    asm.cbz(11, "_kde_finish")
    asm.ldr_d(0, 9, 0)
    asm.fsub_d(0, 0, 14)
    asm.fmul_d(0, 0, 9)
    asm.fmul_d(0, 0, 0)
    asm.fmul_d(0, 0, 11)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_exp_2d")
    asm.fadd_d(12, 12, 0)

    asm.label("_kde_finish")
    asm.ldr_d_lit(0, "k_inv_sqrt_2pi")
    asm.fmul_d(12, 12, 0)
    asm.fmul_d(12, 12, 9)
    asm.ucvtf_d_x(0, 19)
    asm.fdiv_d(12, 12, 0)  # d12 = dens
    asm.fmov_x_d(0, 12)
    asm.ubfx(1, 0, 52, 11)
    asm.cmp_imm(1, 0x7FF)
    asm.b_cond("ne", "_dens_fin")
    emit_exit(asm, 5)
    asm.label("_dens_fin")
    asm.ldr_d_lit(0, "k_dens_eps")
    asm.fcmp_d(12, 0)
    asm.b_cond("gt", "_dens_pos")
    emit_exit(asm, 5)
    asm.label("_dens_pos")
    _ld_s(asm, 9, S_FVALS)
    asm.str_d_reg_lsl3(12, 9, 27)

    # Zero diag_hc1 (k) and cl_sums (gcl_act * k)
    _ld_s(asm, 9, S_DIAG_HC1)
    _emit_zero_f64_buf(asm, 9, 20, "dhc")
    _ld_s(asm, 10, S_GCL_ACT)
    asm.mul(10, 10, 20)
    _ld_s(asm, 9, S_CL_SUMS)
    _emit_zero_f64_buf(asm, 9, 10, "cls")

    # Prepare constants for xi_q:
    # d8 = inv_f = 1 / dens
    # d9 = inv_n = 1 / n_eff
    # d10 = qt (d14), d11 = tau (d13), d12 = inv_n * inv_f
    asm.ldr_d_lit(0, "k_one")
    asm.fdiv_d(8, 0, 12)
    asm.ucvtf_d_x(1, 19)
    asm.fdiv_d(9, 0, 1)
    asm.fmul_d(12, 9, 8)  # d12 = inv_n * inv_f

    # Loop over i = 0..n_eff-1 accumulating diag_hc1 and cl_sums
    asm.movz(11, 0)  # i
    asm.label("_psi_obs_loop")
    _ld_s(asm, 1, S_U_VEC)
    asm.ldr_d_reg_lsl3(0, 1, 11)
    asm.ldr_d_lit(1, "k_zero")
    asm.fcmp_d(0, 14)
    asm.b_cond("ls", "_psi_u_le")
    asm.b("_psi_ind_done")
    asm.label("_psi_u_le")
    asm.ldr_d_lit(1, "k_one")
    asm.label("_psi_ind_done")
    asm.fsub_d(0, 13, 1)      # tau - ind
    asm.fmul_d(0, 0, 12)      # inv_n * (tau - ind) * inv_f

    _ld_s(asm, 1, S_P_HAT)
    asm.ldr_d_reg_lsl3(2, 1, 11)  # p_hat[i]
    _ld_s(asm, 1, S_E1)
    asm.ldr_d_reg_lsl3(3, 1, 11)  # e1[i]
    asm.fmul_d(3, 2, 3)
    asm.fmsub_d(0, 3, 9, 0)       # - inv_n * p_hat * e1

    _ld_s(asm, 1, S_V_XI1)
    asm.ldr_d_reg_lsl3(3, 1, 11)
    asm.fsub_d(0, 0, 3)           # - v_xi1[i]

    _ld_s(asm, 1, S_E2)
    asm.ldr_d_reg_lsl3(3, 1, 11)  # e2[i]
    asm.fmul_d(3, 2, 3)
    asm.fmul_d(3, 3, 9)           # inv_n * p_hat * e2
    _ld_s(asm, 1, S_V_XI2)
    asm.ldr_d_reg_lsl3(4, 1, 11)
    asm.fadd_d(3, 3, 4)
    asm.fmsub_d(15, 14, 3, 0)     # d15 = xi_q

    # Load cluster offset: cid * k
    _ld_s(asm, 1, S_CL_EFF)
    asm.ldr_w_reg_lsl2(12, 1, 11)
    asm.mul(12, 12, 20)
    asm.mul(13, 11, 20)           # i * k

    _ld_s(asm, 1, S_XI1)
    _ld_s(asm, 2, S_XI2)
    _ld_s(asm, 3, S_GAMMA_SCALE)
    _ld_s(asm, 4, S_DIAG_HC1)
    _ld_s(asm, 5, S_CL_SUMS)

    asm.movz(14, 0)  # a = 0
    asm.label("_psi_k_loop")
    asm.add(0, 13, 14)
    asm.ldr_d_reg_lsl3(0, 1, 0)   # xi1[i, a]
    asm.ldr_d_reg_lsl3(6, 2, 0)   # xi2[i, a]
    asm.fmadd_d(0, 14, 6, 0)      # xi1 + qt * xi2
    asm.ldr_d_reg_lsl3(6, 3, 14)  # gamma_scale[a]
    asm.fmadd_d(0, 6, 15, 0)      # p = xi1 + qt * xi2 + gamma * xi_q

    asm.ldr_d_reg_lsl3(6, 4, 14)
    asm.fmadd_d(6, 0, 0, 6)
    asm.str_d_reg_lsl3(6, 4, 14)

    asm.add(6, 12, 14)
    asm.ldr_d_reg_lsl3(7, 5, 6)
    asm.fadd_d(7, 7, 0)
    asm.str_d_reg_lsl3(7, 5, 6)

    asm.add_imm(14, 14, 1)
    asm.cmp(14, 20)
    asm.b_cond("lt", "_psi_k_loop")

    asm.add_imm(11, 11, 1)
    asm.cmp(11, 19)
    asm.b_cond("lt", "_psi_obs_loop")

    # Aggregate diag_cl[a] = sum_c cl_sums[c, a]^2
    _ld_s(asm, 4, S_DIAG_CL)
    _emit_zero_f64_buf(asm, 4, 20, "dcl")
    _ld_s(asm, 9, S_GCL_ACT)
    _ld_s(asm, 5, S_CL_SUMS)
    asm.movz(11, 0)  # c
    asm.label("_dcl_c")
    asm.mul(12, 11, 20)
    asm.movz(14, 0)
    asm.label("_dcl_a")
    asm.add(0, 12, 14)
    asm.ldr_d_reg_lsl3(0, 5, 0)
    asm.ldr_d_reg_lsl3(1, 4, 14)
    asm.fmadd_d(1, 0, 0, 1)
    asm.str_d_reg_lsl3(1, 4, 14)
    asm.add_imm(14, 14, 1)
    asm.cmp(14, 20)
    asm.b_cond("lt", "_dcl_a")
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 9)
    asm.b_cond("lt", "_dcl_c")

    # Print Q_q, F_q, BETA_q_j, SE_HC1_q_j, SE_CRV1_q_j
    _ld_s(asm, 9, S_QVALS)
    asm.ldr_d_reg_lsl3(15, 9, 27)
    _emit_print_idx_kv_f64(asm, b"Q_", 27, None, 15, "qq")
    _ld_s(asm, 9, S_FVALS)
    asm.ldr_d_reg_lsl3(15, 9, 27)
    _emit_print_idx_kv_f64(asm, b"F_", 27, None, 15, "fq")

    asm.movz(23, 0)
    asm.label("_pr_q_j")
    _ld_s(asm, 9, S_BETA_LOC)
    asm.ldr_d_reg_lsl3(15, 9, 23)
    _ld_s(asm, 9, S_GAMMA_SCALE)
    asm.ldr_d_reg_lsl3(1, 9, 23)
    asm.fmadd_d(15, 14, 1, 15)  # beta_q = beta_loc + qt * gamma_scale
    _emit_print_idx_kv_f64(asm, b"BETA_", 27, 23, 15, "bq")

    _ld_s(asm, 9, S_DIAG_HC1)
    asm.ldr_d_reg_lsl3(15, 9, 23)
    _ld_sd(asm, 0, S_SCALE_HC1)
    asm.fmul_d(15, 15, 0)
    asm.ldr_d_lit(0, "k_zero")
    asm.fmax_d(15, 15, 0)
    asm.fsqrt_d(15, 15)
    _emit_print_idx_kv_f64(asm, b"SE_HC1_", 27, 23, 15, "hc")

    _ld_s(asm, 9, S_DIAG_CL)
    asm.ldr_d_reg_lsl3(15, 9, 23)
    _ld_sd(asm, 0, S_SCALE_CL)
    asm.fmul_d(15, 15, 0)
    asm.ldr_d_lit(0, "k_zero")
    asm.fmax_d(15, 15, 0)
    asm.fsqrt_d(15, 15)
    _emit_print_idx_kv_f64(asm, b"SE_CRV1_", 27, 23, 15, "cl")

    asm.add_imm(23, 23, 1)
    asm.cmp(23, 20)
    asm.b_cond("lt", "_pr_q_j")

    asm.add_imm(27, 27, 1)
    _ld_s(asm, 9, S_Q)
    asm.cmp(27, 9)
    asm.b_cond("lt", "_q_outer_loop")

    # End timing & print TICKS_TOTAL / CNTFRQ
    asm.isb()
    asm.mrs_cntvct(9)
    _ld_s(asm, 10, S_T0)
    asm.sub(9, 9, 10)
    _emit_print_kv_u64(asm, "k_ticks", b"TICKS_TOTAL=", 9)
    _ld_s(asm, 9, S_CNTFRQ)
    _emit_print_kv_u64(asm, "k_frq", b"CNTFRQ=", 9)

    _ld_s(asm, 0, S_WS_PTR)
    _ld_s(asm, 1, S_WS_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)
    _ld_s(asm, 0, S_FILE_PTR)
    _ld_s(asm, 1, S_FILE_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)
    emit_exit(asm, 0)


def build_kernel(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()
    _emit_rodata_constants(asm)

    asm.label("_start")
    _emit_stage0_open_and_alloc(asm)
    _emit_stage1_singletons_and_compact(asm)
    _emit_stage2_connected_components(asm)
    _emit_stage3_location_and_scale_map(asm)
    _emit_stage4_sort_and_bw(asm)
    _emit_stage5_xi_and_quantiles(asm)

    # Subroutines
    _emit_exp_2d_subroutine(asm)
    _emit_log_2d_subroutine(asm)
    _emit_type7_quantile_subroutine(asm)
    _emit_map_demean_subroutine(asm)
    _emit_invert_matrix_subroutine(asm)
    _emit_solve_xtx_subroutine(asm)
    emit_print_f64_subroutine(asm)
    emit_print_u64_subroutine(asm)

    raw_bytes, code_len = asm.assemble()
    return emit_macho_arm64(raw_bytes, code_len, out_path, identifier="silicon_mmqreg")


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit signed ARM64+NEON Mach-O kernel for mmqreg")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=ROOT / "build" / "silicon_mmqreg",
    )
    args = parser.parse_args()
    info = build_kernel(args.out)
    print(
        f"Emitted {info['binary']}: {info['total_bytes']} bytes "
        f"({info['instruction_count']} insns, sha256={info['sha256'][:12]}...)"
    )


if __name__ == "__main__":
    main()
