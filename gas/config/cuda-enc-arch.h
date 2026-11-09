/* cuda-enc-arch.h -- SASS encoder tables for the architectures that do not
   share the Volta+ layout: gm10x (Maxwell/Pascal) and Blackwell.

   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of GAS, the GNU Assembler.

   GAS is free software; you can redistribute it and/or modify it under
   the terms of the GNU General Public License as published by the Free
   Software Foundation; either version 3, or (at your option) any later
   version.  */

#ifndef CUDA_ENC_ARCH_H
#define CUDA_ENC_ARCH_H 1

#include <stdint.h>

#include "tc-cuda.h"

/* ------------------------------------------------------------------ */
/* gm10x (sm_50..sm_62).  Instructions are 64 bits; a 32-byte group is  */
/* one scheduling/control word followed by three instruction words.  */

/* Operand kinds, in the numbering of the generated table.  */
#define CUDA_ENC_GM10X_GUARD	0
#define CUDA_ENC_GM10X_PRED	1
#define CUDA_ENC_GM10X_GPR	2
#define CUDA_ENC_GM10X_IMM	3
#define CUDA_ENC_GM10X_MEM	4
#define CUDA_ENC_GM10X_SPECIAL	5
#define CUDA_ENC_GM10X_BRANCH	6

struct cuda_enc_gm10x_op
{
  uint8_t kind;
  uint8_t width;		/* field width in bits */
  uint8_t lo;			/* first bit of the field */
  uint8_t base_width;		/* MEM: width of the base register field */
  uint8_t base_lo;		/* MEM: first bit of the base register field */
  uint8_t is_signed;
};

struct cuda_enc_gm10x_insn
{
  uint64_t value, mask;
  uint16_t first_op;
  uint8_t nops;
  uint8_t flags;		/* 1 SM50, 2 SM52, 4 SM60 */
  uint8_t hidden;		/* operands the disassembler does not print */
  const char *name;		/* the name in the encoding facts */
  const char *print;		/* the name the disassembler prints */
};

extern const struct cuda_enc_gm10x_op cuda_enc_gm10x_ops[];
extern const struct cuda_enc_gm10x_insn cuda_enc_gm10x_insns[];
extern const unsigned int cuda_enc_gm10x_count;

/* ------------------------------------------------------------------ */
/* Blackwell (sm_100/101/103/110/120/121).  The layout is the Volta+   */
/* one (128-bit instructions), but one instruction has several equally  */
/* valid encodings; the decoder's MATCH/VALUE is the discriminator and  */
/* the encoder reuses it.  */

/* Operand kinds, in the numbering of the decode tables.  */
#define CUDA_ENC_BW_IMPLICIT	0
#define CUDA_ENC_BW_GUARD	1
#define CUDA_ENC_BW_PRED	2
#define CUDA_ENC_BW_GPR		3
#define CUDA_ENC_BW_UGPR	4
#define CUDA_ENC_BW_IMM		5
#define CUDA_ENC_BW_MEM		6
#define CUDA_ENC_BW_BAR		7
#define CUDA_ENC_BW_MODIFIER	8
#define CUDA_ENC_BW_SYSREG	9
#define CUDA_ENC_BW_DESCRIPTOR	10
#define CUDA_ENC_BW_TMEM	11
#define CUDA_ENC_BW_VECTOR	12

/* State of the modifier bits (the bits no field describes).  */
#define CUDA_ENC_BW_MOD_NONE	0	/* nothing left over */
#define CUDA_ENC_BW_MOD_CONST	1	/* constant over the corpus */
#define CUDA_ENC_BW_MOD_VARIES	2	/* varies: the encoder refuses */
#define CUDA_ENC_BW_MOD_SEEN	3	/* constant over the corpus */

struct cuda_enc_bw_op
{
  uint8_t width, hi, lo, kind, token, part, base;
  const char *name;
};

/* The bits that neither the fixed bits nor a field describe are not
   printed, so they can only be reproduced when they are constant over the
   corpus.  They are kept out of the row (most rows have none) and live in
   a sparse table indexed by the row number.  */
struct cuda_enc_bw_insn
{
  uint16_t opcode;
  uint8_t bit91;
  uint8_t nops;
  uint16_t first_op;
  uint8_t modstate;
  uint32_t moff;		/* the mnemonic, as an offset in strings[] */
  uint64_t match_lo, value_lo, match_hi, value_hi;
};

struct cuda_enc_bw_mod
{
  uint32_t row;
  uint64_t lo, hi;
};

struct cuda_enc_bw_table
{
  const char *name;
  const struct cuda_enc_bw_insn *insns;
  unsigned int count;
  const struct cuda_enc_bw_op *ops;
  const char *strings;
  const struct cuda_enc_bw_mod *mods;
  unsigned int nmods;
};

extern const struct cuda_enc_bw_table cuda_enc_bw_sm100a;
extern const struct cuda_enc_bw_table cuda_enc_bw_sm103a;
extern const struct cuda_enc_bw_table cuda_enc_bw_sm120;
extern const struct cuda_enc_bw_table cuda_enc_bw_sm121a;

/* ------------------------------------------------------------------ */

extern bool cuda_encode_insn_gm10x (const struct cuda_insn_request *,
				    struct cuda_encode_result *,
				    const char **);
extern bool cuda_encode_insn_blackwell (const struct cuda_insn_request *,
					 struct cuda_encode_result *,
					 const char **);

/* The dispatcher: picks the encoder for the requested machine and fails
   with a clear message for an architecture that has none.  */
extern bool cuda_encode_insn_arch (const struct cuda_insn_request *,
				    struct cuda_encode_result *,
				    const char **);

#endif /* CUDA_ENC_ARCH_H */
