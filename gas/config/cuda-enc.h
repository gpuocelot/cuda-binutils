/* cuda-enc.h -- SASS instruction encoder tables for the CUDA gas target.
   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of GAS, the GNU Assembler.

   GAS is free software; you can redistribute it and/or modify it under
   the terms of the GNU General Public License as published by the Free
   Software Foundation; either version 3, or (at your option) any later
   version.  */

#ifndef CUDA_ENC_H
#define CUDA_ENC_H 1

#include <stdint.h>

struct cuda_enc_field
{
  uint16_t lo, hi;
  uint8_t width, kind;
  int8_t base;
  const char *name;
};

struct cuda_enc_group
{
  uint8_t kind, nf;
  uint16_t fidx[4];
};

struct cuda_enc_insn
{
  uint16_t opcode;
  uint8_t nops;
  uint16_t first_group;
  uint16_t nfields;
  uint16_t first_field;
  uint8_t flags;
  uint64_t match, value;
  const char *mnemonic;
  const char *name;
  const char *mods;		/* "name@bit,..." for kind-8 modifier fields */
};

struct cuda_enc_default
{
  const char *family;
  uint16_t opcode;
  const char *name;
  uint64_t mask_lo, mask_hi, value_lo, value_hi;
  /* Modifier (kind 8) bits: their mask, the corpus majority value and the
     bits that differ across corpus instances.  The encoder has no source
     syntax for these, so a varying non-zero majority cannot be reproduced
     from an unsuffixed source line and must be refused rather than guessed.  */
  uint64_t modmask_lo, modmask_hi, mod_lo, mod_hi, modvar_lo, modvar_hi;
};

extern const struct cuda_enc_field cuda_enc_gv10x_fields[];
extern const struct cuda_enc_group cuda_enc_gv10x_groups[];
extern const struct cuda_enc_insn cuda_enc_gv10x_insns[];
extern const unsigned int cuda_enc_gv10x_count;
extern const struct cuda_enc_field cuda_enc_tu10x_fields[];
extern const struct cuda_enc_group cuda_enc_tu10x_groups[];
extern const struct cuda_enc_insn cuda_enc_tu10x_insns[];
extern const unsigned int cuda_enc_tu10x_count;
extern const struct cuda_enc_field cuda_enc_ga10x_fields[];
extern const struct cuda_enc_group cuda_enc_ga10x_groups[];
extern const struct cuda_enc_insn cuda_enc_ga10x_insns[];
extern const unsigned int cuda_enc_ga10x_count;
extern const struct cuda_enc_default cuda_enc_defaults[];
extern const unsigned int cuda_enc_defaults_count;

/* Row flags.  */
#define CUDA_ENC_F_BRANCH     1	/* PC-relative branch immediate */
#define CUDA_ENC_F_IMPLICIT_PT 2	/* printer omits the PT predicate */

#endif
