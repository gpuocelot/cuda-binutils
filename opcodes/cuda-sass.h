/* SASS decode tables for NVIDIA cubin support in binutils.
   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of GNU binutils.

   This program is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 3 of the License, or
   (at your option) any later version.

   This program is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with this program; if not, write to the Free Software
   Foundation, Inc., 51 Franklin Street - Fifth Floor, Boston,
   MA 02110-1301, USA.  */

/* The tables are generated from the numeric encoding facts of the
   architecture assembler tables; no proprietary code is copied.  */

#ifndef CUDA_SASS_H
#define CUDA_SASS_H

enum cuda_sass_operand_kind
{
  CUDA_SASS_OP_IMPLICIT = 0,
  CUDA_SASS_OP_GUARD,
  CUDA_SASS_OP_PRED,
  CUDA_SASS_OP_GPR,
  CUDA_SASS_OP_UGPR,
  CUDA_SASS_OP_IMM,
  CUDA_SASS_OP_MEM,
  CUDA_SASS_OP_BAR
};

/* One operand: a bit range in the 128-bit instruction.  Bits 0..63 are in
   the LO word, 64..127 in the HI word.  BASE is the index of the register
   operand a memory operand is based on, or 0xff.  NAME is only used by the
   generator's reports and by debugging output.  */

struct cuda_sass_operand
{
  unsigned char width;
  unsigned char hi;
  unsigned char lo;
  unsigned char kind;
  unsigned char base;
  const char *name;
};

/* Opcode extension bit 91: a table entry is valid for one value of the
   13th opcode bit, or for either value.  */
#define CUDA_SASS_BIT91_ANY 0xff

/* One encoding.  OPCODE holds the low 12 opcode bits.  FMASK/FVAL are the
   bits this encoding fixes in the 128-bit instruction (the discriminator
   for variants that share OPCODE); a zero mask is the canonical entry.
   The decoder selects the matching entry with the largest number of fixed
   bits, never a non-matching one.  */
struct cuda_sass_insn
{
  unsigned short opcode;
  unsigned char bit91;
  unsigned char nops;
  unsigned short first_op;
  unsigned long long fmask_lo, fval_lo;
  unsigned long long fmask_hi, fval_hi;
  const char *mnemonic;
};

struct cuda_sass_table
{
  const char *name;
  const struct cuda_sass_insn *insns;
  unsigned int count;
  const struct cuda_sass_operand *ops;
};

extern const struct cuda_sass_table cuda_sass_gv10x_table;
extern const struct cuda_sass_table cuda_sass_tu10x_table;
extern const struct cuda_sass_table cuda_sass_ga10x_table;

#endif /* CUDA_SASS_H */
