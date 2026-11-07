/* Maxwell/Pascal SASS decode table for the binutils port.
   Copyright (C) 2026 Free Software Foundation, Inc.

   Encoding facts derived from envytools envydis/gm107.c (MIT); the table
   code itself is new.  See gen_gm10x_tables.py for provenance.  */

#ifndef CUDA_SASS_GM10X_H
#define CUDA_SASS_GM10X_H

enum cuda_sass_gm10x_kind
{
  CUDA_SASS_GM10X_GUARD = 0,
  CUDA_SASS_GM10X_GPR,
  CUDA_SASS_GM10X_PRED,
  CUDA_SASS_GM10X_IMM,
  CUDA_SASS_GM10X_MEM,
  CUDA_SASS_GM10X_SPECIAL,
  CUDA_SASS_GM10X_BRANCH
};

struct cuda_sass_gm10x_operand
{
  unsigned char kind;
  unsigned char width;		/* operand field width, bits */
  unsigned char lo;		/* field start bit in the 64-bit word */
  unsigned char base_width;	/* MEM: base register field width */
  unsigned char base_lo;	/* MEM: base register field start */
  unsigned char is_signed;
};

struct cuda_sass_gm10x_insn
{
  unsigned long long value;
  unsigned long long mask;
  unsigned short mnemonic;	/* index into names[] */
  unsigned short first_op;
  unsigned short nops;
  unsigned char flags;		/* 1 SM50, 2 SM52, 4 SM60 */
};

struct cuda_sass_gm10x_table
{
  const char *name;
  unsigned int width;		/* bytes per instruction */
  unsigned int group;		/* words per group (1 control + N-1 insns) */
  const struct cuda_sass_gm10x_insn *insns;
  unsigned int count;
  const struct cuda_sass_gm10x_operand *ops;
  const char *const *names;
};

extern const struct cuda_sass_gm10x_table cuda_sass_gm10x_table;

#endif /* CUDA_SASS_GM10X_H */
