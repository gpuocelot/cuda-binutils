/* tc-cuda.h -- operand interface for the NVIDIA CUDA SASS assembler.
   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of GAS, the GNU Assembler.

   GAS is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 3, or (at your option)
   any later version.

   GAS is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with GAS; see the file COPYING.  If not, write to the Free
   Software Foundation, 51 Franklin Street - Fifth Floor, Boston, MA
   02110-1301, USA.  */

#ifndef TC_CUDA_H
#define TC_CUDA_H 1

#include "bfd.h"

/* Symbol type flag for CUDA entry points; duplicated here so the target
   header is self-contained.  */
#ifndef STO_CUDA_ENTRY
#define STO_CUDA_ENTRY 0x10
#endif

#define TC_CUDA

#define LISTING_HEADER "CUDA SASS GAS "

/* The target BFD architecture.  */
#define TARGET_ARCH bfd_arch_cuda
#define TARGET_MACH 0

extern const char *cuda_target_format (void);
#define TARGET_FORMAT cuda_target_format ()

/* Cubins are little-endian for every supported SM generation.  */
#ifndef TARGET_BYTES_BIG_ENDIAN
#define TARGET_BYTES_BIG_ENDIAN 0
#endif

/* SASS text uses // comments.  */
#define DOUBLESLASH_LINE_COMMENTS 1

/* No special .word handling.  */
#define WORKING_DOT_WORD

/* symbolS is defined by as.h; declare it so this header can be used on
   its own.  Repeating the typedef is valid in C11.  */
struct symbol;
typedef struct symbol symbolS;

/* Mark functions as CUDA entry points in st_other.  */
extern void cuda_frob_symbol (symbolS *, int *);
#define obj_frob_symbol(sym, punt) cuda_frob_symbol ((sym), &(punt))

extern void cuda_elf_final_processing (void);
#define elf_tc_final_processing cuda_elf_final_processing

extern void cuda_post_relax_hook (void);
#define md_post_relax_hook cuda_post_relax_hook ()

/* Values passed to md_apply_fix do not include the symbol value.  */
#define MD_APPLY_SYM_VALUE(FIX) 0

/* Operand kinds understood by the SASS encoders.  The names follow the
   printed forms: GPR/UGPR (uniform), predicates, immediates, memory,
   constant banks, descriptors, TMEM/vector operands, special registers,
   barrier ids and symbolic targets.  */

enum cuda_operand_kind
{
  CUDA_OP_GPR = 0,
  CUDA_OP_UGPR,
  CUDA_OP_PRED,
  CUDA_OP_UPRED,
  CUDA_OP_IMM,
  CUDA_OP_MEM,
  CUDA_OP_CBANK,
  CUDA_OP_DESC,
  CUDA_OP_TMEM,
  CUDA_OP_VECTOR,
  CUDA_OP_SYSREG,
  CUDA_OP_BARRIER,
  CUDA_OP_SYMBOL,
  CUDA_OP_STRING
};

/* Per-operand flags.  A leading '-' on a register sets NEGATE; a leading
   '-' on a number is part of the value and leaves NEGATE clear.  '!'
   sets COMPLEMENT, '~' sets COMPLEMENT on registers.  */
#define CUDA_OPF_NEGATE     0x01	/* -Rn  */
#define CUDA_OPF_COMPLEMENT 0x02	/* ~Rn / ~URn   */
#define CUDA_OPF_ABSOLUTE   0x04	/* |Rn|         */
#define CUDA_OPF_UNIFORM    0x08	/* operand lives in the uniform path  */
#define CUDA_OPF_FLOAT      0x10	/* immediate is a floating-point value  */
/* Rn.reuse: the operand-reuse flag of the register's field.  It is a bit
   of the control word (122..124 on sm_70..sm_90), set by the encoder from
   the register's field; see cuda-enc.c.  */
#define CUDA_OPF_REUSE      0x20
/* The immediate was written as a decimal number (as opposed to a
   hexadecimal literal, which spells the bits of the field).  A decimal
   number in a floating-point field is the value of the constant, which
   is what the disassembler prints.  */
#define CUDA_OPF_DECIMAL    0x40
/* The immediate was written as a hexadecimal literal: it spells the bits
   of the field, not a value.  */
#define CUDA_OPF_HEX        0x80
/* A memory address indexed by a uniform register, [Rn+URm] or
   [Rn+URm+off] (LDS), or the UR of desc[URm][Rn.64+off]: the uniform
   register is in UREG.  */
#define CUDA_OPF_UREG_INDEX 0x100
/* [Rn.X4]: the shared-memory address register is scaled by four (LDS,
   bit 78 of the word, as nvdisasm prints it).  */
#define CUDA_OPF_SCALE_X4   0x200
/* [Rn.U32+URm+off]: the uniform-window layout of a global address, the
   base register 32 bits wide (bit 90 clear).  */
#define CUDA_OPF_U32        0x400
/* [Rn.X8] / [Rn.X16]: the other LDS strides (field 79..78: X4 = 1,
   X8 = 2, X16 = 3).  */
#define CUDA_OPF_SCALE_X8   0x800
#define CUDA_OPF_SCALE_X16  0x1000
/* The operand is the zero register of its file ("RZ", "URZ").  The
   number of the zero register depends on the width of the field it goes
   into: the all-ones value of an eight-bit field is 0xff, so "URZ" is
   not the register 63 there.  The flag says which of the two the
   source named.  */
#define CUDA_OPF_ZERO        0x2000
/* The operand names the PC register of an RPCMOV ("Rpc.LO" or
   "Rpc.HI"): the RpcN field of the encoding, whose two values the
   header names KEYWORD_PC_REG_RPC_LO (0) and KEYWORD_PC_REG_RPC_HI (1).
   The flag says the operand fills that field and no other one, so a
   source cannot spell it where the row has no such field.  */
#define CUDA_OPF_PCREG       0x4000

/* One parsed operand.  Only the fields relevant to KIND are meaningful;
   REG is ~0U when a memory-like operand has no base register.  */
struct cuda_operand
{
  enum cuda_operand_kind kind;
  unsigned int reg;
  unsigned int ureg;		/* DESC uniform base register  */
  unsigned int bank;		/* CBANK bank, ~0U if unknown  */
  long long imm;		/* immediate or memory offset  */
  double fimm;			/* floating-point immediate  */
  unsigned int width;		/* 32/64/128 when printed as .N  */
  unsigned int flags;
  unsigned int column;		/* 1-based column of the token  */
  const char *name;		/* SYSREG/SYMBOL/STRING text  */
};

#define CUDA_MAX_OPERANDS 12

/* A parsed instruction.  MNEMONIC includes modifier suffixes as printed
   by the disassembler; the guard is separate.  GUARD is 0..7 with 7
   meaning PT (no guard); GUARD_NEG selects @!P.  */
struct cuda_insn_request
{
  const char *mnemonic;
  unsigned int mach;
  unsigned int guard;
  unsigned int guard_neg;
  unsigned int guard_uniform;	/* @UP0/@UPT guard  */
  unsigned int nops;
  unsigned long long control;
  unsigned int has_control;
  unsigned int has_bra32;
  unsigned int bra32;
  bfd_vma pc;
  struct cuda_operand ops[CUDA_MAX_OPERANDS];
};

/* A relocation the encoder wants gas to emit.  OP_INDEX names the
   symbolic operand; OFFSET is the byte offset inside the instruction.  */
struct cuda_reloc_request
{
  unsigned int op_index;
  unsigned int offset;
  unsigned int size;
  bfd_signed_vma addend;	/* added to the symbol value  */
  unsigned int pcrel;		/* target is a PC-relative displacement  */
  bfd_reloc_code_real_type type;
};

struct cuda_encode_result
{
  unsigned char bytes[16];
  unsigned int len;
  unsigned int nrelocs;
  struct cuda_reloc_request relocs[2];
};

/* The encoder entry point, provided by config/cuda-enc.c.  It is a strong
   reference: the encoder object is always part of the target, so a missing
   definition is a build error rather than a run-time fallback.  */
typedef bool cuda_encode_fn (const struct cuda_insn_request *,
			     struct cuda_encode_result *,
			     const char **);
extern bool cuda_encode_insn (const struct cuda_insn_request *,
			      struct cuda_encode_result *,
			      const char **);

#endif /* TC_CUDA_H */
