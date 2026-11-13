/* SASS decode tables for NVIDIA cubin support in binutils.
   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of GNU binutils.

   This program is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 3, or (at your option)
   any later version.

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

/* Operand kinds.  The first eight are the Volta+ vocabulary; the rest
   exist so that masked-table families (Maxwell/Pascal, Hopper, Blackwell)
   can describe their operands without inventing another structure.  A
   printer that does not understand a kind must skip it, never print a
   raw number as if it were an operand.  */

enum cuda_sass_operand_kind
{
  CUDA_SASS_OP_IMPLICIT = 0,
  CUDA_SASS_OP_GUARD,
  CUDA_SASS_OP_PRED,
  CUDA_SASS_OP_GPR,
  CUDA_SASS_OP_UGPR,
  CUDA_SASS_OP_IMM,
  CUDA_SASS_OP_MEM,
  CUDA_SASS_OP_BAR,
  /* Printed as a suffix on the token they belong to (neg, abs, cache
     policy, size, rounding mode, ...).  */
  CUDA_SASS_OP_MODIFIER,
  /* Special register number/name (S2R source, barrier slot, ...).  */
  CUDA_SASS_OP_SYSREG,
  /* Texture/surface/global descriptor selector.  */
  CUDA_SASS_OP_DESCRIPTOR,
  /* Tensor-memory address component.  */
  CUDA_SASS_OP_TMEM,
  /* Vector operand: several register fields printed as one token.  */
  CUDA_SASS_OP_VECTOR,
  /* Constant-bank source c[bank][addr]: the bank field (part 0) and the
     word address field (part 1) of one token.  */
  CUDA_SASS_OP_CBANK
};

/* Operand position within the printed token.  Token 0 is reserved for the
   guard; TOKEN_NONE means "this operand is its own token".  A token is a
   group of fields printed as one comma-separated operand (memory base plus
   offset, register plus modifiers); PART orders the fields inside it.  */

#define CUDA_SASS_TOKEN_NONE 0xff

/* PART of a predicate operand (kind CUDA_SASS_OP_PRED): the operand is
   optional.  The encoding header's short encoder fixes it to PT, so the
   assembler supplies PT when the source leaves it out, and NVIDIA's
   disassembler leaves it out when it holds PT.  Set by
   nvbinutils/tools/gen_sass_tables.py.  The Blackwell tables use PART for
   the position of a field inside its token (values 0..12), so the mark is
   a bit of its own.  */

#define CUDA_SASS_PART_OPTIONAL_PT 0x80

/* PART of a one-bit modifier whose BASE is a source operand: the header's
   <R>_NEG parameter (printed "-R") or <R>_INV (printed "~R").  */

#define CUDA_SASS_PART_NEGATE 0x40
#define CUDA_SASS_PART_INVERT 0x20

/* PART of an immediate operand that the header's short encoder fixes to
   0: it is optional, and NVIDIA leaves it out when it is 0.  */

#define CUDA_SASS_PART_OPTIONAL_ZERO 0x10

/* PART of an immediate whose NVIDIA encoder shape calls the source SI
   (signed immediate), as distinct from I/UI.  */

#define CUDA_SASS_PART_SIGNED_IMM 0x08

/* One operand: a bit range in the 128-bit instruction.  Bits 0..63 are in
   the LO word, 64..127 in the HI word.  TOKEN/PART group fields that form
   one printed operand; BASE is the operand index of the register a memory
   operand is based on (or of the token owner for a modifier), or 0xff.
   NAME is used by the generator's reports and by debugging output.  */

struct cuda_sass_operand
{
  unsigned char width;
  unsigned char hi;
  unsigned char lo;
  unsigned char kind;
  unsigned char token;
  unsigned char part;
  unsigned char base;
  const char *name;
};

/* Opcode extension bit 91: a table entry is valid for one value of the
   13th opcode bit, or for either value.  */

#define CUDA_SASS_BIT91_ANY 0xff

/* One encoding.  OPCODE holds the low 12 opcode bits; BIT91 the 13th.
   MATCH/VALUE are the bits this encoding fixes in the 128-bit instruction
   (the discriminator for variants that share OPCODE): an entry matches
   when (instruction & MATCH) == VALUE.  VALUE must be a subset of MATCH.
   Bits 127..105 are scheduling/control and must not appear in MATCH; the
   generator enforces both rules.  A zero mask is the canonical entry.  */

struct cuda_sass_insn
{
  unsigned short opcode;
  unsigned char bit91;
  unsigned char nops;
  unsigned short first_op;
  unsigned long long match_lo, value_lo;
  unsigned long long match_hi, value_hi;
  const char *mnemonic;
};

struct cuda_sass_table
{
  const char *name;
  const struct cuda_sass_insn *insns;
  unsigned int count;
  const struct cuda_sass_operand *ops;
};

/* The printed name of an instruction, as NVIDIA's own disassembler spells
   it.  The suffix of a name ("SHF.R.S32.HI", "IMAD.MOV.U32") is a
   property of the instruction word, not of the row a decoder happens to
   pick, so the names the corpus confirms are kept in a table of their
   own: an entry applies to every instruction whose word agrees with a
   harvested one on the bits that spell the name.  The table is generated
   from the harvested printed forms; see
   nvbinutils/tools/gen_printed_names.py.  */

struct cuda_sass_printed
{
  unsigned short opcode;
  unsigned char bit91;
  unsigned char pad;
  unsigned long long match_lo, value_lo;
  unsigned long long match_hi, value_hi;
  const char *name;
};

extern const struct cuda_sass_table cuda_sass_gv10x_table;
extern const struct cuda_sass_table cuda_sass_tu10x_table;
extern const struct cuda_sass_table cuda_sass_ga10x_table;

/* Blackwell tables, generated from the MIT blackwell-isa JSON.  */
extern const struct cuda_sass_table cuda_sass_blackwell_sm100a_table;
extern const struct cuda_sass_table cuda_sass_blackwell_sm103a_table;
extern const struct cuda_sass_table cuda_sass_blackwell_sm120_table;
extern const struct cuda_sass_table cuda_sass_blackwell_sm121a_table;

#endif /* CUDA_SASS_H */
