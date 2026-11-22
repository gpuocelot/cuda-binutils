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
  uint16_t first_form;		/* first entry of this row's form table */
  uint16_t nforms;		/* number of printed forms seen for it */
  uint8_t flags;
  uint64_t match, value;
  const char *mnemonic;
  const char *name;
  const char *mods;		/* "name@bit,..." for kind-8 modifier fields */
  /* The structural discriminator of the row: the shape of its operand
     list ("4:gpr,gpr,gpr,gpr").  The corpus facts are grouped by the
     printed form and this discriminator, and the encoder looks them up
     by the same key.  */
  const char *disc;
  /* Bits 64..127 of match/value (zero for most rows).  */
  uint64_t match_hi, value_hi;
};

/* What the corpus says about one printed form of one encoding row.

   The disassembler prints a modifier only when its value is not "silent",
   so the printed form does not name every modifier of the instruction.
   Grouping the corpus by the printed form (and not by the row) is what
   makes the remaining modifier bits unambiguous: within one printed form
   they have one value, while the same row carries different values in
   different forms (LD_SIMMOFFSET is LD.STRONG.GPU, LD.64.STRONG.GPU and
   LD.E.STRONG.SYS, and their sz and cop differ).

   MASK is the set of bits the encoder has to fill from the corpus: the
   bits no field of the row covers, plus the modifier bits.  VALUE is what
   those bits hold in this form.  MODVAR names the modifier bits that
   differ between the instances of this form; the encoder refuses such a
   form instead of guessing.  */

struct cuda_enc_form
{
  const char *form;		/* the printed form, e.g. "LD.E.STRONG.GPU" */
  uint64_t mask_lo, mask_hi;
  uint64_t value_lo, value_hi;
  uint64_t modvar_lo, modvar_hi;
  /* The modifier bits that differ between corpus words printing the SAME
     text (the whole line, operands included): the text does not carry
     them, so the encoder refuses the form rather than fill them.  */
  uint64_t hidden_lo, hidden_hi;
  /* The architectures that evidence is from: bit (mach - 64).  */
  uint32_t hidden_machs;
  /* The bits of the row's predicate operands (and their "!") that hold
     one value in every corpus word of this form, and that value.  A
     predicate the text leaves out is filled from here, never assumed.  */
  uint64_t predfix_lo, predfix_hi, predval_lo, predval_hi;
  /* The number of distinct words of this form (of the bits MASK covers)
     in the corpus.  One means that every corpus word of the form agrees
     on every bit the encoder fills from it: the printed form determines
     them all, and a source that leaves one of them out (the uniform
     register of a RED row) can be encoded from the form.  More than one
     means that the corpus words of the form disagree somewhere in the
     mask: the bits that disagree are the ones the source has to state,
     and the encoder refuses the ones it cannot.  */
  uint32_t variants;
  /* The architecture the facts are from: 0 for the facts of the family
     (the corpus of every architecture the family covers), and the
     architecture itself for the facts of one architecture only.  An
     architecture the family covers prints forms the others do not
     (LDG.E.128 on sm_90), and a form means different bits on two
     architectures, so the facts of one architecture are kept apart from
     the facts of the family.  The encoder takes the facts of its own
     architecture when it has them, and the facts of the family
     otherwise.  */
  uint32_t mach;
};

struct cuda_enc_default
{
  const char *family;
  uint16_t opcode;
  const char *name;
  /* The value of the row's negation bit (the "!" the printer writes in
     front of the predicate it spells out), or -1 for a row that has no
     such bit.  The corpus facts of a row that has one are recorded per
     value: the predicate the printer writes negated and the one it writes
     plain are different printed forms.  */
  int8_t neg;
  uint64_t mask_lo, mask_hi, value_lo, value_hi;
  /* Modifier (kind 8) bits: their mask, the corpus majority value and the
     bits that differ across corpus instances.  The encoder has no source
     syntax for these, so a varying non-zero majority cannot be reproduced
     from an unsuffixed source line and must be refused rather than guessed.  */
  uint64_t modmask_lo, modmask_hi, mod_lo, mod_hi, modvar_lo, modvar_hi;
  /* The predicate field the printed form does not spell out at all: its
     bits, the corpus value of those bits and the bits on which the
     corpus instances disagree.  A corpus that disagrees cannot be
     encoded: the encoder refuses instead of guessing.  */
  uint64_t implmask_lo, implmask_hi, implval_lo, implval_hi;
  uint64_t implvar_lo, implvar_hi;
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
extern const struct cuda_enc_form cuda_enc_forms[];
extern const unsigned int cuda_enc_forms_count;

/* Row flags.  */
#define CUDA_ENC_F_BRANCH     1	/* PC-relative branch immediate */
#define CUDA_ENC_F_IMPLICIT_PT 2	/* printer omits the PT predicate */
/* The printer leaves out the row's two predicate groups when both are PT
   (an IADD3 prints as `IADD3 Rd, Ra, Sb, Rc'): a source with two operands
   fewer than the row has groups means PT, PT.  The rule is
   nvbinutils/enc/volta.py:_OMITTED_PT_PAIR.  */
#define CUDA_ENC_F_OMIT_PT_PAIR 4
/* The printer leaves out a predicate of the row that is PT (ga10x IADD3
   carry-outs, LOP3.LUT Pu, R2UR, BREAK): a predicate group the source
   does not spell is PT.  The rule is
   nvbinutils/enc/volta.py:_OPTIONAL_PT_FAMILY.  */
#define CUDA_ENC_F_OPTIONAL_PT 8
/* The row's last operand group is a predicate the header's short encoder
   fixes to PT: a source that leaves it out means PT.  */
#define CUDA_ENC_F_SHORT_PT_LAST 16
/* The row is a row of its own: it carries one printed name and the
   corpus facts of that name, and the source has to spell that name.
   The rows of the header table carry a mnemonic that names the leading
   parts of the names they print (LDG prints LDG.E, LDG.E.128 and
   LDG.E.U8), but a row of its own carries the modifier bits of ONE
   name, and a source that spells a longer name would be encoded with
   the modifier bits of the shorter one.  */
#define CUDA_ENC_F_EXACT_NAME 32

#endif
