/* cuda-enc-blackwell.c -- SASS encoder for Blackwell (sm_100..sm_121).

   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of GAS, the GNU Assembler.

   GAS is free software; you can redistribute it and/or modify it under
   the terms of the GNU General Public License as published by the Free
   Software Foundation; either version 3, or (at your option) any later
   version.  */

#include "as.h"
#include "cuda-enc-arch.h"

#include <stdio.h>
#include <string.h>

/* The encoder reads the rows of gas/config/cuda-enc-blackwell-tab.c.
   Those rows are the decode tables of the disassembler: a row carries
   the MATCH/VALUE the decoder uses to tell the variants of one
   instruction apart, and the operand fields the decoder prints.  An
   encoding built from a row therefore decodes to the text it was built
   from, and the encoder cannot pick a different variant than the
   decoder.

   The rules:

     * the printed form names the row.  The mnemonic of the source must
       be the mnemonic of the row, and the operands of the source must be
       the operands of the row, in the order the tokens of the row give.
       A row whose operand list the text does not spell (a predicate the
       disassembler leaves out, a descriptor, a constant bank) is
       refused: the text does not say what those bits are.

     * a bit the printed form does not name is never invented.  The bits
       that neither the fixed bits nor a field of the row describes are
       filled with the value the corpus observed for that row, which the
       table carries; a row whose modifier bits differ between the
       instances of the corpus is refused, naming the bits.

     * the control word is never invented either.  The bits 105..127 are
       not part of the instruction the text describes: they come from
       the `.control' directive, and without one they are zero (the
       assembler warns about that).

   Everything the encoder does not model is refused with a diagnostic
   that names what is not modelled.  */

/* The instruction word: the bits 0..63 in LO, the bits 64..127 in HI.  */
struct bw_word
{
  uint64_t lo, hi;
};

/* The control word: the bits 105..127 of the instruction word.  */
#define BW_CONTROL_FIRST 105
#define BW_CONTROL_LAST 127
#define BW_CONTROL_MASK ((((uint64_t) 1 << 23) - 1) << (BW_CONTROL_FIRST - 64))

/* The bit of the instruction word that says the guard is negated (the
   "@!P0" of the printed form); it is not part of the guard field.  */
#define BW_GUARD_NEG_BIT 15

/* The maximum number of printed operands of a row.  */
#define BW_MAX_SLOTS 8

/* One printed operand of a row: the field the disassembler prints and
   the modifier fields of the same token (the ".reuse" of a register,
   the "-R" of a negated register, the "!" of a negated predicate).  */
struct bw_slot
{
  unsigned int token;
  const struct cuda_enc_bw_op *main;
  /* The other fields of a composite operand: the descriptor register
     and the offset of a global address, which the text names in one
     operand ("desc[UR6][R2.64+0x8]").  */
  const struct cuda_enc_bw_op *desc;
  const struct cuda_enc_bw_op *off;
  /* The constant bank of an address ("c[0x0][0x37c]"): the composite
     field of the token that holds the bank and the offset.  */
  const struct cuda_enc_bw_op *cbank;
  /* The two fields of a branch displacement: the low 8 bits of the
     count at the bits 16..23 and the high 48 bits at the bits 34..81.  */
  const struct cuda_enc_bw_op *branch_lo;
  const struct cuda_enc_bw_op *branch_hi;
  const struct cuda_enc_bw_op *mods[4];
  unsigned int nmods;
};

static char bw_err[512];
static char bw_msg[512];

/* The generated tables.  They are included here rather than compiled as
   a second object, for the reason gas/config/tc-cuda.c gives: the
   assembler links only the target's own object, so the tables have to be
   part of it.  */
#include "cuda-enc-blackwell-tab.c"

/* The table of the architecture.  */
static const struct cuda_enc_bw_table *
bw_table_for_mach (unsigned int mach)
{
  switch (mach)
    {
    case 100: case 101:
      return &cuda_enc_bw_sm100a;
    case 103: case 110:
      return &cuda_enc_bw_sm103a;
    case 120:
      return &cuda_enc_bw_sm120;
    case 121:
      return &cuda_enc_bw_sm121a;
    default:
      return NULL;
    }
}

static uint64_t
bw_mask (unsigned int width)
{
  return width >= 64 ? ~(uint64_t) 0 : (((uint64_t) 1 << width) - 1);
}

/* The bits of OP, as a mask in the two halves of the word.  A field may
   cross the boundary of the halves: the 48-bit field of a branch
   displacement sits at the bits 34..81.  */
static void
bw_op_bits (const struct cuda_enc_bw_op *op, uint64_t *mlo, uint64_t *mhi)
{
  uint64_t m = bw_mask (op->width);
  unsigned int lo = op->lo, hi = op->hi;

  *mlo = 0;
  *mhi = 0;
  if (hi < 64)
    *mlo = m << lo;
  else if (lo >= 64)
    *mhi = m << (lo - 64);
  else
    {
      unsigned int n = 64 - lo;	/* the bits in the low half */

      *mlo = (m & (((uint64_t) 1 << n) - 1)) << lo;
      *mhi = m >> n;
    }
}

static void
bw_put_field (const struct cuda_enc_bw_op *op, struct bw_word *w, uint64_t v)
{
  uint64_t m = bw_mask (op->width);
  unsigned int lo = op->lo, hi = op->hi;

  if (hi < 64)
    {
      unsigned int n = hi - lo + 1;

      w->lo = (w->lo & ~(m << lo)) | ((v & (((uint64_t) 1 << n) - 1)) << lo);
      return;
    }
  if (lo >= 64)
    {
      unsigned int n = hi - lo + 1;

      w->hi = (w->hi & ~(m << (lo - 64)))
	      | ((v & (((uint64_t) 1 << n) - 1)) << (lo - 64));
      return;
    }
  {
    /* The field crosses the boundary of the two halves.  */
    unsigned int n = 64 - lo;	/* the bits in the low half */

    w->lo = (w->lo & ~((m & (((uint64_t) 1 << n) - 1)) << lo))
	    | ((v & (((uint64_t) 1 << n) - 1)) << lo);
    w->hi = (w->hi & ~(m >> n)) | ((v >> n) & (m >> n));
  }
}

/* The bit numbers of a pair of masks, as "63, 66..79".  */
static void
bw_format_bits (char *buf, size_t size, uint64_t lo, uint64_t hi)
{
  unsigned int b;
  size_t n = 0;
  bool first = true;

  buf[0] = '\0';
  for (b = 0; b < 128 && n + 16 < size; b++)
    {
      uint64_t bit = (b < 64) ? ((uint64_t) 1 << b)
			      : ((uint64_t) 1 << (b - 64));
      unsigned int end;

      if (b < 64 ? ((lo & bit) == 0) : ((hi & bit) == 0))
	continue;
      for (end = b + 1; end < 128; end++)
	{
	  uint64_t e = (end < 64) ? ((uint64_t) 1 << end)
				   : ((uint64_t) 1 << (end - 64));

	  if (end < 64 ? ((lo & e) == 0) : ((hi & e) == 0))
	    break;
	}
      n += (size_t) snprintf (buf + n, size - n, "%s%u", first ? "" : ", ", b);
      if (end > b + 1)
	n += (size_t) snprintf (buf + n, size - n, "..%u", end - 1);
      first = false;
      b = end - 1;
    }
}

/* The bits of the fields of one operand: the bits the printed form
   does not say what they are when it does not name that operand.  */
static void
bw_slot_bits (const struct bw_slot *s, uint64_t *lo, uint64_t *hi)
{
  const struct cuda_enc_bw_op *fields[12];
  unsigned int n = 0, i, j;

  if (s->main != NULL)
    fields[n++] = s->main;
  if (s->desc != NULL)
    fields[n++] = s->desc;
  if (s->off != NULL)
    fields[n++] = s->off;
  if (s->cbank != NULL)
    fields[n++] = s->cbank;
  if (s->branch_lo != NULL)
    fields[n++] = s->branch_lo;
  if (s->branch_hi != NULL)
    fields[n++] = s->branch_hi;
  for (j = 0; j < s->nmods && n < 12; j++)
    fields[n++] = s->mods[j];
  *lo = 0;
  *hi = 0;
  for (i = 0; i < n; i++)
    {
      uint64_t mlo, mhi;

      bw_op_bits (fields[i], &mlo, &mhi);
      *lo |= mlo;
      *hi |= mhi;
    }
}

/* The bits of the word that neither the fixed bits nor a field of the
   row describes.  These are the bits the printed form does not name.  */
static void
bw_uncovered (const struct cuda_enc_bw_table *tab,
	      const struct cuda_enc_bw_insn *row, uint64_t *lo, uint64_t *hi)
{
  unsigned int i;

  *lo = ~row->match_lo;
  *hi = ~row->match_hi;
  for (i = 0; i < row->nops; i++)
    {
      const struct cuda_enc_bw_op *op = &tab->ops[row->first_op + i];
      uint64_t mlo, mhi;

      bw_op_bits (op, &mlo, &mhi);
      *lo &= ~mlo;
      *hi &= ~mhi;
    }
  /* The control word is not part of the instruction.  */
  *hi &= ~BW_CONTROL_MASK;
}

/* The printed operands of a row: the tokens of the row, in order, with
   the modifier fields of the token attached to it.  The guard is not an
   operand: it is the "@P0" of the printed form.

   Returns false when the row has an operand layout the encoder does not
   model (a token with two operands, a field that crosses the boundary
   of the two halves of the word, too many operands).  */
static bool
bw_build_slots (const struct cuda_enc_bw_table *tab,
		const struct cuda_enc_bw_insn *row, struct bw_slot *slots,
		unsigned int *nslots, const char **why)
{
  unsigned int i, j;
  int guard_token = -1;

  *nslots = 0;
  for (i = 0; i < row->nops; i++)
    {
      const struct cuda_enc_bw_op *op = &tab->ops[row->first_op + i];

      if (op->lo + op->width - 1 != op->hi)
	{
	  *why = "the extent of a field of this encoding is not what the "
		 "table says";
	  return false;
	}
      if (op->kind == CUDA_ENC_BW_GUARD)
	guard_token = op->token;
    }

  for (i = 0; i < row->nops; i++)
    {
      const struct cuda_enc_bw_op *op = &tab->ops[row->first_op + i];
      struct bw_slot *s = NULL;
      unsigned int token = op->token;

      if (guard_token >= 0 && token == (unsigned int) guard_token)
	{
	  /* The token of the guard is the token of the guard: a field
	     that shares it is not an operand of the row, and the row
	     would drop it silently.  The row is not one this encoder
	     can fill from the text, so it is not usable.  */
	  if (op->kind != CUDA_ENC_BW_GUARD)
	    {
	      *why = "this encoding puts a field in the token of the "
		     "guard, so the encoder cannot fill it from the text";
	      return false;
	    }
	  continue;			/* the guard.  */
	}
      if (op->kind == CUDA_ENC_BW_IMPLICIT)
	continue;			/* not an operand.  */
      /* The two fields of a branch displacement are one operand: the
	 target the source spells.  */
      if (op->name != NULL
	  && (strcmp (op->name, "imm_shr2") == 0
	      || strcmp (op->name, "imm_shr10") == 0))
	{
	  for (j = 0; j < *nslots; j++)
	    if (slots[j].token == token)
	      {
		s = &slots[j];
		break;
	      }
	  if (s == NULL)
	    {
	      if (*nslots >= BW_MAX_SLOTS)
		{
		  *why = "this encoding has more operands than the "
			 "encoder models";
		  return false;
		}
	      s = &slots[(*nslots)++];
	      s->token = token;
	      s->main = NULL;
	      s->desc = NULL;
	      s->off = NULL;
	      s->cbank = NULL;
	      s->branch_lo = NULL;
	      s->branch_hi = NULL;
	      s->nmods = 0;
	    }
	  if (strcmp (op->name, "imm_shr2") == 0)
	    {
	      if (s->branch_lo != NULL)
		{
		  *why = "this encoding has two branch displacements";
		  return false;
		}
	      s->branch_lo = op;
	    }
	  else
	    {
	      if (s->branch_hi != NULL)
		{
		  *why = "this encoding has two branch displacements";
		  return false;
		}
	      s->branch_hi = op;
	    }
	  continue;
	}
      /* The constant bank of an address is a field of its own, not a
	 suffix of the token.  */
      if (op->name != NULL
	  && (strcmp (op->name, "cm16_off") == 0
	      || strcmp (op->name, "cm17_off") == 0))
	{
	  for (j = 0; j < *nslots; j++)
	    if (slots[j].token == token)
	      {
		s = &slots[j];
		break;
	      }
	  if (s == NULL)
	    {
	      if (*nslots >= BW_MAX_SLOTS)
		{
		  *why = "this encoding has more operands than the "
			 "encoder models";
		  return false;
		}
	      s = &slots[(*nslots)++];
	      s->token = token;
	      s->main = NULL;
	      s->desc = NULL;
	      s->off = NULL;
	      s->cbank = NULL;
	      s->branch_lo = NULL;
	      s->branch_hi = NULL;
	      s->nmods = 0;
	    }
	  if (s->cbank != NULL)
	    {
	      *why = "this encoding has two constant banks";
	      return false;
	    }
	  s->cbank = op;
	  continue;
	}
      if (op->kind == CUDA_ENC_BW_MODIFIER)
	continue;			/* a suffix of its token.  */
      /* An operand that is its own token gets one of its own.  */
      if (token == 0xff)
	token = 0x100 + i;
      for (j = 0; j < *nslots; j++)
	if (slots[j].token == token)
	  {
	    s = &slots[j];
	    break;
	  }
      if (s == NULL)
	{
	  if (*nslots >= BW_MAX_SLOTS)
	    {
	      *why = "this encoding has more operands than the encoder "
		     "models";
	      return false;
	    }
	  s = &slots[(*nslots)++];
	  s->token = token;
	  s->main = NULL;
	  s->desc = NULL;
	  s->off = NULL;
	  s->cbank = NULL;
	  s->branch_lo = NULL;
	  s->branch_hi = NULL;
	  s->nmods = 0;
	}
      if (s->main == NULL)
	s->main = op;
      else if (op->kind == CUDA_ENC_BW_DESCRIPTOR && s->desc == NULL)
	s->desc = op;
      else if ((op->kind == CUDA_ENC_BW_IMM || op->kind == CUDA_ENC_BW_MEM)
	       && s->off == NULL)
	s->off = op;
      else
	{
	  *why = "this encoding has a composite operand (a constant bank "
		 "or a memory operand), which the encoder does not model";
	  return false;
	}
    }

  for (i = 0; i < row->nops; i++)
    {
      const struct cuda_enc_bw_op *op = &tab->ops[row->first_op + i];
      struct bw_slot *s = NULL;
      unsigned int token = op->token;

      if (op->kind != CUDA_ENC_BW_MODIFIER)
	continue;
      if (token == 0xff)
	continue;			/* a modifier without an operand.  */
      for (j = 0; j < *nslots; j++)
	if (slots[j].token == token)
	  {
	    s = &slots[j];
	    break;
	  }
      if (s == NULL)
	continue;			/* a modifier without an operand.  */
      if (s->nmods >= 4)
	{
	  *why = "this encoding has more modifiers on one operand than "
		 "the encoder models";
	  return false;
	}
      s->mods[s->nmods++] = op;
    }
  return true;
}

/* The name of a kind of source operand.  */
static const char *
bw_operand_kind_name (enum cuda_operand_kind kind)
{
  switch (kind)
    {
    case CUDA_OP_GPR: return "a general register";
    case CUDA_OP_UGPR: return "a uniform register";
    case CUDA_OP_IMM: return "an immediate";
    case CUDA_OP_PRED: return "a predicate";
    case CUDA_OP_UPRED: return "a uniform predicate";
    case CUDA_OP_SYSREG: return "a special register";
    case CUDA_OP_MEM: return "a memory operand";
    case CUDA_OP_CBANK: return "a constant bank operand";
    case CUDA_OP_DESC: return "a descriptor";
    case CUDA_OP_TMEM: return "a tensor memory operand";
    case CUDA_OP_VECTOR: return "a vector operand";
    case CUDA_OP_BARRIER: return "a barrier";
    case CUDA_OP_SYMBOL: return "a symbol";
    default: return "an operand";
    }
}

/* The name of the kind of source operand a field of a row takes.  */
static const char *
bw_field_kind_name (int kind)
{
  switch (kind)
    {
    case CUDA_OP_GPR: return "a general register";
    case CUDA_OP_UGPR: return "a uniform register";
    case CUDA_OP_IMM: return "an immediate";
    case CUDA_OP_PRED: return "a predicate";
    case CUDA_OP_SYSREG: return "a special register";
    default: return "an operand";
    }
}

/* The kind of source operand a field of a row takes, or -1 when the
   field is not one the encoder fills from the source.  */
static int
bw_field_kind (const struct cuda_enc_bw_op *op)
{
  if (op == NULL)
    return -1;
  switch (op->kind)
    {
    case CUDA_ENC_BW_GPR:
      return CUDA_OP_GPR;
    case CUDA_ENC_BW_UGPR:
      return CUDA_OP_UGPR;
    /* The descriptor register of an address is a uniform register: the
       row of an LDCU names it as a field of its own (the generator
       gives the field a token of its own, see
       nvbinutils/tools/gen_cuda_enc_blackwell.py), and the printed form
       names it as an operand of its own.  */
    case CUDA_ENC_BW_DESCRIPTOR:
      return CUDA_OP_UGPR;
    case CUDA_ENC_BW_IMM:
      return CUDA_OP_IMM;
    case CUDA_ENC_BW_PRED:
      return CUDA_OP_PRED;
    case CUDA_ENC_BW_SYSREG:
      return CUDA_OP_SYSREG;
    default:
      return -1;
    }
}

/* The value of an immediate field.  The plain immediate field holds an
   integer, the "f32" and "f16" fields a floating-point constant; a
   scaled one and a sub-immediate are not modelled.  The "hsel" and
   "h0nh1" fields of a Blackwell HFMA2 (the half-select of a source and
   the "h0 or not h1" bit) hold an integer too: NVIDIA's text leaves
   them out, so the lossless text names them and the encoder reads them
   from it.  A value that does not fit the field of the row is reported
   with the width of the field: the text says what the value is, the
   field says how many bits of the word it can hold.  */
static bool
bw_immediate_value (const struct cuda_enc_bw_op *op,
		    const struct cuda_operand *src, const char *mnemonic,
		    unsigned int mach, uint64_t *value, const char **why)
{
  int64_t minv, maxv;

  if (op->name == NULL)
    return false;
  if (strncmp (op->name, "f32", 3) == 0 || strncmp (op->name, "f16", 3) == 0)
    {
      unsigned int bits = 0;
      unsigned int kind = (op->name[1] == '3') ? K_F32 : K_F16;

      /* A floating-point constant is what this field holds: the
	 disassembler prints it as its decimal value ("1.9375"), and the
	 source spells that value.  */
      if (!cuda_float_bits (kind, src, op->width, mnemonic, mach, &bits))
	return false;
      *value = bits;
      return true;
    }
  if (strcmp (op->name, "imm") != 0
      && strcmp (op->name, "hsel") != 0
      && strcmp (op->name, "h0nh1") != 0)
    return false;
  if (src->flags & CUDA_OPF_FLOAT)
    return false;		/* a floating-point constant.  */
  if (op->width >= 63)
    {
      minv = INT64_MIN;
      maxv = INT64_MAX;
    }
  else if (src->flags & CUDA_OPF_HEX)
    {
      /* The disassembler prints the field as an unsigned hexadecimal
	 number, so that is what the source spells.  */
      minv = 0;
      maxv = (int64_t) bw_mask (op->width);
    }
  else
    {
      minv = -((int64_t) 1 << (op->width - 1));
      maxv = ((int64_t) 1 << (op->width - 1)) - 1;
    }
  if (src->imm < minv || src->imm > maxv)
    {
      snprintf (bw_err, sizeof bw_err,
		"the value 0x%llx of the immediate of `%s' does not fit the "
		"%u-bit field of this encoding",
		(unsigned long long) src->imm, mnemonic, op->width);
      *why = bw_err;
      return false;
    }
  *value = (uint64_t) src->imm;
  return true;
}

/* The modifiers of the token: the ".reuse", the "-R", the "!" and the
   scale of an address, the four things the printed form spells on an
   operand.  They are the fields of the modifier of the token, and the
   value of each one comes from the source.  Returns false and sets WHY
   when a modifier is not modelled, or when the source spells one the row
   has no field for.  */

static bool
bw_fill_modifiers (const struct bw_slot *s, const struct cuda_operand *src,
		   int want, uint64_t sr_hi, struct bw_word *w,
		   const char **why)
{
  unsigned int j;

  for (j = 0; j < s->nmods; j++)
    {
      const struct cuda_enc_bw_op *mod = s->mods[j];
      uint64_t bit = 0;

      if (mod->name == NULL)
	{
	  *why = "a modifier of this operand is not modelled by the "
		 "encoder";
	  return false;
	}
      if (strcmp (mod->name, "neg") == 0)
	bit = (want == CUDA_OP_PRED)
	      ? ((src->flags & CUDA_OPF_COMPLEMENT) ? 1 : 0)
	      : ((src->flags & CUDA_OPF_NEGATE) ? 1 : 0);
      else if (strcmp (mod->name, "reuse") == 0)
	bit = (src->flags & CUDA_OPF_REUSE) ? 1 : 0;
      else if (strcmp (mod->name, "inv") == 0)
	bit = (src->flags & CUDA_OPF_COMPLEMENT) ? 1 : 0;
      else if (strcmp (mod->name, "abs") == 0)
	bit = (src->flags & CUDA_OPF_ABSOLUTE) ? 1 : 0;
      else if (strcmp (mod->name, "sysreg_hi1") == 0)
	/* The high bit of the special register number, which the
	   field of the token does not hold.  */
	bit = sr_hi;
      else if (strcmp (mod->name, "addr_scale") == 0)
	/* The scale of a shared-memory address: the source spells it
	   ("[R4.X8]"), the field holds the stride of NVIDIA's header
	   (X1 0, X4 1, X8 2, X16 3).  */
	bit = (src->flags & CUDA_OPF_SCALE_X4) ? 1
	      : (src->flags & CUDA_OPF_SCALE_X8) ? 2
	      : (src->flags & CUDA_OPF_SCALE_X16) ? 3 : 0;
      else
	{
	  *why = "a modifier of this operand is not modelled by the "
		 "encoder";
	  return false;
	}
      bw_put_field (mod, w, bit);
    }
  /* A modifier the source spells but the row has no field for.  */
  if (src->flags & CUDA_OPF_REUSE)
    {
      bool have = false;

      for (j = 0; j < s->nmods; j++)
	if (s->mods[j]->name != NULL
	    && strcmp (s->mods[j]->name, "reuse") == 0)
	  have = true;
      if (!have)
	{
	  *why = "the `.reuse' of this operand has no field in this row";
	  return false;
	}
    }
  if ((src->flags & CUDA_OPF_NEGATE) && want != CUDA_OP_PRED)
    {
      bool have = false;

      for (j = 0; j < s->nmods; j++)
	if (s->mods[j]->name != NULL
	    && strcmp (s->mods[j]->name, "neg") == 0)
	  have = true;
      if (!have)
	{
	  *why = "the negation of this operand has no field in this row";
	  return false;
	}
    }
  /* The scale of an address: the source spells it, the row has to have
     a field for it.  */
  if (src->flags & (CUDA_OPF_SCALE_X4 | CUDA_OPF_SCALE_X8 | CUDA_OPF_SCALE_X16))
    {
      bool have = false;

      for (j = 0; j < s->nmods; j++)
	if (s->mods[j]->name != NULL
	    && strcmp (s->mods[j]->name, "addr_scale") == 0)
	  have = true;
      if (!have)
	{
	  *why = "the scale of this operand has no field in this row";
	  return false;
	}
    }
  return true;
}

/* True when one of the slots of the row is a predicate, that is when the
   encoding has a predicate of its own that the printed form can name.  */

static bool
bw_row_has_pred (const struct bw_slot *slots, unsigned int nslots)
{
  unsigned int i;

  for (i = 0; i < nslots; i++)
    if (slots[i].main != NULL
	&& slots[i].main->kind == CUDA_ENC_BW_PRED)
      return true;
  return false;
}

/* True when the printed form names one predicate more than the row has
   operands, and that predicate is the predicate of the instruction and
   not an operand of the encoding.

   The decoder prints the predicate of an instruction whose row has no
   predicate field as a constant: the printed form of a Blackwell
   LOP3.LUT ends in "!PT" and the row of that encoding has no predicate
   operand (opcodes/cuda-dis.c prints ", !PT" when the row it selected
   has none), so the printed form names an operand the encoding does
   not have.  The encoding fixes the predicate: the fixed bits of the
   row carry its value, so the row fills the word without it.

   The predicate has to be PT, the value the decoder prints: a predicate
   that is not PT is a value the encoding does not have, and the row
   cannot fill it.  */

static bool
bw_text_pred_is_fixed (const struct bw_slot *slots, unsigned int nslots,
		       const struct cuda_insn_request *req)
{
  if (req->nops == 0 || nslots + 1 != req->nops)
    return false;
  if (req->ops[req->nops - 1].kind != CUDA_OP_PRED
      || req->ops[req->nops - 1].reg != 7)
    return false;
  return !bw_row_has_pred (slots, nslots);
}

/* Fill the word of one row from the source.  Returns false and sets
   *WHY to the reason the row does not fit the source.  */
/* How far the encoder got with a row.  The refusal that is reported is
   the one of the row that got the furthest: the diagnostic of the last
   row tried is often the least informative one.  */
#define BW_STAGE_LAYOUT	1	/* the operand layout is not modelled */
#define BW_STAGE_COUNT		2	/* the text names other operands */
#define BW_STAGE_KIND		3	/* an operand does not fit its field */
#define BW_STAGE_VALUE		4	/* a value is not modelled */
#define BW_STAGE_BITS		5	/* the bits are not determined */

static bool
bw_fill_row (const struct cuda_enc_bw_table *tab,
	     const struct cuda_enc_bw_insn *row,
	     const struct cuda_insn_request *req, struct bw_word *w,
	     const char **why, int *stage)
{
  struct bw_slot slots[BW_MAX_SLOTS];
  unsigned int nslots = 0, i;
  uint64_t ulo, uhi;

  *stage = BW_STAGE_LAYOUT;
  if (!bw_build_slots (tab, row, slots, &nslots, why))
    return false;
  *stage = BW_STAGE_COUNT;
  if (nslots != req->nops
      && !bw_text_pred_is_fixed (slots, nslots, req))
    {
      if (nslots > req->nops)
	{
	  /* The text names fewer operands than the row has: the bits
	     of the operands it does not name are the ones the text
	     does not say what they are.  The diagnostic names them.  */
	  char bits[256];
	  uint64_t blo = 0, bhi = 0;

	  for (i = req->nops; i < nslots; i++)
	    {
	      uint64_t slo, shi;

	      bw_slot_bits (&slots[i], &slo, &shi);
	      blo |= slo;
	      bhi |= shi;
	    }
	  if (blo == 0 && bhi == 0)
	    snprintf (bw_err, sizeof bw_err,
		      "the printed form of `%s' does not name the operand %u "
		      "of this encoding: the text does not say what its bits "
		      "are; refusing to guess", req->mnemonic, req->nops + 1);
	  else
	    {
	      bw_format_bits (bits, sizeof bits, blo, bhi);
	      snprintf (bw_err, sizeof bw_err,
			"the printed form of `%s' does not name the operand %u "
			"of this encoding: the text does not say what the bits "
			"%s are; refusing to guess", req->mnemonic,
			req->nops + 1, bits);
	    }
	}
      else
	snprintf (bw_err, sizeof bw_err,
		  "the printed form of `%s' names %u operand(s) but this "
		  "encoding has %u; refusing to guess", req->mnemonic,
		  req->nops, nslots);
      *why = bw_err;
      return false;
    }

  w->lo = row->opcode & 0xfff;
  w->hi = 0;
  if (row->bit91 != 0xff)
    w->hi |= (uint64_t) (row->bit91 & 1) << (91 - 64);

  /* The control word: what the caller supplied, and nothing else.  */
  if (req->has_control)
    {
      w->hi &= ~BW_CONTROL_MASK;
      w->hi |= (req->control & (((uint64_t) 1 << 23) - 1))
	       << (BW_CONTROL_FIRST - 64);
    }

  /* The guard.  */
  for (i = 0; i < row->nops; i++)
    {
      const struct cuda_enc_bw_op *op = &tab->ops[row->first_op + i];

      if (op->kind != CUDA_ENC_BW_GUARD)
	continue;
      /* A uniform predicate guard is the same field as a predicate one:
	 the disassembler prints the guard of a uniform instruction as
	 "@UPn", so the text says which value the field holds.  */
      bw_put_field (op, w, req->guard);
    }

  /* The operands.  */
  for (i = 0; i < nslots; i++)
    {
      struct bw_slot *s = &slots[i];
      const struct cuda_operand *src = &req->ops[i];
      const struct cuda_enc_bw_op *main = s->main;
      int want;
      uint64_t value = 0;
      /* The bit of the "sysreg_hi1" modifier of the token.  */
      uint64_t sr_hi = 0;

      *stage = BW_STAGE_KIND;
      if (want < 0)
	{
	  *why = "this operand is not modelled by the encoder";
	  return false;
	}
      want = bw_field_kind (main);
      if (s->branch_lo != NULL && s->branch_hi != NULL)
	{
	  /* A branch: the source spells the target, and the encoding
	     holds a count of 4-byte units: the target is the pc of the
	     instruction plus 16 plus four times the count.  The count
	     is a signed 56-bit number whose low 8 bits sit at the bits
	     16..23 and whose high 48 bits sit at the bits 34..81
	     (opcodes/cuda-dis.c: cuda_split_count, the reading the
	     decoder prints the target with).  */
	  int64_t target = src->imm;
	  int64_t delta, count;

	  /* The value of the target is what the row cannot take: the
	     diagnostic of a target the encoding does not hold says more
	     about the text than the diagnostic of a row whose field the
	     encoder does not read at all, and it has to be the one that
	     is reported.  */
	  *stage = BW_STAGE_VALUE;
	  if (src->kind != CUDA_OP_IMM)
	    {
	      *why = "the target of a branch is not an immediate";
	      return false;
	    }
	  delta = target - (int64_t) (req->pc + 16);
	  if (delta % 4 != 0)
	    {
	      snprintf (bw_err, sizeof bw_err,
			"the branch target 0x%llx is not 4-byte aligned "
			"relative to pc + 16 (0x%llx)", (unsigned long long) target,
			(unsigned long long) (req->pc + 16));
	      *why = bw_err;
	      return false;
	    }
	  count = delta / 4;
	  if (count < -((int64_t) 1 << 55) || count > ((int64_t) 1 << 55) - 1)
	    {
	      snprintf (bw_err, sizeof bw_err,
			"the branch target 0x%llx is out of range for a 56-bit "
			"count of 4-byte units", (unsigned long long) target);
	      *why = bw_err;
	      return false;
	    }
	  bw_put_field (s->branch_lo, w, (uint64_t) count & 0xff);
	  bw_put_field (s->branch_hi, w,
			((uint64_t) count >> 8) & 0xffffffffffffULL);
	  continue;
	}
      if (src->kind == CUDA_OP_CBANK)
	{
	  /* The constant bank of an address: "c[0x0][0x37c]" names the
	     bank, the offset and the index register.  The row holds the
	     bank and the offset in one composite field, and the index
	     register in a field of the token (when the encoding has
	     one).  The layout of the composite field is the one the
	     disassembler reads: the offset in 4-byte units, then the
	     bank.  */
	  const struct cuda_enc_bw_op *f = s->cbank;
	  unsigned int offw;
	  uint64_t off, bank, v;

	  if (f == NULL)
	    {
	      *why = "this constant bank does not fit the fields the row "
		     "has for it";
	      return false;
	    }
	  /* The offset is as wide as the field of the row leaves room
	     for: the field holds the offset in 4-byte units and the
	     bank above it (opcodes/cuda-dis.c: cuda_cbank_offset and
	     cuda_cbank_offset_ldcu).  The width comes from the row, not
	     from the mnemonic: two encodings of the same mnemonic have
	     fields of different widths, and the width of the field is
	     what says which one this is.  */
	  if (f->width < 7)
	    {
	      *why = "the constant bank of this encoding has a layout the "
		     "encoder does not model";
	      return false;
	    }
	  offw = f->width - 7;
	  if (src->imm < 0 || (src->imm & 3) != 0)
	    {
	      snprintf (bw_err, sizeof bw_err,
			"the offset 0x%llx of the constant bank of `%s' is "
			"not a multiple of 4", (unsigned long long) src->imm,
			req->mnemonic);
	      *why = bw_err;
	      return false;
	    }
	  off = (uint64_t) src->imm / 4;
	  bank = src->bank;
	  if (off >= ((uint64_t) 1 << offw) || bank > 31)
	    {
	      *why = "the constant bank of this encoding does not fit the "
		     "fields the row has for it";
	      return false;
	    }
	  /* The bits of the field the encoding fixes (the two high bits
	     of the composite field) come from the row.  */
	  {
	    uint64_t mlo, mhi;

	    bw_op_bits (f, &mlo, &mhi);
	    v = (row->value_lo & mlo) | (row->value_hi & mhi);
	  }
	  v &= ~(((uint64_t) ((1 << offw) - 1) << 2)
		  | (((uint64_t) 0x1f) << (2 + offw)));
	  v |= off << 2;
	  v |= bank << (2 + offw);
	  /* The index register, when the encoding has one.  The
	     disassembler prints the offset alone when the index
	     register is the zero one, so an address without a register
	     means the zero register.  A slot whose main field is
	     something else is a field this branch does not fill, and a
	     row with a field the encoder does not fill is not one it
	     can build from the text.  */
	  if (s->main != NULL && s->main->kind != CUDA_ENC_BW_GPR)
	    {
	      *why = "this encoding has a field of the address that the "
		     "encoder does not fill";
	      return false;
	    }
	  if (s->main != NULL && s->main->kind == CUDA_ENC_BW_GPR)
	    {
	      unsigned int reg = (src->reg == ~0U) ? 0xff : src->reg;

	      bw_put_field (s->main, w,
			    (src->flags & CUDA_OPF_ZERO)
			    ? bw_mask (s->main->width) : reg);
	    }
	  bw_put_field (f, w, v);
	  continue;
	}
      if (src->kind == CUDA_OP_DESC)
	{
	  /* The descriptor of a global address: the index register, the
	     descriptor register and the offset are one operand of the
	     text and three fields of the row.  */
	  if (want != CUDA_OP_GPR || s->desc == NULL || s->off == NULL)
	    {
	      *why = "this descriptor operand does not fit the fields the "
		     "row has for it";
	      return false;
	    }
	  bw_put_field (s->main, w,
			(src->flags & CUDA_OPF_ZERO)
			? bw_mask (s->main->width) : src->reg);
	  bw_put_field (s->desc, w,
			(src->flags & CUDA_OPF_ZERO)
			? bw_mask (s->desc->width) : src->ureg);
	  if (s->off->width < 64
	      && (src->imm < -((int64_t) 1 << (s->off->width - 1))
		  || src->imm >= ((int64_t) 1 << (s->off->width - 1))))
	    {
	      snprintf (bw_err, sizeof bw_err,
			"the offset 0x%llx of `%s' does not fit the %u-bit "
			"field of this encoding",
			(unsigned long long) src->imm, req->mnemonic,
			s->off->width);
	      *why = bw_err;
	      return false;
	    }
	  bw_put_field (s->off, w, (uint64_t) src->imm);
	  continue;
	}
      if (src->kind == CUDA_OP_MEM)
	{
	  /* The address of a Blackwell shared-memory instruction (an LDS or
	     an STS): the base register, the offset register (the uniform
	     register of the address), the offset immediate and the address
	     scale.  The row names the fields; the text names the values.
	     The value of a field comes from the printed operand or from
	     the fixed bits of this row, never from the field of another
	     row: a field this row does not have is not invented, and a
	     value the text does not name is not guessed.  */
	  const struct cuda_enc_bw_op *base = NULL, *ureg = NULL;
	  const struct cuda_enc_bw_op *scale = NULL;
	  unsigned int k;

	  for (k = 0; k < s->nmods; k++)
	    if (s->mods[k]->name != NULL
		&& strcmp (s->mods[k]->name, "addr_scale") == 0)
	      {
		scale = s->mods[k];
		break;
	      }
	  /* The address of a Blackwell instruction is the only operand that
	     has a descriptor register or an address scale.  */
	  if (s->desc == NULL && scale == NULL)
	    {
	      *why = "this operand is not the address of this encoding";
	      return false;
	    }
	  if (s->main != NULL && s->main->kind == CUDA_ENC_BW_GPR)
	    base = s->main;
	  else if (s->main != NULL && s->main->kind == CUDA_ENC_BW_DESCRIPTOR)
	    ureg = s->main;
	  else if (s->main != NULL)
	    {
	      *why = "this encoding has a field of the address that the "
		     "encoder does not fill";
	      return false;
	    }
	  if (s->desc != NULL)
	    {
	      if (ureg != NULL)
		{
		  *why = "this encoding has two offset registers";
		  return false;
		}
	      ureg = s->desc;
	    }
	  /* What the source names.  */
	  {
	    bool text_base = !(src->flags & CUDA_OPF_UNIFORM)
			     && src->reg != ~0U;
	    bool text_ur = (src->flags & CUDA_OPF_UREG_INDEX) != 0;
	    bool text_ur_base = (src->flags & CUDA_OPF_UNIFORM) != 0;

	    if (base != NULL)
	      {
		if (!text_base)
		  {
		    *why = "the address of this encoding has a base register "
			   "that the source does not name";
		    return false;
		  }
		if (src->reg & ~bw_mask (base->width))
		  {
		    *why = "the base register does not fit the field the row "
			   "has for it";
		    return false;
		  }
		bw_put_field (base, w,
			      (src->flags & CUDA_OPF_ZERO)
			      ? bw_mask (base->width) : src->reg);
	      }
	    else if (text_base)
	      {
		*why = "the source names a base register that this encoding "
		       "does not have";
		return false;
	      }
	    if (ureg != NULL)
	      {
		unsigned int v;

		if (base != NULL)
		  {
		    /* The address is a base register and an offset
		       register: "[R4+UR4]".  */
		    if (!text_ur)
		      {
			*why = "the address of this encoding has an offset "
			       "register that the source does not name";
			return false;
		      }
		    v = src->ureg;
		  }
		else
		  {
		    /* The address is the offset register alone: "[UR4]".  */
		    if (!text_ur_base)
		      {
			*why = "the address of this encoding is an offset "
			       "register that the source does not name";
			return false;
		      }
		    v = src->reg;
		  }
		if (v > bw_mask (ureg->width))
		  {
		    *why = "the offset register does not fit the field the "
			   "row has for it";
		    return false;
		  }
		bw_put_field (ureg, w, v);
	      }
	    else if (text_ur || text_ur_base)
	      {
		*why = "the source names an offset register that this encoding "
		       "does not have";
		return false;
	      }
	  }
	  /* The offset immediate: the field of the row, and the value the
	     text spells.  A text that spells no offset means the offset
	     is zero, and the zero is the value of the field.  */
	  if (s->off != NULL)
	    bw_put_field (s->off, w,
			  (uint64_t) src->imm & bw_mask (s->off->width));
	  else if (src->imm != 0)
	    {
	      *why = "the offset of this address has no field in this row";
	      return false;
	    }
	  /* The scale of the address and the other modifiers of the
	     token.  */
	  *stage = BW_STAGE_VALUE;
	  if (!bw_fill_modifiers (s, src, CUDA_OP_GPR, 0, w, why))
	    return false;
	  continue;
	}
      /* A uniform predicate ("UP0") is the same field as a predicate
	 one: the disassembler prints the predicate of a uniform
	 instruction as "UPn", so the text says which value the field
	 holds.  */
      if ((int) src->kind == CUDA_OP_UPRED && want == CUDA_OP_PRED
	  && tolower ((unsigned char) req->mnemonic[0]) == 'u')
	want = CUDA_OP_UPRED;
      if ((int) src->kind != want
	  && !(want == CUDA_OP_IMM && src->kind == CUDA_OP_SYSREG))
	{
	  snprintf (bw_err, sizeof bw_err,
		    "operand %u of `%s' is %s, but this encoding expects %s; "
		    "refusing to guess", i + 1, req->mnemonic,
		    bw_operand_kind_name (src->kind),
		    bw_field_kind_name (want));
	  *why = bw_err;
	  return false;
	}
      switch (want)
	{
	case CUDA_OP_GPR:
	case CUDA_OP_UGPR:
	  /* The zero register of the file is the all-ones value of the
	     field it goes into: "URZ" is 0xff in an eight-bit field and
	     0x3f in a six-bit one.  */
	  if (src->flags & CUDA_OPF_ZERO)
	    value = bw_mask (main->width);
	  else
	    value = src->reg;
	  break;
	case CUDA_OP_PRED:
	case CUDA_OP_UPRED:
	  value = src->reg;
	  break;
	case CUDA_OP_SYSREG:
	  {
	    unsigned int sr;

	    if (!cuda_sr_number (src->name, req->mach, &sr))
	      {
		*why = "this special register is not known on this "
		       "architecture";
		return false;
	      }
	    /* The number of the register does not always fit the field
	       of the token: the row may hold its high bit in a modifier
	       of its own ("sysreg_hi1").  */
	    if (main->width < 64 && (sr >> main->width) > 1)
	      {
		snprintf (bw_err, sizeof bw_err,
			  "the special register %s does not fit the %u-bit "
			  "field of this encoding", src->name, main->width);
		*why = bw_err;
		return false;
	      }
	    sr_hi = (main->width < 64) ? ((sr >> main->width) & 1) : 0;
	    value = (main->width < 64) ? (sr & bw_mask (main->width)) : sr;
	  }
	  break;
	case CUDA_OP_IMM:
	  *stage = BW_STAGE_VALUE;
	  if (src->kind == CUDA_OP_SYSREG)
	    {
	      /* The special register of an S2R or an S2UR: the
		 disassembler prints its name, and the row holds its
		 number in an immediate field.  */
	      unsigned int sr;

	      if (!cuda_sr_number (src->name, req->mach, &sr))
		{
		  *why = "this special register is not known on this "
			 "architecture";
		  return false;
		}
	      if (main->width < 64 && (sr & ~bw_mask (main->width)) != 0)
		{
		  *why = "the special register does not fit the field the "
			 "row has for it";
		  return false;
		}
	      value = sr;
	      break;
	    }
	  *why = NULL;
	  if (!bw_immediate_value (main, src, req->mnemonic, req->mach,
				   &value, why))
	    {
	      if (*why == NULL)
		*why = "this immediate is not modelled by the encoder";
	      return false;
	    }
	  break;
	default:
	  *why = "this operand is not modelled by the encoder";
	  return false;
	}
      if (main->width < 64 && (value & ~bw_mask (main->width)) != 0)
	{
	  *why = "the value of this operand does not fit the field the row "
		 "has for it";
	  return false;
	}
      bw_put_field (main, w, value);

      /* The modifiers of the token: the ".reuse", the "-R" and the "!"
	 the printed form spells on the operand.  */
      *stage = BW_STAGE_VALUE;
      if (!bw_fill_modifiers (s, src, want, sr_hi, w, why))
	return false;
    }

  /* The bits the printed form does not name.  */
  *stage = BW_STAGE_BITS;
  bw_uncovered (tab, row, &ulo, &uhi);
  switch (row->modstate)
    {
    case CUDA_ENC_BW_MOD_NONE:
      break;
    case CUDA_ENC_BW_MOD_CONST:
      /* The value the corpus observed for this row.  */
      for (i = 0; i < tab->nmods; i++)
	if (tab->mods[i].row == (uint32_t) (row - tab->insns))
	  {
	    w->lo |= tab->mods[i].lo & ulo;
	    w->hi |= tab->mods[i].hi & uhi;
	  }
      break;
    case CUDA_ENC_BW_MOD_VARIES:
      {
	char bits[256];

	bw_format_bits (bits, sizeof bits, ulo, uhi);
	snprintf (bw_err, sizeof bw_err,
		  "the printed form of `%s' does not determine the bits %s "
		  "of this instruction: they differ between the instances "
		  "of this encoding; refusing to guess",
		  req->mnemonic, bits);
	*why = bw_err;
	return false;
      }
    default:
      {
	char bits[256];

	bw_format_bits (bits, sizeof bits, ulo, uhi);
	snprintf (bw_err, sizeof bw_err,
		  "the bits %s of `%s' are not known: this encoding was "
		  "never seen in the corpus; refusing to guess",
		  bits, req->mnemonic);
	*why = bw_err;
	return false;
      }
    }

  /* The guard: the source names it, and the fixed bits of the row have
     to agree with it.  */
  {
    bool covered = false;

    for (i = 0; i < row->nops; i++)
      {
	const struct cuda_enc_bw_op *op = &tab->ops[row->first_op + i];

	if (op->hi < 64 && op->lo <= BW_GUARD_NEG_BIT
	    && BW_GUARD_NEG_BIT < op->lo + op->width)
	  covered = true;
	/* The value of the guard field, where the row fixes it.  */
	if (op->kind == CUDA_ENC_BW_GUARD)
	  {
	    uint64_t mlo, mhi;
	    uint64_t fixed;
	    uint64_t have, want;

	    bw_op_bits (op, &mlo, &mhi);
	    fixed = row->match_lo & mlo;

	    /* The guard of the source is the value of the field, so it
	       sits at the bits of the field: the value the row fixes
	       there has to be the one the source names.  */
	    have = row->value_lo & fixed;
	    want = ((uint64_t) req->guard << op->lo) & fixed;

	    if (fixed != 0 && have != want)
	      {
		*why = "this encoding fixes the predicate guard to a value "
		       "the source does not name";
		return false;
	      }
	  }
      }
    /* The negation of the guard, where the row fixes it.  */
    if ((row->match_lo & ((uint64_t) 1 << BW_GUARD_NEG_BIT)) != 0
	&& (((row->value_lo >> BW_GUARD_NEG_BIT) & 1)
	    != (req->guard_neg ? 1u : 0u)))
      {
	*why = "this encoding fixes the negation of the predicate guard, "
	       "which the source names differently";
	return false;
      }
    if (covered)
      {
	if (req->guard_neg)
	  {
	    *why = "the negated guard of this instruction is not modelled "
		   "by the encoder";
	    return false;
	  }
      }
    else if (req->guard_neg)
      w->lo |= (uint64_t) 1 << BW_GUARD_NEG_BIT;
    else
      w->lo &= ~((uint64_t) 1 << BW_GUARD_NEG_BIT);
  }

  /* The fixed bits of the row and the fields the source filled have to
     agree: a row whose fixed bits contradict an operand of the source
     is a different instruction.  */
  for (i = 0; i < row->nops; i++)
    {
      const struct cuda_enc_bw_op *op = &tab->ops[row->first_op + i];
      uint64_t mlo, mhi;
      uint64_t fixed, value, got;

      bw_op_bits (op, &mlo, &mhi);
      if (op->hi < 64)
	{
	  fixed = row->match_lo & mlo;
	  value = row->value_lo & mlo;
	  got = w->lo & mlo;
	}
      else if (op->lo >= 64)
	{
	  fixed = row->match_hi & mhi;
	  value = row->value_hi & mhi;
	  got = w->hi & mhi;
	}
      else
	{
	  /* The field crosses the boundary of the two halves.  */
	  fixed = (row->match_lo & mlo) | (row->match_hi & mhi);
	  value = (row->value_lo & mlo) | (row->value_hi & mhi);
	  got = (w->lo & mlo) | (w->hi & mhi);
	}
      if (fixed == 0)
	continue;
      /* The row fixes some bits of the field; the bits it does not fix
	 are the source's to choose, so only the fixed ones have to
	 agree.  */
      if ((got & fixed) != (value & fixed))
	{
	  *why = "this encoding fixes bits that the source names "
		 "differently";
	  return false;
	}
    }

  /* The fixed bits of the row: the discriminator of the decoder.  */
  w->lo = (w->lo & ~row->match_lo) | row->value_lo;
  w->hi = (w->hi & ~row->match_hi) | row->value_hi;

  *why = NULL;
  return true;
}

bool
cuda_encode_insn_blackwell (const struct cuda_insn_request *req,
			    struct cuda_encode_result *res, const char **err)
{
  const struct cuda_enc_bw_table *tab = bw_table_for_mach (req->mach);
  struct bw_word best, cur;
  const struct cuda_enc_bw_insn *best_row = NULL, *tie_row = NULL;
  const char *why = NULL;
  int best_stage = 0;
  bool found = false, ambiguous = false;
  unsigned int i;

  res->len = 0;
  res->nrelocs = 0;
  if (tab == NULL)
    {
      snprintf (bw_err, sizeof bw_err,
		"no SASS encoder for sm_%u: this architecture is unsupported",
		req->mach);
      *err = bw_err;
      return false;
    }

  for (i = 0; i < tab->count; i++)
    {
      const struct cuda_enc_bw_insn *row = &tab->insns[i];
      const char *name = tab->strings + row->moff;
      const char *row_why = NULL;
      int row_stage = 0;

      if (strcasecmp (name, req->mnemonic) != 0)
	continue;
      if (!bw_fill_row (tab, row, req, &cur, &row_why, &row_stage))
	{
	  if (row_why != NULL && row_stage >= best_stage)
	    {
	      /* The message is copied: the buffer the row wrote it in is
		 used by the next row.  */
	      snprintf (bw_msg, sizeof bw_msg, "%s", row_why);
	      why = bw_msg;
	      best_stage = row_stage;
	    }
	  continue;
	}
      if (found)
	{
	  if (cur.lo == best.lo && cur.hi == best.hi)
	    continue;		/* the same word: no ambiguity.  */
	  ambiguous = true;
	  tie_row = row;
	  continue;
	}
      best = cur;
      best_row = row;
      found = true;
    }

  if (!found)
    {
      if (why == NULL)
	snprintf (bw_msg, sizeof bw_msg,
		  "no encoding for `%s' with %u operand(s) on sm_%u",
		  req->mnemonic, req->nops, req->mach);
      *err = bw_msg;
      return false;
    }
  if (ambiguous)
    {
      snprintf (bw_err, sizeof bw_err,
		"ambiguous encoding for `%s' on sm_%u: the rows %s (opcode "
		"%#x, fixed bits %016llx/%016llx) and %s (opcode %#x, fixed "
		"bits %016llx/%016llx) of the tables give different words; the "
		"printed form does not say which one is meant; refusing to "
		"guess",
		req->mnemonic, req->mach,
		tab->strings + best_row->moff, best_row->opcode,
		(unsigned long long) best_row->value_lo,
		(unsigned long long) best_row->value_hi,
		tab->strings + tie_row->moff, tie_row->opcode,
		(unsigned long long) tie_row->value_lo,
		(unsigned long long) tie_row->value_hi);
      *err = bw_err;
      return false;
    }

  for (i = 0; i < 8; i++)
    {
      res->bytes[i] = (unsigned char) (best.lo >> (8 * i));
      res->bytes[8 + i] = (unsigned char) (best.hi >> (8 * i));
    }
  res->len = 16;
  return true;
}
