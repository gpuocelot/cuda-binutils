/* cuda-enc-gm10x.c -- SASS encoder for Maxwell/Pascal (sm_50..sm_62).

   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of GAS, the GNU Assembler.

   GAS is free software; you can redistribute it and/or modify it under
   the terms of the GNU General Public License as published by the Free
   Software Foundation; either version 3, or (at your option) any later
   version.  */

#include "as.h"
#include "cuda-enc-arch.h"

#include <string.h>
#include <strings.h>
#include <stdio.h>
#include <stdint.h>
#include <ctype.h>
#include <errno.h>

/* The Maxwell/Pascal generations differ from Volta+ in every respect that
   matters to an encoder: the instruction is 64 bits, not 128; a 32-byte
   group holds one scheduling word and three instructions; and the operand
   fields are laid out differently.  The table is therefore separate.

   The scheduling word of a group is not an instruction and is not printed
   as one: the disassembler emits it as data (`.word lo, hi'), which the
   assembler reproduces byte for byte as data.  The `.control' directive of
   the Volta+ path therefore does not apply to gm10x, and the encoder never
   invents a control word.

   The bits that the encoding facts do not describe (the envytools T(...)
   subtables: cache and size modes, negate, compare and uniform flags) are
   not printed by the disassembler, so the assembler cannot spell them.
   The disassembler prints them as a `.M0x...' suffix on the mnemonic, and
   the encoder writes them back; a row whose modifier bits the suffix does
   not cover exactly is refused.  */

static char gm_err[256];
static bool gm_fatal;

/* The SM family of a machine number, as in the decode tables.  */
static unsigned int
gm10x_flags (unsigned int mach)
{
  if (mach >= 50 && mach <= 51)
    return 1;			/* GM10x.  */
  if (mach >= 52 && mach <= 53)
    return 2;			/* GM20x.  */
  if (mach >= 60 && mach <= 62)
    return 4;			/* Pascal.  */
  return 0;
}

/* The special registers the disassembler names.  The number is what the
   encoding carries; the name is only a spelling.  */
static const struct
{
  unsigned int num;
  const char *name;
} gm10x_sr_names[] =
{
  { 0, "SR_LANEID" },
  { 3, "SR_VIRTID" },
  { 32, "SR_TID" },
  { 33, "SR_TID.X" },
  { 34, "SR_TID.Y" },
  { 35, "SR_TID.Z" },
  { 37, "SR_CTAID.X" },
  { 38, "SR_CTAID.Y" },
  { 39, "SR_CTAID.Z" },
  { 42, "SR_NLATC" },
  { 50, "SR_SMEMSZ" },
  { 61, "SR_REGALLOC" },
  { 67, "SR_VIRTUALSMID" },
  { 133, "SR_TTU_TICKET_INFO" }
};

/* The number of a special register, from its name or from the "SR<n>"
   spelling the disassembler uses for the registers it has no name for.
   Returns -1 when the name is not one of them.  */
static int
gm10x_sr_number (const char *name)
{
  unsigned int i;

  if (name == NULL)
    return -1;
  for (i = 0; i < sizeof (gm10x_sr_names) / sizeof (gm10x_sr_names[0]); i++)
    if (strcasecmp (name, gm10x_sr_names[i].name) == 0)
      return (int) gm10x_sr_names[i].num;
  if (strncasecmp (name, "SR", 2) == 0 && isdigit ((unsigned char) name[2]))
    {
      char *end;
      long v = strtol (name + 2, &end, 10);

      if (*end == '\0' && v >= 0 && v <= 255)
	return (int) v;
    }
  return -1;
}

static uint64_t
gm_mask (unsigned int width)
{
  return width >= 64 ? ~(uint64_t) 0 : (((uint64_t) 1 << width) - 1);
}

/* Write VALUE into the field of WIDTH bits at POS of a 64-bit word.  */
static void
gm_put (uint64_t *word, unsigned int pos, unsigned int width, uint64_t value)
{
  uint64_t m = gm_mask (width);

  *word = (*word & ~(m << pos)) | ((value & m) << pos);
}

/* Split "NAME.M0x<hex>" into the name and the modifier value.  The
   modifier bits are the ones the encoding facts do not describe; the
   disassembler prints them so that the printed form stays invertible.  */
static bool
gm_split_mods (const char *mnemonic, char *name, size_t name_size,
	       uint64_t *mods, bool *has_mods)
{
  const char *p;
  size_t n;

  *has_mods = false;
  *mods = 0;
  p = strstr (mnemonic, ".m0x");
  if (p == NULL)
    p = strstr (mnemonic, ".M0x");
  if (p == NULL)
    {
      n = strlen (mnemonic);
      if (n + 1 > name_size)
	return false;
      memcpy (name, mnemonic, n + 1);
      return true;
    }
  n = (size_t) (p - mnemonic);
  if (n + 1 > name_size)
    return false;
  memcpy (name, mnemonic, n);
  name[n] = '\0';
  {
    char *end;
    unsigned long long v;

    errno = 0;
    v = strtoull (p + 4, &end, 16);
    if (errno != 0 || end == p + 4 || *end != '\0')
      return false;
    *mods = (uint64_t) v;
    *has_mods = true;
  }
  return true;
}

/* True when the parsed operand can fill a field of kind KIND.  */
static bool
gm_operand_ok (unsigned int kind, const struct cuda_operand *op)
{
  switch (kind)
    {
    case CUDA_ENC_GM10X_GPR:
      return op->kind == CUDA_OP_GPR;
    case CUDA_ENC_GM10X_PRED:
      return op->kind == CUDA_OP_PRED;
    case CUDA_ENC_GM10X_IMM:
      return op->kind == CUDA_OP_IMM;
    case CUDA_ENC_GM10X_MEM:
      return op->kind == CUDA_OP_MEM;
    case CUDA_ENC_GM10X_SPECIAL:
      return op->kind == CUDA_OP_SYSREG || op->kind == CUDA_OP_SYMBOL;
    case CUDA_ENC_GM10X_BRANCH:
      return op->kind == CUDA_OP_IMM;
    default:
      return false;
    }
}

/* Build the encoding of one row.  Returns false when the row does not fit
   the request; ERROR is set when the request is definitely wrong (so that
   the caller does not silently try another row).  */
static bool
gm_build (const struct cuda_insn_request *req,
	  const struct cuda_enc_gm10x_insn *insn, uint64_t mods,
	  bool has_mods, uint64_t *out)
{
  const struct cuda_enc_gm10x_op *ops = cuda_enc_gm10x_ops;
  uint64_t word, covered;
  unsigned int i, opidx = 0;

  word = insn->value & insn->mask;
  covered = insn->mask;

  for (i = 0; i < insn->nops; i++)
    {
      const struct cuda_enc_gm10x_op *f = &ops[insn->first_op + i];
      const struct cuda_operand *op;

      if (f->kind == CUDA_ENC_GM10X_GUARD)
	{
	  /* Four bits at 16; 7 means "always".  */
	  covered |= (uint64_t) 0xf << 16;
	  gm_put (&word, 16, 4, req->guard);
	  continue;
	}
      /* Operands the disassembler does not print (the immediate of a
	 NOP) are carried by the modifier bits, not by an operand.  */
      if (insn->hidden != 0 && i + insn->hidden >= insn->nops)
	continue;
      if (opidx >= req->nops)
	return false;
      op = &req->ops[opidx++];
      if (!gm_operand_ok (f->kind, op))
	return false;

      switch (f->kind)
	{
	case CUDA_ENC_GM10X_GPR:
	case CUDA_ENC_GM10X_PRED:
	  covered |= gm_mask (f->width) << f->lo;
	  gm_put (&word, f->lo, f->width, op->reg);
	  break;

	case CUDA_ENC_GM10X_IMM:
	  {
	    int64_t v = op->imm;
	    int64_t minv, maxv;

	    if (f->width == 0)
	      break;
	    if (f->width >= 63)
	      {
		minv = INT64_MIN;
		maxv = INT64_MAX;
	      }
	    else
	      {
		minv = -((int64_t) 1 << (f->width - 1));
		maxv = (int64_t) (((uint64_t) 1 << f->width) - 1);
	      }
	    if (v < minv || v > maxv)
	      {
		snprintf (gm_err, sizeof (gm_err),
			  "immediate 0x%llx for `%s' does not fit a %u-bit "
			  "field (range %lld..%lld)",
			  (unsigned long long) v, req->mnemonic, f->width,
			  (long long) minv, (long long) maxv);
		gm_fatal = true;
	    return false;
	      }
	    covered |= gm_mask (f->width) << f->lo;
	    gm_put (&word, f->lo, f->width, (uint64_t) v);
	  }
	  break;

	case CUDA_ENC_GM10X_SPECIAL:
	  {
	    int sr = gm10x_sr_number (op->name);

	    if (sr < 0)
	      {
		snprintf (gm_err, sizeof (gm_err),
			  "special register `%s' in `%s' is not one of the "
			  "named registers and is not a number", op->name,
			  req->mnemonic);
		gm_fatal = true;
	    return false;
	      }
	    covered |= gm_mask (f->width) << f->lo;
	    gm_put (&word, f->lo, f->width, (uint64_t) sr);
	  }
	  break;

	case CUDA_ENC_GM10X_MEM:
	  {
	    covered |= gm_mask (f->width) << f->lo;
	    if (f->base_width)
	      {
		covered |= gm_mask (f->base_width) << f->base_lo;
		if (op->reg == ~0U)
		  /* No base register: the offset is the address.  The
		     disassembler prints it unsigned, so it is the raw
		     field value.  */
		  gm_put (&word, f->base_lo, f->base_width,
			  gm_mask (f->base_width));
		else
		  gm_put (&word, f->base_lo, f->base_width,
			  (uint64_t) op->reg);
	      }
	    /* With a base register the disassembler prints the offset
	       signed, so the value is a signed number.  */
	    gm_put (&word, f->lo, f->width, (uint64_t) op->imm);
	  }
	  break;

	case CUDA_ENC_GM10X_BRANCH:
	  {
	    /* The displacement is relative to the end of the instruction
	       (pc + 8 on these architectures) and counts bytes.  */
	    int64_t target = op->imm;
	    int64_t delta = target - (int64_t) (req->pc + 8);
	    int64_t minv, maxv;

	    if (f->width == 0)
	      break;
	    if (f->width >= 63)
	      {
		minv = INT64_MIN;
		maxv = INT64_MAX;
	      }
	    else
	      {
		minv = -((int64_t) 1 << (f->width - 1));
		maxv = (int64_t) (((uint64_t) 1 << f->width) - 1);
	      }
	    if (delta < minv || delta > maxv)
	      {
		snprintf (gm_err, sizeof (gm_err),
			  "branch target 0x%llx is %lld bytes from the end of "
			  "the instruction at 0x%llx; the field holds %lld..%lld",
			  (unsigned long long) target, (long long) delta,
			  (unsigned long long) req->pc,
			  (long long) minv, (long long) maxv);
		gm_fatal = true;
	    return false;
	      }
	    covered |= gm_mask (f->width) << f->lo;
	    gm_put (&word, f->lo, f->width, (uint64_t) delta);
	  }
	  break;

	default:
	  return false;
	}
    }
  if (opidx != req->nops)
    return false;

  /* The modifier bits: the ones the encoding facts do not describe.
     The disassembler prints them as the ".M0x..." suffix of the
     mnemonic, so a printed form that carries the suffix determines them
     exactly.  A printed form without the suffix means "no modifier": the
     bits are cleared, which is the form the base rows of the table
     describe.  */
  {
    uint64_t uncovered = ~covered & ~(uint64_t) 0;

    if (has_mods)
      {
	if ((mods & covered) != 0)
	  {
	    /* This row does not describe the modifier bits the source
	       gives; another row of the same instruction may.  */
	    snprintf (gm_err, sizeof (gm_err),
		      "the modifier bits 0x%llx of `%s' overlap the fixed "
		      "bits of this encoding",
		      (unsigned long long) (mods & covered), req->mnemonic);
	    return false;
	  }
	word |= mods & uncovered;
      }
  }

  *out = word;
  return true;
}

bool
cuda_encode_insn_gm10x (const struct cuda_insn_request *req,
			 struct cuda_encode_result *res, const char **err)
{
  unsigned int flags = gm10x_flags (req->mach);
  char name[64];
  uint64_t mods = 0, best = 0, word;
  bool has_mods = false, found = false, ambiguous = false;
  unsigned int i;

  res->len = 0;
  res->nrelocs = 0;
  gm_err[0] = '\0';
  gm_fatal = false;

  if (flags == 0)
    {
      snprintf (gm_err, sizeof (gm_err),
		"no gm10x encoder for sm_%u (sm_50..sm_53 and sm_60..sm_62 "
		"are the Maxwell/Pascal generations)", req->mach);
      *err = gm_err;
      return false;
    }
  if (!gm_split_mods (req->mnemonic, name, sizeof (name), &mods, &has_mods))
    {
      snprintf (gm_err, sizeof (gm_err),
		"cannot read the modifier suffix of `%s'", req->mnemonic);
      *err = gm_err;
      return false;
    }

  for (i = 0; i < cuda_enc_gm10x_count; i++)
    {
      const struct cuda_enc_gm10x_insn *insn = &cuda_enc_gm10x_insns[i];

      if ((insn->flags & flags) == 0)
	continue;
      if (strcasecmp (insn->print, name) != 0)
	continue;
      if (!gm_build (req, insn, mods, has_mods, &word))
	{
	  if (gm_fatal)
	    {
	      *err = gm_err;
	      return false;
	    }
	  continue;
	}
      if (!found)
	{
	  best = word;
	  found = true;
	}
      else if (word != best)
	ambiguous = true;
    }

  if (!found)
    {
      if (gm_err[0] != '\0')
	{
	  *err = gm_err;
	  return false;
	}
      snprintf (gm_err, sizeof (gm_err),
		"no encoding for `%s' with %u operand(s) on sm_%u",
		req->mnemonic, req->nops, req->mach);
      *err = gm_err;
      return false;
    }
  if (ambiguous)
    {
      snprintf (gm_err, sizeof (gm_err),
		"ambiguous encoding for `%s' on sm_%u: several encodings of "
		"this instruction differ in their fixed bits", req->mnemonic,
		req->mach);
      *err = gm_err;
      return false;
    }

  for (i = 0; i < 8; i++)
    res->bytes[i] = (unsigned char) (best >> (8 * i));
  res->len = 8;
  return true;
}

/* Generated encoding facts (committed; regenerate with
   nvbinutils/sass-gen/gen_gm10x_enc_c.py).  */
#include "cuda-enc-gm10x-tab.c"
