/* cuda-enc.c -- SASS encoder for the CUDA gas target.
   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of GAS, the GNU Assembler.

   GAS is free software; you can redistribute it and/or modify it under
   the terms of the GNU General Public License as published by the Free
   Software Foundation; either version 3, or (at your option) any later
   version.  */

#include "as.h"
#include "cuda-enc.h"
#include "tc-cuda.h"

#include <string.h>
#include <strings.h>
#include <stdio.h>
#include <stdint.h>

/* Field kinds in the generated tables (the decoder's numbering).  */
#define K_GUARD		1
#define K_PRED		2
#define K_GPR		3
#define K_UGPR		4
#define K_IMM		5
#define K_MEM		6
#define K_BAR		7

static char enc_err[192];
static bool enc_err_fatal;

static uint64_t
mask_width (unsigned int width)
{
  return width >= 64 ? ~(uint64_t) 0 : (((uint64_t) 1 << width) - 1);
}

static void
put_bits (uint64_t *lo, uint64_t *hi, unsigned int pos,
	  unsigned int width, uint64_t value)
{
  uint64_t mask = mask_width (width);
  unsigned int i;

  value &= mask;
  for (i = 0; i < width; i++, pos++)
    {
      uint64_t bit = (uint64_t) 1 << (pos & 63);
      uint64_t *w = pos < 64 ? lo : hi;
      if ((value >> i) & 1)
	*w |= bit;
      else
	*w &= ~bit;
    }
}

static const char *
family_for_mach (unsigned int mach, const struct cuda_enc_field **fields,
		 const struct cuda_enc_group **groups,
		 const struct cuda_enc_insn **insns, unsigned int *count)
{
  if (mach >= 70 && mach <= 74)
    {
      *fields = cuda_enc_gv10x_fields;
      *groups = cuda_enc_gv10x_groups;
      *insns = cuda_enc_gv10x_insns;
      *count = cuda_enc_gv10x_count;
      return "gv10x";
    }
  if (mach == 75)
    {
      *fields = cuda_enc_tu10x_fields;
      *groups = cuda_enc_tu10x_groups;
      *insns = cuda_enc_tu10x_insns;
      *count = cuda_enc_tu10x_count;
      return "tu10x";
    }
  if (mach >= 80 && mach <= 90)
    {
      *fields = cuda_enc_ga10x_fields;
      *groups = cuda_enc_ga10x_groups;
      *insns = cuda_enc_ga10x_insns;
      *count = cuda_enc_ga10x_count;
      return "ga10x";
    }
  return NULL;
}

static const struct cuda_enc_default *
find_default (const char *family, unsigned int opcode, const char *name)
{
  unsigned int i;
  for (i = 0; i < cuda_enc_defaults_count; i++)
    {
      const struct cuda_enc_default *d = &cuda_enc_defaults[i];
      if (d->opcode == opcode && strcmp (d->name, name) == 0
	  && strcmp (d->family, family) == 0)
	return d;
    }
  return NULL;
}

static bool
operand_matches (unsigned int tkind, const struct cuda_operand *op)
{
  switch (tkind)
    {
    case K_GPR:  return op->kind == CUDA_OP_GPR;
    case K_UGPR: return op->kind == CUDA_OP_UGPR;
    case K_PRED: return op->kind == CUDA_OP_PRED || op->kind == CUDA_OP_UPRED;
    case K_BAR:  return op->kind == CUDA_OP_BARRIER;
    case K_IMM:  return op->kind == CUDA_OP_IMM;
    case K_MEM:  return op->kind == CUDA_OP_MEM;
    default:     return false;
    }
}

/* Branch displacement unit: 4 bytes on sm_70..86, 16 bytes on sm_90+.  */
static int64_t
branch_unit (unsigned int mach)
{
  return mach >= 90 ? 16 : 4;
}

static bool
encode_one (const struct cuda_insn_request *req, const char *family,
	    const struct cuda_enc_field *fields,
	    const struct cuda_enc_group *groups,
	    const struct cuda_enc_insn *insn, uint64_t *out_lo,
	    uint64_t *out_hi, unsigned int *cost)
{
  uint64_t lo, hi;
  unsigned int g, i, opidx = 0;
  lo = insn->opcode & 0xfff;
  hi = 0;
  if (insn->match | insn->value)
    lo = (lo & ~insn->match) | insn->value;

  for (g = 0; g < insn->nops; g++)
    {
      const struct cuda_enc_group *grp = &groups[insn->first_group + g];
      const struct cuda_operand *op;

      if (grp->kind == K_GUARD)
	{
	  for (i = 0; i < grp->nf; i++)
	    {
	      const struct cuda_enc_field *f
		= &fields[insn->first_field + grp->fidx[i]];
	      put_bits (&lo, &hi, f->lo, f->width, req->guard);
	    }
	  continue;
	}
      if (opidx >= req->nops)
	{
	  /* BRA/CALL and RET print no predicate; it is implicit PT.  */
	  if (grp->kind == K_PRED && opidx == req->nops
	      && g == insn->nops - 1)
	    {
	      for (i = 0; i < grp->nf; i++)
		{
		  const struct cuda_enc_field *f
		    = &fields[insn->first_field + grp->fidx[i]];
		  put_bits (&lo, &hi, f->lo, f->width, 7);
		}
	      continue;
	    }
	  return false;
	}
      op = &req->ops[opidx++];
      if (!operand_matches (grp->kind, op))
	return false;

      if (grp->kind == K_MEM)
	{
	  if (op->kind != CUDA_OP_MEM)
	    return false;
	  for (i = 0; i < grp->nf; i++)
	    {
	      const struct cuda_enc_field *f
		= &fields[insn->first_field + grp->fidx[i]];
	      uint64_t v;
	      if (f->kind == K_GPR || f->kind == K_UGPR)
		{
		  if (op->reg == ~0U)
		    return false;
		  v = op->reg;
		}
	      else if (f->kind == K_IMM || f->kind == K_MEM)
		{
		  if (op->imm < 0)
		    v = (uint64_t) op->imm;
		  else
		    v = (uint64_t) op->imm;
		}
	      else
		return false;
	      put_bits (&lo, &hi, f->lo, f->width, v);
	    }
	}
      else if (grp->kind == K_PRED && op->kind == CUDA_OP_PRED)
	{
	  for (i = 0; i < grp->nf; i++)
	    {
	      const struct cuda_enc_field *f
		= &fields[insn->first_field + grp->fidx[i]];
	      put_bits (&lo, &hi, f->lo, f->width, op->reg);
	    }
	}
      else if (grp->kind == K_IMM)
	{
	  uint64_t v;
	  if (op->kind != CUDA_OP_IMM)
	    return false;
	  if (op->flags & CUDA_OPF_FLOAT)
	    {
	      unsigned int bits = 0;
	      if (op->width == 32 || op->width == 0)
		{
		  float f = (float) op->fimm;
		  memcpy (&bits, &f, sizeof (bits));
		}
	      else
		return false;
	      v = bits;
	    }
	  else
	    {
	      int64_t vv = op->imm;
	      /* Branch operands are absolute; encode the displacement.  */
	      if (insn->flags & CUDA_ENC_F_BRANCH)
		{
		  int64_t target = vv;
		  int64_t unit = branch_unit (req->mach);
		  int64_t delta = target - (int64_t) (req->pc + 0x10);
		  if (delta % unit != 0)
		    {
		      snprintf (enc_err, sizeof (enc_err),
				"branch target 0x%llx is not %lld-byte "
				"aligned relative to pc 0x%llx",
				(unsigned long long) target,
				(long long) unit,
				(unsigned long long) req->pc);
		      enc_err_fatal = true;
		      return false;
		    }
		  vv = delta / unit;
		  if (vv < -(1LL << 23) || vv > (1LL << 23) - 1)
		    {
		      snprintf (enc_err, sizeof (enc_err),
				"branch displacement %lld out of range "
				"[-8388608, 8388607] for target 0x%llx "
				"at pc 0x%llx",
				(long long) vv,
				(unsigned long long) target,
				(unsigned long long) req->pc);
		      enc_err_fatal = true;
		      return false;
		    }
		}
	      v = (uint64_t) vv;
	    }
	  {
	    unsigned int total = 0;
	    int64_t minv, maxv;

	    for (i = 0; i < grp->nf; i++)
	      total += fields[insn->first_field + grp->fidx[i]].width;
	    if (total == 0 || total >= 63)
	      minv = INT64_MIN, maxv = INT64_MAX;
	    else
	      {
		minv = -((int64_t) 1 << (total - 1));
		maxv = (int64_t) (((uint64_t) 1 << total) - 1);
	      }
	    if (!(op->flags & CUDA_OPF_FLOAT)
		&& (op->imm < minv || op->imm > maxv))
	      {
		snprintf (enc_err, sizeof (enc_err),
			  "immediate 0x%llx for `%s' does not fit a %u-bit "
			  "field (range %lld..%lld)",
			  (unsigned long long) op->imm, req->mnemonic, total,
			  (long long) minv, (long long) maxv);
		enc_err_fatal = true;
		return false;
	      }
	  }
	  for (i = 0; i < grp->nf; i++)
	    {
	      const struct cuda_enc_field *f
		= &fields[insn->first_field + grp->fidx[i]];
	      put_bits (&lo, &hi, f->lo, f->width, v);
	    }
	}
      else if (grp->kind == K_BAR)
	{
	  for (i = 0; i < grp->nf; i++)
	    {
	      const struct cuda_enc_field *f
		= &fields[insn->first_field + grp->fidx[i]];
	      put_bits (&lo, &hi, f->lo, f->width, op->reg);
	    }
	}
      else
	{
	  /* Plain GPR/UGPR group.  */
	  for (i = 0; i < grp->nf; i++)
	    {
	      const struct cuda_enc_field *f
		= &fields[insn->first_field + grp->fidx[i]];
	      put_bits (&lo, &hi, f->lo, f->width, op->reg);
	    }
	}
    }

  /* Guard.  */
  for (i = 0; i < insn->nfields; i++)
    {
      const struct cuda_enc_field *f = &fields[insn->first_field + i];
      if (f->kind == K_GUARD)
	put_bits (&lo, &hi, f->lo, f->width, req->guard);
    }
  if (req->guard_neg)
    lo |= (uint64_t) 1 << 15;
  else
    lo &= ~((uint64_t) 1 << 15);

  /* Corpus defaults for bits the macros do not describe.  */
  {
    const struct cuda_enc_default *d
      = find_default (family, insn->opcode, insn->name);
    if (d != NULL)
      {
	lo = (lo & ~d->mask_lo) | d->value_lo;
	hi = (hi & ~d->mask_hi) | d->value_hi;

	/* Modifier bits (cache ops, rounding, negate/absolute and the like)
	   are ordinary encoding fields, so the macros do not fix them and the
	   source has no syntax to select them.  Three cases:
	     - constant across the corpus: it is a property of this encoding,
	       so emit it;
	     - varying but zero in the majority: an unsuffixed source line
	       means "no modifier", which is exactly zero, so clear them;
	     - varying with a non-zero majority: the corpus mostly encodes a
	       suffixed form we cannot spell, so refuse instead of emitting a
	       different instruction.  */
	if ((d->modmask_lo | d->modmask_hi) != 0)
	  {
	    if ((d->modvar_lo | d->modvar_hi) == 0)
	      {
		lo = (lo & ~d->modmask_lo) | d->mod_lo;
		hi = (hi & ~d->modmask_hi) | d->mod_hi;
	      }
	    else if ((d->mod_lo | d->mod_hi) != 0)
	      {
		snprintf (enc_err, sizeof (enc_err),
			  "modifier '%s' is not modelled for `%s' on sm_%u; "
			  "refusing to emit a different instruction",
			  insn->mods != NULL ? insn->mods : "?",
			  req->mnemonic, req->mach);
		enc_err_fatal = true;
		return false;
	      }
	    else
	      {
		lo &= ~d->modmask_lo;
		hi &= ~d->modmask_hi;
	      }
	  }
      }
  }

  /* Control/scheduling word.  Gas has no scheduler: encode only what the
     caller supplied, zero otherwise.  */
  if (req->has_control)
    {
      hi &= ~((((uint64_t) 1 << 23) - 1) << (105 - 64));
      hi |= (req->control & (((uint64_t) 1 << 23) - 1)) << (105 - 64);
    }

  *out_lo = lo;
  *out_hi = hi;
  *cost = (unsigned int) __builtin_popcountll (insn->match) * 2 + insn->nops;
  return true;
}

bool
cuda_encode_insn (const struct cuda_insn_request *req,
		  struct cuda_encode_result *res, const char **err)
{
  const struct cuda_enc_field *fields;
  const struct cuda_enc_group *groups;
  const struct cuda_enc_insn *insns;
  const char *family;
  unsigned int count, i;
  uint64_t best_lo = 0, best_hi = 0, lo, hi;
  unsigned int best_cost = 0;
  const struct cuda_enc_insn *chosen = NULL;
  bool found = false, ambiguous = false;

  res->len = 0;
  res->nrelocs = 0;
  enc_err_fatal = false;
  family = family_for_mach (req->mach, &fields, &groups, &insns, &count);
  if (family == NULL)
    {
      snprintf (enc_err, sizeof (enc_err),
		"no encoder for sm_%u (supported: sm_70..sm_75 and sm_80..sm_90; "
		"sm_76..sm_79 and sm_91..sm_99 are unsupported)",
		req->mach);
      *err = enc_err;
      return false;
    }

  for (i = 0; i < count; i++)
    {
      const struct cuda_enc_insn *insn = &insns[i];
      unsigned int cost;

      if (strcasecmp (insn->mnemonic, req->mnemonic) != 0)
	continue;
      if (insn->nops != req->nops
	  && !((insn->flags & CUDA_ENC_F_IMPLICIT_PT)
	       && insn->nops == req->nops + 1)
	  && !(strcasecmp (req->mnemonic, "ret") == 0
	       && insn->nops == req->nops + 1))
	continue;
      /* A MEMDESC form needs descriptor operands; without them the
	 plain SIMMOFFSET variant is the only meaningful choice.  */
      if (strstr (insn->name, "MEMDESC") != NULL)
	{
	  unsigned int oi;
	  bool has_desc = false;
	  for (oi = 0; oi < req->nops; oi++)
	    if (req->ops[oi].kind == CUDA_OP_DESC
		|| req->ops[oi].kind == CUDA_OP_TMEM)
	      has_desc = true;
	  if (!has_desc)
	    continue;
	}
      if (!encode_one (req, family, fields, groups, insn, &lo, &hi, &cost))
	{
	  if (enc_err_fatal)
	    {
	      *err = enc_err;
	      return false;
	    }
	  continue;
	}
      if (!found || cost > best_cost)
	{
	  best_lo = lo;
	  best_hi = hi;
	  best_cost = cost;
	  chosen = insn;
	  found = true;
	  ambiguous = false;
	}
      else if (cost == best_cost && (lo != best_lo || hi != best_hi))
	ambiguous = true;
    }

  if (!found)
    {
      {
	unsigned int si;
	for (si = 0; si < req->nops; si++)
	  if (req->ops[si].kind == CUDA_OP_SYMBOL
	      && req->ops[si].name != NULL)
	    {
	      snprintf (enc_err, sizeof (enc_err),
			"symbolic operand `%s' needs a relocation; "
			"not supported yet", req->ops[si].name);
	      *err = enc_err;
	      return false;
	    }
      }
      if (strcasecmp (req->mnemonic, "ret") == 0)
	snprintf (enc_err, sizeof (enc_err),
		  "RET is parsed (`RET R12 0x20`) but the encoder table row "
		  "requires 3 operand groups and no RET encoding is implemented "
		  "for sm_%u", req->mach);
      else
	snprintf (enc_err, sizeof (enc_err),
		  "no encoding for `%s' with %u operand(s) on sm_%u",
		  req->mnemonic, req->nops, req->mach);
      *err = enc_err;
      return false;
    }
  if (chosen != NULL && (chosen->flags & CUDA_ENC_F_BRANCH))
    {
      if (!req->has_bra32)
	{
	  snprintf (enc_err, sizeof (enc_err),
		    "branch base bit is not modelled; add .bra32 0 or .bra32 1");
	  *err = enc_err;
	  return false;
	}
      if (req->bra32)
	best_lo |= (uint64_t) 1 << 32;
      else
	best_lo &= ~((uint64_t) 1 << 32);
    }

  if (ambiguous)
    {
      snprintf (enc_err, sizeof (enc_err),
		"ambiguous encoding for `%s' on sm_%u; supply a variant",
		req->mnemonic, req->mach);
      *err = enc_err;
      return false;
    }

  for (i = 0; i < 8; i++)
    {
      res->bytes[i] = (unsigned char) (best_lo >> (8 * i));
      res->bytes[8 + i] = (unsigned char) (best_hi >> (8 * i));
    }
  res->len = 16;
  return true;
}

/* Generated encoding facts (committed; regenerate with
   nvbinutils/tools/gen_cuda_enc_c.py).  */
#include "cuda-enc-volta.c"
