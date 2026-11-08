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

/* True when the request carries an operand of KIND.  */

static bool
cuda_has_operand_kind (const struct cuda_insn_request *req,
		       enum cuda_operand_kind kind)
{
  unsigned int i;

  for (i = 0; i < req->nops; i++)
    if (req->ops[i].kind == kind)
      return true;
  return false;
}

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

/* Dotted modifier suffixes, as the disassembler prints them.  Each entry
   maps a suffix token to the encoding field that holds it.  A suffix is
   only legal when the chosen row really carries that field, which is what
   selects between otherwise identical variants.  */

struct cuda_suffix
{
  const char *field;		/* field-name prefix in the generated table  */
  unsigned int value;
};

#define CUDA_MAX_SUFFIX 4

struct cuda_suffixes
{
  struct cuda_suffix item[CUDA_MAX_SUFFIX];
  unsigned int n;
  bool strong_gpu;		/* .STRONG.GPU also sets hw bit 13  */
};

static const struct
{
  const char *token;
  const char *field;
  unsigned int value;
} cuda_suffix_map[] =
{
  { "E", "e", 1 },
  { "EX", "e", 1 },
  { "EF", "cop", 0 },
  { "EL", "cop", 2 },
  { "LU", "cop", 3 },
  { "EU", "cop", 4 },
  { "NA", "cop", 5 },
  { "U8", "sz", 0 },
  { "S8", "sz", 1 },
  { "U16", "sz", 2 },
  { "S16", "sz", 3 },
  { "64", "sz", 5 },
  { "128", "sz", 6 },
  { "U32", "sz", 0 },
  { "CAS", "cas", 1 },
  { "FTZ", "ftz", 1 },
  { "FMZ", "fmz", 1 },
  { "F", "dstfmt", 0 },
  { "LT", "dstfmt", 1 },
  { "EQ", "dstfmt", 2 },
  { "LE", "dstfmt", 3 },
  { "GT", "dstfmt", 4 },
  { "NE", "dstfmt", 5 },
  { "GE", "dstfmt", 6 },
  { "T", "dstfmt", 7 },
  { "AND", "iswzA", 0 },
  { "OR", "iswzA", 1 },
  { "XOR", "iswzA", 2 },
  { "MMIO", "sem", 3 },
  { NULL, NULL, 0 }
};

/* Atomic operation suffixes, used by ATOM and RED instructions.  */
static const struct
{
  const char *token;
  unsigned int value;
} cuda_atom_map[] =
{
  { "ADD", 0 }, { "MIN", 1 }, { "MAX", 2 }, { "INC", 3 }, { "DEC", 4 },
  { "AND", 5 }, { "OR", 6 }, { "XOR", 7 }, { "EXCH", 8 }, { "SAFEADD", 9 },
  { NULL, 0 }
};

static bool
mnemonic_is_setp (const char *m)
{
  return (strncasecmp (m, "ISETP", 5) == 0 || strncasecmp (m, "UISETP", 6) == 0
	  || strncasecmp (m, "FSETP", 5) == 0 || strncasecmp (m, "HSETP", 5) == 0);
}

/* Parse "BASE.SUF.SUF" into BASE and the suffix tokens.  Returns false
   when a suffix is not one the encoder can model, so the caller can fail
   closed instead of dropping it.  */
static bool
parse_suffixes (const char *mnemonic, char *base, size_t base_size,
		struct cuda_suffixes *out, const char **err)
{
  const char *dot = strchr (mnemonic, '.');
  const char *p;
  /* The front end lower-cases the mnemonic, so every classifier here has
     to be case-insensitive.  */
  bool atom = (strncasecmp (mnemonic, "ATOM", 4) == 0
	       || strncasecmp (mnemonic, "RED", 3) == 0);
  bool setp = mnemonic_is_setp (mnemonic);
  bool imad = (strncasecmp (mnemonic, "imad", 4) == 0);

  out->n = 0;
  out->strong_gpu = false;
  if (dot == NULL)
    {
      size_t n = strlen (mnemonic);

      if (n + 1 > base_size)
	return false;
      memcpy (base, mnemonic, n + 1);
      return true;
    }
  if ((size_t) (dot - mnemonic) + 1 > base_size)
    return false;
  memcpy (base, mnemonic, (size_t) (dot - mnemonic));
  base[dot - mnemonic] = '\0';

  for (p = dot + 1; *p != '\0'; )
    {
      const char *end = strchr (p, '.');
      size_t len = end != NULL ? (size_t) (end - p) : strlen (p);
      char token[16];
      unsigned int i;

      if (len >= sizeof (token))
	return false;
      memcpy (token, p, len);
      token[len] = '\0';

      /* IMAD.MOV/.SHL/.IADD are operand-value aliases: the operands
	 already carry RZ / the constant, so nothing is written here.  */
      if (imad
	  && (strcasecmp (token, "MOV") == 0 || strcasecmp (token, "SHL") == 0
	      || strcasecmp (token, "IADD") == 0))
	;
      else if (strcasecmp (token, "STRONG") == 0 && end != NULL)
	{
	  const char *q = end + 1;

	  if (strncasecmp (q, "GPU", 3) == 0
	      && (q[3] == '\0' || q[3] == '.'))
	    {
	      out->item[out->n].field = "sem";
	      out->item[out->n].value = 1;
	      out->n++;
	      out->strong_gpu = true;
	      p = q + 3;
	      if (*p == '.')
		p++;
	      continue;
	    }
	  if (strncasecmp (q, "SYS", 3) == 0
	      && (q[3] == '\0' || q[3] == '.'))
	    {
	      out->item[out->n].field = "sem";
	      out->item[out->n].value = 2;
	      out->n++;
	      p = q + 3;
	      if (*p == '.')
		p++;
	      continue;
	    }
	  *err = "unrecognised .STRONG scope";
	  return false;
	}
      else if (atom)
	{
	  for (i = 0; cuda_atom_map[i].token != NULL; i++)
	    if (strcasecmp (token, cuda_atom_map[i].token) == 0)
	      break;
	  if (cuda_atom_map[i].token == NULL)
	    {
	      *err = "unrecognised atomic operation suffix";
	      return false;
	    }
	  if (out->n >= CUDA_MAX_SUFFIX)
	    {
	      *err = "too many modifier suffixes";
	      return false;
	    }
	  out->item[out->n].field = "op";
	  out->item[out->n].value = cuda_atom_map[i].value;
	  out->n++;
	}
      else
	{
	  for (i = 0; cuda_suffix_map[i].token != NULL; i++)
	    if (strcasecmp (token, cuda_suffix_map[i].token) == 0)
	      break;
	  if (cuda_suffix_map[i].token == NULL)
	    {
	      *err = "unrecognised modifier suffix";
	      return false;
	    }
	  /* .AND/.OR/.XOR is a boolean-op suffix only on SETP.  */
	  if (strcmp (cuda_suffix_map[i].field, "iswzA") == 0 && !setp)
	    {
	      *err = "boolean-op suffix on a non-SETP instruction";
	      return false;
	    }
	  if (out->n >= CUDA_MAX_SUFFIX)
	    {
	      *err = "too many modifier suffixes";
	      return false;
	    }
	  out->item[out->n].field = cuda_suffix_map[i].field;
	  out->item[out->n].value = cuda_suffix_map[i].value;
	  out->n++;
	}

      if (end == NULL)
	break;
      p = end + 1;
    }
  return true;
}

/* Apply the suffix values to the fields of the chosen row.  A suffix whose
   field is absent means this row cannot express it: return false so the
   caller can try another row, and if none fits, fail closed naming the
   suffix.  */

static bool
apply_suffixes (const struct cuda_enc_field *fields,
		const struct cuda_enc_insn *insn,
		const struct cuda_suffixes *suf, uint64_t *lo, uint64_t *hi,
		uint64_t *mask_lo, uint64_t *mask_hi)
{
  unsigned int s, i;

  *mask_lo = 0;
  *mask_hi = 0;
  for (s = 0; s < suf->n; s++)
    {
      size_t len = strlen (suf->item[s].field);
      bool found = false;

      for (i = 0; i < insn->nfields; i++)
	{
	  const struct cuda_enc_field *f = &fields[insn->first_field + i];
	  unsigned int b;

	  if (f->kind != 8 || f->name == NULL)
	    continue;
	  if (strncmp (f->name, suf->item[s].field, len) != 0)
	    continue;
	  put_bits (lo, hi, f->lo, f->width, suf->item[s].value);
	  for (b = 0; b < f->width; b++)
	    {
	      unsigned int pos = f->lo + b;

	      if (pos < 64)
		*mask_lo |= (uint64_t) 1 << pos;
	      else
		*mask_hi |= (uint64_t) 1 << (pos - 64);
	    }
	  found = true;
	  break;
	}
      if (!found)
	return false;
    }
  if (suf->strong_gpu)
    *mask_hi |= (uint64_t) 1 << 13;
  return true;
}

static bool
encode_one (const struct cuda_insn_request *req, const char *family,
	    const struct cuda_enc_field *fields,
	    const struct cuda_enc_group *groups,
	    const struct cuda_enc_insn *insn,
	    const struct cuda_suffixes *suf, uint64_t *out_lo,
	    uint64_t *out_hi, unsigned int *cost,
	    struct cuda_reloc_request *relout, unsigned int *nrelout)
{
  uint64_t lo, hi;
  unsigned int g, i, opidx = 0;

  *nrelout = 0;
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
      /* A branch target may be written as a symbol: the immediate field
	 then receives zero and the front end emits a CUDA relocation, the
	 same shape nvcc produces for a cross-function branch.  */
      if (!operand_matches (grp->kind, op)
	  && !(grp->kind == K_IMM && op->kind == CUDA_OP_SYMBOL
	       && (insn->flags & CUDA_ENC_F_BRANCH)))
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
	  if (op->kind == CUDA_OP_SYMBOL)
	    {
	      struct cuda_reloc_request *r;

	      if (!(insn->flags & CUDA_ENC_F_BRANCH))
		return false;
	      if (*nrelout >= 1)
		return false;
	      /* The whole instruction is the relocation site, exactly as
		 nvcc emits it (r_offset = instruction start, field zero).
		 BFD_RELOC_CUDA_CALL resolves to the 47-bit absolute form on
		 pre-Hopper cores and the 55-bit split form from sm_90.  */
	      r = &relout[(*nrelout)++];
	      memset (r, 0, sizeof (*r));
	      r->op_index = opidx - 1;
	      r->offset = 0;
	      r->size = 16;
	      r->addend = 0;
	      r->pcrel = 0;
	      r->type = BFD_RELOC_CUDA_CALL;
	      for (i = 0; i < grp->nf; i++)
		{
		  const struct cuda_enc_field *f
		    = &fields[insn->first_field + grp->fidx[i]];
		  put_bits (&lo, &hi, f->lo, f->width, 0);
		}
	      continue;
	    }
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

  /* Modifier suffixes spelled in the source.  They are applied before the
     corpus defaults and their bits are excluded from the default fill and
     from the fail-closed check, because here the source really does state
     the value.  */
  {
    uint64_t suf_lo, suf_hi;

    if (suf->n != 0 || suf->strong_gpu)
      {
	if (!apply_suffixes (fields, insn, suf, &lo, &hi, &suf_lo, &suf_hi))
	  return false;		/* this row cannot express the suffix  */
      }
    else
      suf_lo = suf_hi = 0;

    /* Corpus defaults for bits the macros do not describe.  */
    {
      const struct cuda_enc_default *d
	= find_default (family, insn->opcode, insn->name);
      if (d != NULL)
	{
	  uint64_t mask_lo = d->mask_lo & ~suf_lo;
	  uint64_t mask_hi = d->mask_hi & ~suf_hi;

	  lo = (lo & ~mask_lo) | (d->value_lo & mask_lo);
	  hi = (hi & ~mask_hi) | (d->value_hi & mask_hi);

	  /* Modifier bits (cache ops, rounding, negate/absolute and the like)
	     are ordinary encoding fields, so the macros do not fix them.  The
	     source spells some of them as dotted suffixes; those are already
	     applied and excluded here.  For the rest:
	       - constant across the corpus: a property of this encoding, so
		 emit it;
	       - varying but zero in the majority: an unspelled source line
		 means "no modifier", so clear them;
	       - varying with a non-zero majority: the corpus mostly encodes a
		 non-zero form whose deletion the disassembler does not print as
		 a suffix (measured: LD.E.STRONG.SYS has cop/sz non-zero and no
		 suffix for them), so refuse rather than emit a different
		 instruction.  */
	  {
	    uint64_t mm_lo = d->modmask_lo & ~suf_lo;
	    uint64_t mm_hi = d->modmask_hi & ~suf_hi;

	    if ((mm_lo | mm_hi) != 0)
	      {
		uint64_t mv_lo = d->modvar_lo & ~suf_lo;
		uint64_t mv_hi = d->modvar_hi & ~suf_hi;

		if ((mv_lo | mv_hi) == 0)
		  {
		    lo = (lo & ~mm_lo) | (d->mod_lo & mm_lo);
		    hi = (hi & ~mm_hi) | (d->mod_hi & mm_hi);
		  }
		else if (((d->mod_lo & mm_lo) | (d->mod_hi & mm_hi)) != 0)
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
		    lo &= ~mm_lo;
		    hi &= ~mm_hi;
		  }
	      }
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
  struct cuda_reloc_request crel, best_rel;
  unsigned int cnrel = 0, best_nrel = 0;
  unsigned int best_cost = 0;
  const struct cuda_enc_insn *chosen = NULL;
  bool found = false, ambiguous = false;
  struct cuda_suffixes suf;
  char base[32];
  const char *suf_err = NULL;
  bool saw_suffix_unfit = false;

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

  if (!parse_suffixes (req->mnemonic, base, sizeof (base), &suf, &suf_err))
    {
      snprintf (enc_err, sizeof (enc_err),
		"%s in `%s' on sm_%u; refusing to guess",
		suf_err != NULL ? suf_err : "unparsable modifier suffix",
		req->mnemonic, req->mach);
      *err = enc_err;
      return false;
    }

  for (i = 0; i < count; i++)
    {
      const struct cuda_enc_insn *insn = &insns[i];
      unsigned int cost;

      if (strcasecmp (insn->mnemonic, base) != 0)
	continue;
      /* A row may declare more operand groups than the source spells: the
	 printer folds a trailing implicit PT predicate, and some rows carry
	 both a guard group and a predicate group.  encode_one fills only a
	 trailing PRED group with PT and fails on anything else, so a looser
	 precheck here cannot silently accept a wrong shape.  A row with FEWER
	 groups than the source is always wrong.  */
      if (insn->nops < req->nops)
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
      if (!encode_one (req, family, fields, groups, insn, &suf,
		       &lo, &hi, &cost, &crel, &cnrel))
	{
	  if (enc_err_fatal)
	    {
	      *err = enc_err;
	      return false;
	    }
	  if (suf.n != 0 || suf.strong_gpu)
	    saw_suffix_unfit = true;
	  continue;
	}
      if (!found || cost > best_cost)
	{
	  best_lo = lo;
	  best_hi = hi;
	  best_cost = cost;
	  chosen = insn;
	  best_rel = crel;
	  best_nrel = cnrel;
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
      if (saw_suffix_unfit)
	snprintf (enc_err, sizeof (enc_err),
		  "modifier suffix in `%s' cannot be expressed by any "
		  "encoding row for its operand form on sm_%u; refusing to "
		  "drop it", req->mnemonic, req->mach);
      else if (cuda_has_operand_kind (req, CUDA_OP_CBANK))
	snprintf (enc_err, sizeof (enc_err),
		  "constant-bank operand in `%s' is parsed but not encoded: "
		  "bank (54..58) and offset (40..53, /4) are known, but the "
		  "register field such a form leaves is not modelled",
		  req->mnemonic);
      else if (cuda_has_operand_kind (req, CUDA_OP_DESC))
	snprintf (enc_err, sizeof (enc_err),
		  "descriptor operand in `%s' is parsed but not encoded: the "
		  "row's descriptor field geometry is not modelled for this "
		  "instruction; refusing to guess", req->mnemonic);
      else if (cuda_has_operand_kind (req, CUDA_OP_TMEM)
	       || cuda_has_operand_kind (req, CUDA_OP_VECTOR))
	snprintf (enc_err, sizeof (enc_err),
		  "TMEM/vector operand in `%s' is parsed but not encoded on "
		  "sm_%u", req->mnemonic, req->mach);
      else if (strcasecmp (base, "ret") == 0)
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
  for (i = 0; i < best_nrel; i++)
    res->relocs[i] = best_rel;
  res->nrelocs = best_nrel;
  return true;
}

/* Generated encoding facts (committed; regenerate with
   nvbinutils/tools/gen_cuda_enc_c.py).  */
#include "cuda-enc-volta.c"
