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
#include "elf/nvidia.h"

#include <string.h>
#include <strings.h>
#include <stdio.h>
#include <stdint.h>
#include <ctype.h>

/* Field kinds in the generated tables (the decoder's numbering).  */
#define K_GUARD		1
#define K_PRED		2
#define K_GPR		3
#define K_UGPR		4
#define K_IMM		5
#define K_MEM		6
#define K_BAR		7
#define K_MODIFIER	8	/* bits the printed form does not spell out */
#define K_NEGPRED	9	/* the negated predicate of LOP3.LUT */
/* A constant that the disassembler prints as a floating-point value: the
   FFMA constant (IEEE binary32) and the two HFMA2 constants (IEEE
   binary16).  The printed form is the contract, so the assembler has to
   read the value the printer wrote, not the bits behind it.  */
#define K_F32		10
#define K_F16		11

/* The barrier mode of a BAR.SYNCALL: the value NVIDIA's headers give the
   SYNCALL keyword (GA10X_KEYWORD_BARSYNCALL_SYNCALL, and the same in the
   gv10x and tu10x headers).  It is the Pq field of the row, at bits
   77..79.  */
#define CUDA_BAR_SYNCALL_MODE 4

/* The cond field of a branch, at bits 33:32 (NVIDIA's Volta+ headers:
   GA10X_SET_FIELD_BITS_2_33_32_cond_LO, and the same in the gv10x and
   tu10x headers).  */
#define CUDA_BRANCH_COND_LO 32
#define CUDA_BRANCH_COND_WIDTH 2

static char enc_err[512];
static bool enc_err_fatal;
/* Set when the fatal error is about the TEXT and not about the row: the
   printed form does not determine the word, so no row of the instruction
   can encode it.  A fatal error about a row alone (the row's corpus
   facts vary, the row has no field for the source) does not stop
   another row of the same instruction from encoding the source.  */
static bool enc_err_text;

/* Set by encode_one when a `.reuse' operand landed on a field that has no
   reuse slot, so that the final diagnostic can say so.  */
static bool enc_reuse_unfit;

/* Set by encode_one when a negated source ("-Rn") landed on a row that
   has no negation bit for that source, so that the final diagnostic can
   name the modifier.  */
static bool enc_neg_unfit;

/* The operand-reuse flags of the Volta+ control word (bits 105..127; see
   nvbinutils/docs/spec-control.md, field "reuse" at 17..20 of the word).
   Bits 122, 123 and 124 mark the register whose 8-bit field starts at bit
   24, 32 and 64.  Measured: 2660 of 2660 corpus instructions (sm_70 ..
   sm_90a) that set a reuse bit or print `.reuse' agree with this table;
   bit 125 is never set.  The disassembler prints `.reuse' from the same
   table (opcodes/cuda-dis.c, cuda_volta_reuse).

   How the assembler sets these bits:
     - `.control 0x...' supplies all 23 control bits, the reuse field
       included, exactly as given;
     - a `.reuse' suffix on a register operand sets the one reuse bit of
       that register's field, on top of whatever `.control' supplied.
   Nothing else sets them: without `.control' and without `.reuse' the
   field is zero, and a `.reuse' on a field that has no reuse slot is
   refused.  So the suffix maps to one bit, deterministically, and the
   control word is still never invented.  */

static const struct
{
  uint8_t field_lo;
  uint8_t reuse_bit;
} cuda_volta_reuse[] =
{
  { 24, 122 },
  { 32, 123 },
  { 64, 124 },
};

/* The reuse bit of a register group, or -1 when it has none.  */

static int
cuda_reuse_bit (const struct cuda_enc_field *fields,
		const struct cuda_enc_insn *insn,
		const struct cuda_enc_group *grp)
{
  const struct cuda_enc_field *f;
  unsigned int k;

  if (grp->kind != K_GPR || grp->nf != 1)
    return -1;
  f = &fields[insn->first_field + grp->fidx[0]];
  if (f->kind != K_GPR || f->width != 8)
    return -1;
  for (k = 0; k < sizeof cuda_volta_reuse / sizeof cuda_volta_reuse[0]; k++)
    if (f->lo == cuda_volta_reuse[k].field_lo)
      return cuda_volta_reuse[k].reuse_bit;
  return -1;
}

/* The negation bit of the source in group G, as the generator recorded
   it: the modifier names of the row end with ";neg=<group>:<field>@<bit>
   ,...".  The field index within the row, or -1 when the row has no
   negation bit for that source.  */

static int
cuda_neg_field (const struct cuda_enc_insn *insn,
		const struct cuda_enc_field *fields, unsigned int g)
{
  const char *p;
  unsigned int i;

  if (insn->mods == NULL)
    return -1;
  p = strstr (insn->mods, ";neg=");
  if (p == NULL)
    return -1;
  p += 5;
  while (*p != '\0' && *p != ',')
    {
      unsigned int grp = 0;
      const char *name;
      size_t len;

      if (!isdigit ((unsigned char) *p))
	return -1;
      while (isdigit ((unsigned char) *p))
	grp = grp * 10 + (unsigned int) (*p++ - '0');
      if (*p != ':')
	return -1;
      p++;
      name = p;
      while (*p != '\0' && *p != '@' && *p != ',')
	p++;
      len = (size_t) (p - name);
      if (*p != '@')
	return -1;
      if (grp == g)
	{
	  for (i = 0; i < insn->nfields; i++)
	    {
	      const struct cuda_enc_field *f
		= &fields[insn->first_field + i];

	      if (f->name != NULL && strlen (f->name) == len
		  && strncmp (f->name, name, len) == 0)
		return (int) i;
	    }
	  return -1;
	}
      while (*p != '\0' && *p != ',')
	p++;
      if (*p == ',')
	p++;
    }
  return -1;
}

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

/* True when the printer recognises the instruction only as a whole word.
   opcodes/cuda-dis.c prints these Hopper instructions from its table of
   the Hopper words (cuda_hopper_words) because no decode row names
   them: their field layout is not known.  The encoder cannot assemble
   them either, and saying that is more useful than the generic "no
   encoding" refusal: the text names fields the instruction does not
   have.  */
static bool
cuda_whole_word_only (const char *mnemonic)
{
  static const char *const names[] = {
    "elect",
    "syncs.cctl.ivall",
    "ucgabar_wait",
    "usetmaxreg.dealloc.ctapool",
    "usetmaxreg.try_alloc.ctapool",
    "usetshmsz",
    "warpgroupset.ac",
    "warpgroupset.sb"
  };
  unsigned int i;

  for (i = 0; i < sizeof names / sizeof names[0]; i++)
    if (strcasecmp (mnemonic, names[i]) == 0)
      return true;
  return false;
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
find_default (const char *family, unsigned int opcode, const char *name,
	      int neg)
{
  unsigned int i;
  for (i = 0; i < cuda_enc_defaults_count; i++)
    {
      const struct cuda_enc_default *d = &cuda_enc_defaults[i];
      if (d->opcode == opcode && strcmp (d->name, name) == 0
	  && strcmp (d->family, family) == 0
	  && d->neg == neg)
	return d;
    }
  return NULL;
}

/* The value of the row's negation bit: the "!" the printer writes in
   front of the predicate it spells out.  It is -1 for a row that has no
   such bit.  The value is read from the instruction word the encoder has
   built so far, because the source says it: the operand the printer
   negated.  */
static int
cuda_neg_value (const struct cuda_enc_insn *insn,
		 const struct cuda_enc_field *fields,
		 uint64_t lo, uint64_t hi)
{
  unsigned int i;

  for (i = 0; i < insn->nfields; i++)
    {
      const struct cuda_enc_field *f = &fields[insn->first_field + i];
      uint64_t mask, word;

      if (f->kind != K_NEGPRED)
	continue;
      mask = f->width >= 64 ? ~(uint64_t) 0
			     : (((uint64_t) 1 << f->width) - 1);
      word = f->lo < 64 ? lo : hi;
      return (int) ((word >> (f->lo & 63)) & mask);
    }
  return -1;
}

/* The number of a special register, from the name the assembler was
   given.  The disassembler prints SR<n> for a number it has no name for,
   SRZ for the zero register, and the name from the shared table
   otherwise.  Returns false for a name that is not a special register.  */
static bool
cuda_sr_number (const char *name, unsigned int mach, unsigned int *num)
{
  unsigned int i;

  if (name == NULL)
    return false;
  /* The per-architecture names first, as the disassembler does: a name
     belongs to the architectures it is printed on and to no other.  */
  for (i = 0; i < sizeof (cuda_sr_arch_names) / sizeof (cuda_sr_arch_names[0]);
       i++)
    if (strcasecmp (cuda_sr_arch_names[i].name, name) == 0)
      {
	if (mach < cuda_sr_arch_names[i].mach_lo
	    || mach > cuda_sr_arch_names[i].mach_hi)
	  return false;
	*num = cuda_sr_arch_names[i].num;
	return true;
      }
  if (strcasecmp (name, "SRZ") == 0)
    {
      *num = CUDA_SR_ZERO;
      return true;
    }
  if (strncasecmp (name, "SR", 2) == 0 && isdigit ((unsigned char) name[2]))
    {
      char *end;
      unsigned long v;

      errno = 0;
      v = strtoul (name + 2, &end, 10);
      if (*end == '\0' && errno == 0 && v <= 0xff)
	{
	  *num = (unsigned int) v;
	  return true;
	}
      return false;
    }
  for (i = 0; i < sizeof (cuda_sr_names) / sizeof (cuda_sr_names[0]); i++)
    if (strcasecmp (cuda_sr_names[i].name, name) == 0)
      {
	/* A number the disassembler prints by an architecture-specific
	   name on this architecture is not spelt by its shared name.  */
	unsigned int j;

	for (j = 0;
	     j < sizeof (cuda_sr_arch_names) / sizeof (cuda_sr_arch_names[0]);
	     j++)
	  if (cuda_sr_arch_names[j].num == cuda_sr_names[i].num
	      && mach >= cuda_sr_arch_names[j].mach_lo
	      && mach <= cuda_sr_arch_names[j].mach_hi)
	    return false;
	*num = cuda_sr_names[i].num;
	return true;
      }
  return false;
}

static bool
operand_matches (unsigned int tkind, const struct cuda_operand *op)
{
  switch (tkind)
    {
    case K_GPR:  return op->kind == CUDA_OP_GPR;
    case K_UGPR: return op->kind == CUDA_OP_UGPR;
    case K_PRED: return op->kind == CUDA_OP_PRED || op->kind == CUDA_OP_UPRED;
    case K_NEGPRED: return op->kind == CUDA_OP_PRED;
    case K_BAR:  return op->kind == CUDA_OP_BARRIER;
    case K_IMM:  return op->kind == CUDA_OP_IMM || op->kind == CUDA_OP_SYSREG;
    case K_F32:
    case K_F16:  return op->kind == CUDA_OP_IMM;
    case K_MEM:  return op->kind == CUDA_OP_MEM;
    default:     return false;
    }
}

/* True when the group holds the barrier name of a barrier instruction:
   the field the printer writes as a number ("B2R R4, 0x0", "R2B 0xf,
   RZ"; opcodes/cuda-dis.c prints the barname of B2R and of opcode 0x31e
   as a number, the barReg slot of BMOV/BREAK/BSSY/BSYNC as a "B<n>").  */

static bool
cuda_bar_is_name (const struct cuda_enc_insn *insn,
		  const struct cuda_enc_field *fields,
		  const struct cuda_enc_group *grp)
{
  unsigned int i;

  for (i = 0; i < grp->nf; i++)
    {
      const struct cuda_enc_field *f
	= &fields[insn->first_field + grp->fidx[i]];

      if (f->name != NULL && strncmp (f->name, "barname", 7) == 0)
	return true;
    }
  return false;
}

/* True when the group holds the PC register of an RPCMOV: the field the
   printer writes as "Rpc.LO" or "Rpc.HI" (opcodes/cuda-dis.c writes the
   RpcN field that way, and the header names its two values
   KEYWORD_PC_REG_RPC_LO 0 and KEYWORD_PC_REG_RPC_HI 1; ga10x_sass.h and
   its siblings).  No other field takes that name, and this one takes
   nothing else: a source that names the PC register where the row has no
   such field is refused, and so is a source that fills the RpcN field
   with another spelling.  */

static bool
cuda_bar_is_rpcn (const struct cuda_enc_insn *insn,
		  const struct cuda_enc_field *fields,
		  const struct cuda_enc_group *grp)
{
  unsigned int i;

  for (i = 0; i < grp->nf; i++)
    {
      const struct cuda_enc_field *f
	= &fields[insn->first_field + grp->fidx[i]];

      if (f->name != NULL && strncmp (f->name, "RpcN", 4) == 0)
	return true;
    }
  return false;
}

/* The IEEE binary16 bits of a value, rounded to nearest (ties to even).

   False when the value does not fit the format: it would become an
   infinity, and the field is range-checked like every other immediate.  */
static bool
cuda_double_to_half (double d, unsigned int *out)
{
  union { double d; unsigned long long u; } c;
  unsigned int sign, exp;
  unsigned long long frac, sig, rem, m, roundbit;
  int k, eh;

  c.d = d;
  sign = (unsigned int) ((c.u >> 63) & 1);
  exp = (unsigned int) ((c.u >> 52) & 0x7ff);
  frac = c.u & 0xfffffffffffffULL;

  if (exp == 0x7ff)
    {
      /* An infinity or a NaN.  A NaN has no bit pattern a printer
	 would write, so it is refused; an infinity is one.  */
      if (frac != 0)
	return false;
      *out = (sign << 15) | 0x7c00;
      return true;
    }
  if (exp == 0)
    {
      /* A denormal double (or a zero) is below the smallest half.  */
      *out = sign << 15;
      return true;
    }

  sig = (1ULL << 52) | frac;
  /* The half holds 11 significand bits, the double 53: 42 bits are cut
     in the normal case, and more when the value is subnormal in the
     half.  M keeps the implicit bit of a normal half (0x400..0x7ff); a
     subnormal half has exponent field 0 and M below 0x400.  */
  if (exp >= 1009)
    {
      k = 42;
      eh = (int) exp - 1008;
    }
  else
    {
      k = 1051 - (int) exp;
      eh = 0;
      if (k > 54)
	{
	  /* Below half the smallest subnormal: rounds to zero.  */
	  *out = sign << 15;
	  return true;
	}
    }
  m = sig >> k;
  rem = sig & ((1ULL << k) - 1);
  roundbit = 1ULL << (k - 1);
  if (rem > roundbit || (rem == roundbit && (m & 1) != 0))
    m++;
  if (eh == 0)
    {
      /* A subnormal half; rounding up to 0x400 is the smallest normal
	 one, which the same bits spell.  */
      *out = (sign << 15) | (unsigned int) m;
      return true;
    }
  if (m == 0x800)
    {
      /* The rounding carried into the next exponent.  */
      m = 0x400;
      eh++;
    }
  if (eh > 30)
    return false;		/* out of range: it would be an infinity */
  *out = (sign << 15) | ((unsigned int) eh << 10) | ((unsigned int) m & 0x3ff);
  return true;
}

/* The bits of a floating-point constant.

   The disassembler prints such a constant as its decimal value: the
   FFMA constant of the Hopper and Blackwell corpora prints as "2", the
   HFMA2 constant as "1.9375".  A decimal in the source is therefore the
   value of the constant, and a hexadecimal literal is its bit pattern
   (the way the constants of the older prints were spelled).

   The conversion rounds to nearest, ties to even, and a value that does
   not fit the format is refused: the field is range-checked like every
   other immediate.  */
static bool
cuda_float_bits (unsigned int kind, const struct cuda_operand *op,
		 unsigned int width, const char *mnemonic,
		 unsigned int mach, unsigned int *bits)
{
  if (op->flags & CUDA_OPF_HEX)
    {
      /* The literal spells the bits of the field.  */
      if (op->imm < 0
	  || (width < 64
	      && (unsigned long long) op->imm >= ((unsigned long long) 1 << width)))
	{
	  snprintf (enc_err, sizeof enc_err,
		    "immediate 0x%llx for `%s' does not fit a %u-bit field",
		    (unsigned long long) op->imm, mnemonic, width);
	  enc_err_fatal = true;
	  return false;
	}
      *bits = (unsigned int) op->imm;
      return true;
    }
  if (!(op->flags & CUDA_OPF_DECIMAL))
    {
      snprintf (enc_err, sizeof enc_err,
		"the constant of `%s' on sm_%u is a floating-point value, "
		"but the source spells neither a value nor a bit pattern",
		mnemonic, mach);
      enc_err_fatal = true;
      return false;
    }
  if (kind == K_F32)
    {
      float f = (float) op->fimm;

      if (op->fimm != op->fimm)
	{
	  snprintf (enc_err, sizeof enc_err,
		    "the constant of `%s' on sm_%u is not a number", mnemonic,
		    mach);
	  enc_err_fatal = true;
	  return false;
	}
      if (op->fimm > 3.40282346638528859812e+38
	  || op->fimm < -3.40282346638528859812e+38)
	{
	  snprintf (enc_err, sizeof enc_err,
		    "the constant %g of `%s' does not fit a 32-bit "
		    "floating-point field", op->fimm, mnemonic);
	  enc_err_fatal = true;
	  return false;
	}
      memcpy (bits, &f, sizeof (f));
      return true;
    }
  if (!cuda_double_to_half (op->fimm, bits))
    {
      snprintf (enc_err, sizeof enc_err,
		"the constant %g of `%s' does not fit a 16-bit "
		"floating-point field", op->fimm, mnemonic);
      enc_err_fatal = true;
      return false;
    }
  return true;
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
  /* The scope a .STRONG names (CTA 0, SM 1, GPU 2, SYS 3), or -1.  */
  int strong_scope;
  bool syncall;		/* .SYNCALL: the barrier form without operands  */
};

static const struct
{
  const char *token;
  const char *field;
  unsigned int value;
} cuda_suffix_map[] =
{
  { "E", "e", 1 },
  /* -M lossless writes TTUOPEN.NOE when e_HI is zero; bare
     TTUOPEN remains ambiguous and is refused by the form facts.  */
  { "NOE", "e", 0 },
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
  /* -M lossless writes R2B.WARP when the rnd field (the mode of a read
     of a barrier register, the header's rnd_HI at 79:78) holds
     MODE_BAR_WARP_WARP = 2; bare R2B stays ambiguous and is refused by
     the form facts (sm_75 and sm_90 print "R2B" for both modes).  */
  { "WARP", "rnd", 2 },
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

/* The mode of a breakpoint: the header's cop_HI of the BPT row (the bits
   86..84) holds it, and the keywords the header publishes are
   BPTMODE_DRAIN_ILLEGAL 0, _CAL 1, _PAUSE 2, _TRAP 3, _INT 4, _DRAIN 5
   and _PAUSE_QUIET 6.  -M lossless writes the mode as a suffix of the
   name ("BPT.PAUSE", "BPT.DRAIN", "BPT.PAUSE_QUIET"), so the source
   names the value; bare BPT stays ambiguous and is refused by the form
   facts.  The mode is a suffix of a BPT only: the cop field of the
   other instructions holds the cache operation (EF, EN, EL, LU, EU, NA)
   and not the mode of a breakpoint.  */
static const struct
{
  const char *token;
  unsigned int value;
} cuda_bpt_mode_map[] =
{
  { "DRAIN_ILLEGAL", 0 },
  { "CAL", 1 },
  { "PAUSE", 2 },
  { "TRAP", 3 },
  { "INT", 4 },
  { "DRAIN", 5 },
  { "PAUSE_QUIET", 6 },
  { NULL, 0 }
};

/* ------------------------------------------------------------------ */
/* Constant-bank descriptor.

   The address of a c[bank][offset] operand is not described by any field
   of the instruction tables: it lives in bits that no encoder row claims.
   The layout was measured over every c[...] operand of NVIDIA's own
   disassembly and is written down in nvbinutils/docs/cbank-geometry.md:

     bank    bits 54..58   (5 bits)
     offset  bits 40..53   (14 bits, the byte offset divided by four)
     offset  bits 39..53   (15 bits) for LDCU

   The encoder sets those bits directly, after the fields of the row are
   placed, and keeps the corpus defaults from overwriting them.  */

#define CUDA_CBANK_BANK_LO 54
#define CUDA_CBANK_BANK_WIDTH 5
#define CUDA_CBANK_OFF_LO 40
#define CUDA_CBANK_OFF_WIDTH 14
#define CUDA_CBANK_OFF_LO_WIDE 39
#define CUDA_CBANK_OFF_WIDTH_WIDE 15

/* LDCU is the form with the wider offset field (opcodes/cuda-dis.c,
   cuda_cbank_offset_ldcu).  ULDC is not: sm_75..sm_88 words hold its
   offset at 40..53 like every other form ("ULDC.64 UR4, c[0x0][0x160]"
   has 0x58 at bit 40).  */
static bool
cuda_cbank_wide (const struct cuda_enc_insn *insn)
{
  return strncasecmp (insn->mnemonic, "LDCU", 4) == 0;
}

/* Write the descriptor of the constant-bank operand OP into LO/HI and
   record the bits it uses in MASK_LO/MASK_HI, so that the corpus facts
   about the other bits cannot overwrite them.  */
static bool
cuda_put_cbank (const struct cuda_insn_request *req,
		const struct cuda_operand *op, bool wide,
		uint64_t *lo, uint64_t *hi, uint64_t *mask_lo,
		uint64_t *mask_hi)
{
  unsigned int off_lo = wide ? CUDA_CBANK_OFF_LO_WIDE : CUDA_CBANK_OFF_LO;
  unsigned int off_w = wide ? CUDA_CBANK_OFF_WIDTH_WIDE
			    : CUDA_CBANK_OFF_WIDTH;
  uint64_t off;

  if (op->bank == ~0U || op->bank >= (1U << CUDA_CBANK_BANK_WIDTH))
    {
      snprintf (enc_err, sizeof (enc_err),
		"constant bank 0x%x in `%s' does not fit the %u-bit bank field",
		op->bank, req->mnemonic, CUDA_CBANK_BANK_WIDTH);
      enc_err_fatal = true;
      return false;
    }
  if (op->imm < 0 || (op->imm & 3) != 0)
    {
      snprintf (enc_err, sizeof (enc_err),
		"constant-bank offset 0x%llx in `%s' is not a multiple of four",
		(unsigned long long) op->imm, req->mnemonic);
      enc_err_fatal = true;
      return false;
    }
  off = (uint64_t) op->imm / 4;
  if (off >= ((uint64_t) 1 << off_w))
    {
      snprintf (enc_err, sizeof (enc_err),
		"constant-bank offset 0x%llx in `%s' does not fit the %u-bit "
		"offset field", (unsigned long long) op->imm, req->mnemonic,
		off_w);
      enc_err_fatal = true;
      return false;
    }
  put_bits (lo, hi, off_lo, off_w, off);
  put_bits (lo, hi, CUDA_CBANK_BANK_LO, CUDA_CBANK_BANK_WIDTH, op->bank);
  *mask_lo = (mask_width (off_w) << off_lo)
	     | (mask_width (CUDA_CBANK_BANK_WIDTH) << CUDA_CBANK_BANK_LO);
  *mask_hi = 0;
  return true;
}

/* A constant-bank operand is an address, not a register.  It fills a
   group only when the row keeps a register for it: the LDC/LDCU forms
   print the index register inside the c[bank][Rn+offset] operand, so
   the register it names is the row's own source register.  ULDC has no
   register slot for the address at all.  Every other form that computes
   the address (IMAD, etc.) also has no register slot for one, so the
   operand only sets the descriptor bits.  */
static bool
cuda_group_takes_cbank (const struct cuda_enc_insn *insn,
			const struct cuda_enc_group *grp)
{
  if (grp->kind != K_GPR && grp->kind != K_UGPR)
    return false;
  return strcasecmp (insn->mnemonic, "LDC") == 0
	 || strcasecmp (insn->mnemonic, "LDCU") == 0;
}

/* The address of a sm_80 load whose printed form names a uniform
   register: desc[URn][R1.64+off] or [R1+URn+off] (LDL), [Rk+URn+off]
   (LDS), the layout bit 91 selects.  Without a UR the source is [Rk+off] and the row's
   own fields encode it with bit 91 clear.  The decoder's ga10x table
   (nvbinutils/tools/gen_sass_tables.py, UNIFORM_FIELD_NAMES) reads the
   three of them from Ra (24..31), Ra_URb (32..37) and Ra_offset (40..63,
   signed); the encoder table of the row has no Ra_URb field and, for LD,
   an offset field at 32..63 that only the [Rk+off] layout (bit 72 set,
   printed LD.E) uses.  So the layout is written here, as for the
   constant-bank descriptor, and MASK_LO keeps the corpus facts off it.
   Any other row refuses the operand.  */
/* The address of a uniform-register global access, in every spelling
   the disassemblers print (MEMORY, binutils aee78c21e; nvdisasm agrees):
     desc[URn][Rk.64+off]   descriptor, 64-bit base (bit 90 set)
     [Rk.U32+URn+off]       uniform window, 32-bit base (bit 90 clear)
     [Rk.64+URn+off]        sm_75: the same word with a 64-bit base
     [URn+off]              the base is RZ: below sm_80 a 64-bit base
			    (bit 90 set in every sm_75 corpus word), on
			    sm_80.. the uniform window (bit 90 clear).
   BASE, UREG and WIDE (bit 90) are set; false for any other operand.  */
static bool
cuda_ur_address (const struct cuda_insn_request *req,
		 const struct cuda_operand *op, unsigned int *base,
		 unsigned int *ureg, int *wide)
{
  if (op->kind == CUDA_OP_DESC)
    {
      if (op->reg == ~0U || (op->flags & CUDA_OPF_U32)
	  || (op->width != 0 && op->width != 64))
	return false;
      *base = op->reg;
      *ureg = op->ureg;
      *wide = 1;
      return *ureg <= 63;
    }
  if (op->kind != CUDA_OP_MEM)
    return false;
  if (op->flags & CUDA_OPF_UREG_INDEX)
    {
      if (op->reg == ~0U || (op->flags & CUDA_OPF_UNIFORM))
	return false;
      *base = op->reg;
      *ureg = op->ureg;
      if (op->flags & CUDA_OPF_U32)
	*wide = 0;
      else if (op->width == 64)
	*wide = 1;
      else
	return false;
      return *ureg <= 63;
    }
  if ((op->flags & CUDA_OPF_UNIFORM) && op->reg != ~0U && op->width == 0
      && !(op->flags & CUDA_OPF_U32))
    {
      *base = 0xff;
      *ureg = op->reg;
      *wide = req->mach < 80 ? 1 : 0;
      return *ureg <= 63;
    }
  return false;
}

/* True for the global-memory rows whose address takes a uniform register
   (the MEMDESC rows of ga10x, the UNIFORM__RA rows of tu10x).  */
static bool
cuda_ur_global_row (const struct cuda_enc_insn *insn)
{
  return strstr (insn->name, "MEMDESC") != NULL
	 || strstr (insn->name, "UNIFORM__RA") != NULL;
}

/* desc[URn][Rk.64+off] of a global-memory MEMDESC row (LDG 0x981, ST
   0x985, STG 0x986, ...) on sm_80..sm_90: Ra 24..31, the offset at
   40..63, the UR at 32..37, or at 64..69 when the row's data register
   holds 32..39 (the stores), and bit 91 set.  Measured on the corpus
   words (LDG.E.U8 R9 ... 0x0c at bit 32, STG.E.U8 ... 0x0a at bit 64) and
   read back by nvdisasm -b SM80.  objdump prints these words without the
   descriptor on sm_80..sm_89 ("[Rk.64+off]", as nvdisasm does): that
   text does not say which UR, so it is refused (cuda_hidden_desc), and
   the full spelling is accepted here.  */
static bool
cuda_put_memdesc (const struct cuda_insn_request *req,
		  const struct cuda_enc_insn *insn,
		  const struct cuda_enc_field *fields,
		  const struct cuda_enc_group *grp,
		  const struct cuda_operand *op,
		  uint64_t *lo, uint64_t *hi, uint64_t *mask_lo,
		  uint64_t *mask_hi)
{
  unsigned int i, urpos = 32;
  bool ra = false;
  unsigned int base, ureg;
  int wide;

  if (!cuda_ur_address (req, op, &base, &ureg, &wide))
    return false;
  if (op->imm < -(1LL << 23) || op->imm > (1LL << 23) - 1)
    {
      snprintf (enc_err, sizeof (enc_err),
		"memory offset 0x%llx for `%s' does not fit the signed 24-bit "
		"field", (unsigned long long) op->imm, req->mnemonic);
      enc_err_fatal = true;
      return false;
    }
  for (i = 0; i < grp->nf; i++)
    {
      const struct cuda_enc_field *f = &fields[insn->first_field + grp->fidx[i]];
      if (f->kind == K_GPR && f->lo == 24)
	ra = true;
    }
  for (i = 0; i < insn->nfields; i++)
    if (fields[insn->first_field + i].lo == 32
	&& fields[insn->first_field + i].kind == K_GPR)
      urpos = 64;
  if (!ra)
    return false;
  /* A row whose own fields hold bit 90 (the op field of ATOMG, 87..90)
     has the header's other layout: Ra_URc at 64..69 and the
     input_reg_sz_32_dist selector at bit 70 (ga10x_sass.h
     ATOMG_UNIFORM__RA32; sm_80 corpus bytes a8 79 0c 06 0f 10 00 00
     c8 e1 1e 08 ..., "ATOMG.E.ADD.STRONG.GPU PT, R12,
     desc[UR8][R6.64+0x10], R15").
     Bit 71 is not a field of the row and stays the corpus's.  */
  for (i = 0; i < insn->nfields; i++)
    {
      const struct cuda_enc_field *f = &fields[insn->first_field + i];

      if (f->kind != K_MEM && f->lo <= 90 && 90 < f->lo + f->width)
	{
	  if (urpos != 64)
	    return false;
	  put_bits (lo, hi, 24, 8, base);
	  put_bits (lo, hi, 64, 6, ureg);
	  put_bits (lo, hi, 70, 1, (uint64_t) wide);
	  put_bits (lo, hi, 40, 24, (uint64_t) op->imm);
	  put_bits (lo, hi, 91, 1, 1);
	  *mask_lo = (uint64_t) 0xffffff << 40;
	  *mask_hi = ((uint64_t) 1 << 27) | 0x7f;
	  return true;
	}
    }
  put_bits (lo, hi, 24, 8, base);
  /* At 64 the uniform register is six bits (Ra_URc, 64..69); bits 70
     and 71 are not the register's, and the corpus fills them (RED's
     uniform row has bit 71 set: "RED.E.ADD.64.STRONG.GPU
     desc[UR8][R6.64], R10" is 0x88 at 64..71 on sm_80, and with it
     clear the word decodes as another row, "[R6.64]").  */
  put_bits (lo, hi, urpos, urpos == 64 ? 6 : 8, ureg);
  put_bits (lo, hi, 40, 24, (uint64_t) op->imm);
  put_bits (lo, hi, 91, 1, 1);
  /* Bit 90 (input_reg_sz_32_dist) selects the layout: set for the
     descriptor, clear for the uniform window (705 of 705 corpus words,
     binutils c3a043dd2).  */
  put_bits (lo, hi, 90, 1, (uint64_t) wide);
  *mask_lo = (uint64_t) 0xffffff << 40;
  *mask_hi = (uint64_t) 3 << 26;
  /* sm_90: bit 76 equals bit 90 in every MEMDESC word whose row has no
     field there (LDG 0x981, ST 0x985, STG 0x986: 1789 samples/sm_90
     words, and the sm_86 words alike), and the Ampere default left it
     set under the uniform window: "STG.E [RZ.U32+UR4+0x2b0], R8" (380
     corpus words).  */
  if (req->mach == 90)
    {
      bool field76 = false;

      for (i = 0; i < insn->nfields; i++)
	{
	  const struct cuda_enc_field *f = &fields[insn->first_field + i];

	  if (f->lo <= 76 && 76 < f->lo + f->width)
	    field76 = true;
	}
      if (!field76)
	{
	  put_bits (lo, hi, 76, 1, (uint64_t) wide);
	  *mask_hi |= (uint64_t) 1 << 12;
	}
    }
  if (urpos == 32)
    *mask_lo |= (uint64_t) 0xff << 32;
  else
    *mask_hi |= 0x3f;
  return true;
}

/* "[Rk.64+off]" on a global-memory row of sm_80..sm_89: the word is the
   MEMDESC layout, whose uniform register neither objdump nor nvdisasm
   prints.  The text does not determine the word, so it is refused
   instead of silently encoding the 32-bit-address row.  */
static bool
cuda_hidden_desc (const struct cuda_insn_request *req,
		  const struct cuda_operand *op)
{
  const char *m = req->mnemonic;

  if (op->kind != CUDA_OP_MEM || op->width != 64
      || (op->flags & CUDA_OPF_UREG_INDEX)
      || req->mach < 80 || req->mach > 89)
    return false;
  /* ATOMG and LDGSTS spell the 64-bit address with bit 70, not with the
     descriptor (binutils aee78c21e).  */
  if (!(strncasecmp (m, "LDG", 3) == 0 || strncasecmp (m, "STG", 3) == 0
	|| strncasecmp (m, "RED", 3) == 0
	|| strncasecmp (m, "LD.", 3) == 0 || strncasecmp (m, "ST.", 3) == 0
	|| strcasecmp (m, "LD") == 0 || strcasecmp (m, "ST") == 0))
    return false;
  /* "LDG" is a prefix of LDGSTS, whose UR is the Ra_URc index at 64..69
     (ga10x_sass.h LDGSTS_RR32U), printed by nvdisasm when it is not URZ;
     "[R2.64]" is 0x0b900c7f_02006fae with URZ there.  */
  if (strncasecmp (m, "LDGSTS", 6) == 0)
    return false;
  snprintf (enc_err, sizeof (enc_err),
	    "`[R%u.64]' in `%s' on sm_%u is the descriptor form whose uniform "
	    "register is not printed; write desc[URn][R%u.64...] to say "
	    "which, refusing to guess", op->reg, m, req->mach, op->reg);
  enc_err_fatal = true;
  return true;
}

/* True for the rows whose address is indexed by a uniform register that
   the source names: the header's Ra_URc (bits 64..69).  The shared-memory
   rows (STS_UNIFORM, STL_UNIFORM) print it inside the brackets ("[R8+UR4]",
   "[UR4+0x8]"), and so does the uniform window of an LDGSTS ("[R0.U32+UR0+
   0x200]").  The global rows with a uniform address write the uniform
   register of their descriptor in cuda_put_memdesc, and the LDS/LDL rows
   write it in cuda_put_ur_address; those never come here.  */
static bool
cuda_row_has_ur_index (const struct cuda_enc_insn *insn)
{
  if (insn->name == NULL)
    return false;
  return strncmp (insn->name, "LDGSTS", 6) == 0
	 || strncmp (insn->name, "STS_UNIFORM", 11) == 0
	 || strncmp (insn->name, "STL_UNIFORM", 11) == 0;
}

/* True for the shared-memory rows whose address is indexed by the
   uniform register of the uniform window (the header's Ra_URc, the bits
   69..64): STS_UNIFORM and STL_UNIFORM.  The uniform window is a kind of
   address of its own, and NVIDIA prints the plain name for it ("STS
   [UR4], R5"), the same name the plain window prints ("STS [R5], R4"):
   the two rows of the header fit one printed form, and the assembler
   cannot tell them apart.  The lossless text names the kind ("STS.
   UNIFORM"), so the corpus knows the uniform row in that printed form
   only, and a source in any other spelling is not encoded by it: the
   facts that would fill the bits the printed form does not name (the
   size and the stride) are not there, and the row's defaults are the
   ones of another architecture.  */
static bool
cuda_row_has_smem_ur_index (const struct cuda_enc_insn *insn)
{
  if (insn->name == NULL)
    return false;
  return strncmp (insn->name, "STS_UNIFORM", 11) == 0
	 || strncmp (insn->name, "STL_UNIFORM", 11) == 0;
}

/* The uniform register of an address that is indexed by a uniform
   register: the header's Ra_URc (bits 64..69).  The encoder's row does
   not carry the field, so the bits are written here, from the source:
   the printed form names the register ("[R8+UR4]", "[UR4+0x8]",
   "[R0.U32+UR0+0x200]") and the printer writes it inside the brackets
   (opcodes/cuda-dis.c).  The uniform register of a text that leaves it
   out is URZ (63): the printer leaves a URZ out (the same file).

   The row's own fields take the address register and the offset; the
   uniform register is at 64..69 in every row that has one (the header
   names the field Ra_URc_HI there).

   The width of the address of an LDGSTS is the header's
   input_reg_sz_32_dist (bit 70): the printer writes ".U32" when it is
   clear and the 64-bit descriptor when it is set.  A source that names
   ".U32" says the bit is clear; any other spelling is refused, because
   the row does not carry the field and the corpus proves only the
   uniform window for this printed form.  */
static bool
cuda_put_ur_index (const struct cuda_insn_request *req,
		   const struct cuda_enc_insn *insn,
		   const struct cuda_enc_field *fields,
		   const struct cuda_enc_group *grp,
		   const struct cuda_operand *op,
		   uint64_t *lo, uint64_t *hi, uint64_t *mask_lo,
		   uint64_t *mask_hi)
{
  unsigned int i;
  unsigned int base, ureg;
  bool has_base = false;
  bool ldgsts = strncmp (insn->name, "LDGSTS", 6) == 0;

  /* The bits this function fills itself: the corpus facts must not fill
     them again.  */
  *mask_lo = 0;
  *mask_hi = 0;
  if (op->kind != CUDA_OP_MEM)
    return false;
  if (op->flags & CUDA_OPF_UREG_INDEX)
    {
      /* "[Rk+URn+off]": the address register and the uniform index.  */
      if (op->reg == ~0U)
	return false;
      base = op->reg;
      ureg = op->ureg;
    }
  else if (op->flags & CUDA_OPF_UNIFORM)
    {
      /* "[URn+off]": the address register is RZ, which the printer
	 leaves out when a uniform register is there.  */
      base = 0xff;
      ureg = op->reg;
    }
  else
    return false;
  if (ureg > 63)
    return false;
  if (ldgsts && !(op->flags & CUDA_OPF_U32))
    {
      snprintf (enc_err, sizeof (enc_err),
		"the width of the address of `%s' on sm_%u is not modelled: "
		"write the uniform window as `[Rk.U32+URn+off]'", req->mnemonic,
		req->mach);
      enc_err_fatal = true;
      return false;
    }
  for (i = 0; i < grp->nf; i++)
    {
      const struct cuda_enc_field *f
	= &fields[insn->first_field + grp->fidx[i]];

      if (f->kind == K_GPR)
	{
	  put_bits (lo, hi, f->lo, f->width, base);
	  has_base = true;
	}
      else if (f->kind == K_MEM || f->kind == K_IMM)
	put_bits (lo, hi, f->lo, f->width, (uint64_t) op->imm);
      else
	return false;
    }
  if (!has_base)
    return false;
  put_bits (lo, hi, 64, 6, ureg);
  /* The bits of the uniform register are the source's, not the
     corpus's: they are kept out of the facts that fill the rest.  */
  *mask_hi |= (uint64_t) 0x3f;
  if (ldgsts)
    {
      /* Bit 70 (the input_reg_sz_32_dist) is clear in the uniform
	 window; the source says so with the ".U32" of the address.  */
      put_bits (lo, hi, 70, 1, 0);
      *mask_hi |= (uint64_t) 1 << 6;
    }
  return true;
}

/* The address of an LDGSTS is a descriptor: "desc[URn][Rk.64+off]".
   The uniform register of the address is the header's Ra_URc (bits
   64..69) and the width of the address is the header's
   input_reg_sz_32_dist (bit 70): the descriptor names a 64-bit address
   and the bit is set, while the uniform window of the same instruction
   ("[Rk.U32+URn+off]", cuda_put_ur_index) has it clear.  The row's own
   fields take the base register (Ra_LO, 24..31) and the offset
   (Ra_offset_LO, 32..43); the row has no field for the uniform
   register, so those bits are written here.

   The uniform register and the width are the SOURCE's, not the
   corpus's: the corpus words of the printed form hold the uniform
   register of the corpus word (UR63 in the word below) and its width,
   so the mask this function returns keeps those bits out of the fill
   of the corpus facts and a source that names another uniform register
   is encoded with that one.

   The word this is measured on is the sm_90 corpus word
   0xa1e4000b900c7f_02006fae, printed as "@P6 LDGSTS.128 [R0],
   desc[UR63][R2.64]" (nvbinutils/sass-gen/enc/sm_90_printed.json).  */
static bool
cuda_put_ldgsts_desc (const struct cuda_insn_request *req,
		      const struct cuda_enc_insn *insn,
		      const struct cuda_enc_field *fields,
		      const struct cuda_enc_group *grp,
		      const struct cuda_operand *op,
		      uint64_t *lo, uint64_t *hi, uint64_t *mask_lo,
		      uint64_t *mask_hi)
{
  unsigned int i;
  const struct cuda_enc_field *freg = NULL, *foff = NULL;
  uint64_t wide;

  if (op->kind != CUDA_OP_DESC)
    return false;
  if (op->reg == ~0U || op->ureg > 63)
    return false;
  if (op->flags & (CUDA_OPF_U32 | CUDA_OPF_UREG_INDEX))
    return false;
  /* The width of the address is the source's: a descriptor names a
     64-bit address (the source says so with the ".64" of the address),
     and the uniform window of the same instruction names a 32-bit one
     ("[Rk.U32+URn+off]").  */
  if (op->width == 64 || op->width == 0)
    wide = 1;
  else if (op->width == 32)
    wide = 0;
  else
    {
      snprintf (enc_err, sizeof (enc_err),
		"the width of the address of the descriptor of `%s' on sm_%u is "
		"not modelled: a descriptor names a 64-bit address, so write "
		"desc[URn][Rk.64]", req->mnemonic, req->mach);
      enc_err_fatal = true;
      return false;
    }
  /* The group of the descriptor is the one whose register is the base
     register of the address (Ra_LO, 24..31); the other group of the row
     holds the shared destination (Rd_LO, 16..23).  */
  for (i = 0; i < grp->nf; i++)
    {
      const struct cuda_enc_field *f
	= &fields[insn->first_field + grp->fidx[i]];

      if (f->kind == K_GPR && f->lo == 24)
	freg = f;
      else if (f->kind == K_MEM)
	foff = f;
    }
  if (freg == NULL || foff == NULL)
    return false;
  if (op->imm < -(1LL << (foff->width - 1))
      || op->imm > (1LL << (foff->width - 1)) - 1)
    {
      snprintf (enc_err, sizeof (enc_err),
		"memory offset 0x%llx for `%s' does not fit the signed %d-bit "
		"field", (unsigned long long) op->imm, req->mnemonic,
		foff->width);
      enc_err_fatal = true;
      return false;
    }
  put_bits (lo, hi, freg->lo, freg->width, op->reg);
  put_bits (lo, hi, foff->lo, foff->width, (uint64_t) op->imm);
  put_bits (lo, hi, 64, 6, op->ureg);
  put_bits (lo, hi, 70, 1, wide);
  /* The bits of the uniform register and of the width are the source's,
     so the corpus facts must not fill them.  */
  *mask_lo = 0;
  *mask_hi = (uint64_t) 0x3f | ((uint64_t) 1 << 6);
  return true;
}

static bool
cuda_put_ur_address (const struct cuda_insn_request *req,
		     const struct cuda_enc_insn *insn,
		     const struct cuda_enc_field *fields,
		     const struct cuda_enc_group *grp,
		     const struct cuda_operand *op,
		     uint64_t *lo, uint64_t *hi, uint64_t *mask_lo,
		     uint64_t *mask_hi)
{
  unsigned int i;
  bool ra = false;
  bool is_desc = op->kind == CUDA_OP_DESC;
  const char *m = insn->mnemonic;

  if (cuda_ur_global_row (insn) && req->mach >= 75 && req->mach <= 90)
    return cuda_put_memdesc (req, insn, fields, grp, op, lo, hi, mask_lo,
			     mask_hi);
  if (req->mach < 80 || req->mach > 90)
    return false;
  /* LDL is printed desc[URn][R1.64+off] by objdump and [R1+URn+off] by
     nvdisasm; LDS is [Rk+URn+off] in both.  LD with bit 91 set is
     [Rk.U32+URn+off] in nvdisasm and our decoder does not print its UR
     yet, so it is not accepted (verified with nvdisasm -b SM80).  */
  if (is_desc
      ? strcasecmp (m, "LDL") != 0
      : !(strcasecmp (m, "LDS") == 0 || strcasecmp (m, "LDL") == 0))
    return false;
  if (op->kind == CUDA_OP_MEM && (op->flags & CUDA_OPF_UNIFORM)
      && !(op->flags & CUDA_OPF_UREG_INDEX) && op->reg != ~0U)
    {
      /* [URn+off]: the base register is RZ, which the printer leaves out
	 when the uniform register is there (binutils aee78c21e).  */
      struct cuda_operand o2 = *op;

      o2.ureg = op->reg;
      o2.reg = 0xff;
      o2.flags = (op->flags & ~CUDA_OPF_UNIFORM) | CUDA_OPF_UREG_INDEX;
      return cuda_put_ur_address (req, insn, fields, grp, &o2, lo, hi,
				  mask_lo, mask_hi);
    }
  if (op->reg == ~0U || op->ureg > 63)
    return false;
  if (op->width != 0 && op->width != 64)
    return false;
  if (!is_desc && op->width != 0)
    return false;
  if (op->imm < -(1LL << 23) || op->imm > (1LL << 23) - 1)
    {
      snprintf (enc_err, sizeof (enc_err),
		"memory offset 0x%llx for `%s' does not fit the signed 24-bit "
		"field", (unsigned long long) op->imm, req->mnemonic);
      enc_err_fatal = true;
      return false;
    }
  for (i = 0; i < grp->nf; i++)
    {
      const struct cuda_enc_field *f = &fields[insn->first_field + grp->fidx[i]];
      if ((f->kind == K_GPR) && f->lo == 24)
	ra = true;
    }
  if (!ra)
    return false;
  put_bits (lo, hi, 24, 8, op->reg);
  put_bits (lo, hi, 32, 8, op->ureg);
  put_bits (lo, hi, 40, 24, (uint64_t) op->imm);
  /* Bit 91 selects the uniform-address layout: NVIDIA's disassembler
     prints the UR exactly when it is set (LD 16088, LDL 10708, LDS 2168
     words, no exception; binutils b183beebf).  */
  put_bits (lo, hi, 91, 1, 1);
  *mask_lo = ~(uint64_t) 0 << 32;
  *mask_hi = (uint64_t) 1 << 27;
  return true;
}

/* True when the dotted mnemonic M has the suffix token TOK.  */
static bool
cuda_has_token (const char *m, const char *tok)
{
  size_t n = strlen (tok);
  const char *p = m;

  while ((p = strchr (p, '.')) != NULL)
    {
      p++;
      if (strncasecmp (p, tok, n) == 0 && (p[n] == '.' || p[n] == '\0'))
	return true;
    }
  return false;
}

static bool
mnemonic_is_setp (const char *m)
{
  return (strncasecmp (m, "ISETP", 5) == 0 || strncasecmp (m, "UISETP", 6) == 0
	  || strncasecmp (m, "FSETP", 5) == 0 || strncasecmp (m, "HSETP", 5) == 0);
}

/* The maximum number of dotted parts of a mnemonic, and the maximum length
   of the printed form the tables are keyed by.  */
#define CUDA_MAX_TOKEN 8
#define CUDA_MAX_FORM 96

/* Copy SRC to DST in upper case.  The printed form of an instruction is
   the mnemonic the disassembler prints, and the tables are keyed by it.  */
static void
cuda_upper (char *dst, size_t size, const char *src)
{
  size_t i;

  for (i = 0; i + 1 < size && src[i] != '\0'; i++)
    dst[i] = (char) toupper ((unsigned char) src[i]);
  dst[i] = '\0';
}

/* Split the mnemonic of the request on '.' into its dotted parts.  The
   parts are copied into BUF and TOKENS points at them.  Returns the number
   of parts, or zero if there are more than MAXTOK of them.  */
static unsigned int
cuda_split_mnemonic (const char *mnemonic, char *buf, size_t buf_size,
		     char *tokens[], unsigned int maxtok)
{
  size_t len = strlen (mnemonic);
  char *p;
  unsigned int n = 0;

  if (len + 1 > buf_size)
    return 0;
  memcpy (buf, mnemonic, len + 1);
  for (p = buf; ; )
    {
      char *dot = strchr (p, '.');

      if (n >= maxtok)
	return 0;
      tokens[n++] = p;
      if (dot == NULL)
	break;
      *dot = '\0';
      p = dot + 1;
    }
  return n;
}

/* Does the row's mnemonic name the leading parts of the source mnemonic?
   If it does, return the first suffix token; otherwise return NULL.  A row
   whose mnemonic has dots of its own ("ATOM.CAS") matches the same number
   of leading parts.  */
static char **
cuda_suffix_tokens (const char *row_mnemonic, char *tokens[], unsigned int ntok)
{
  const char *p = row_mnemonic;
  unsigned int i = 0;

  while (i < ntok)
    {
      size_t len = strcspn (p, ".");

      if (strlen (tokens[i]) != len || strncasecmp (tokens[i], p, len) != 0)
	return NULL;
      p += len;
      if (*p == '\0')
	return tokens + i + 1;
      p++;
      i++;
    }
  return NULL;
}

/* What the corpus says about the printed form of this row, if it says
   anything at all.  */
static const struct cuda_enc_form *
cuda_find_form (const struct cuda_enc_insn *insn, const char *form,
		 unsigned int mach)
{
  unsigned int i;
  const struct cuda_enc_form *fam = NULL;

  for (i = 0; i < insn->nforms; i++)
    {
      const struct cuda_enc_form *f = &cuda_enc_forms[insn->first_form + i];

      if (strcmp (f->form, form) != 0)
	continue;
      if (f->mach == mach)
	return f;		/* the facts of this architecture */
      if (f->mach == 0 && fam == NULL)
	fam = f;		/* the facts of the family */
    }
  return fam;
}

/* The forms of a row that are the evidence of one architecture: the
   facts of the architecture itself, or the facts of the family when the
   architecture has none of its own.  The facts of another architecture
   are not evidence here: a form means different bits on two
   architectures, and the bits that vary on one of them may be pinned on
   the other.  RV_LO and RV_HI get the modifier bits that differ
   between the instances of those forms.  Returns how many forms are the
   evidence.  */
static unsigned int
cuda_forms_here (const struct cuda_enc_insn *insn, unsigned int mach,
		 uint64_t *rv_lo, uint64_t *rv_hi)
{
  unsigned int i, n = 0;
  uint64_t l = 0, h = 0;
  bool own = false;

  for (i = 0; i < insn->nforms; i++)
    if (cuda_enc_forms[insn->first_form + i].mach == mach)
      own = true;
  for (i = 0; i < insn->nforms; i++)
    {
      const struct cuda_enc_form *cf = &cuda_enc_forms[insn->first_form + i];

      if (cf->mach != mach && !(cf->mach == 0 && !own))
	continue;
      n++;
      l |= cf->modvar_lo;
      h |= cf->modvar_hi;
    }
  *rv_lo = l;
  *rv_hi = h;
  return n;
}

/* True when the corpus has this row in this printed form.  */
static bool
cuda_form_known (const struct cuda_enc_insn *insn, const char *form,
		 unsigned int mach)
{
  return cuda_find_form (insn, form, mach) != NULL;
}

/* A suffix the suffix table does not know is still a printed form the
   corpus may know for this row: the form's facts then pin every modifier
   bit (and refuse one that varies between its instances), so the
   spelling needs no table entry of its own.  SUF is reset to "no
   suffixes"; the form facts do the work.  */
static bool
cuda_form_suffixes (const struct cuda_enc_insn *insn, const char *formkey,
		    struct cuda_suffixes *suf, unsigned int mach)
{
  if (!cuda_form_known (insn, formkey, mach))
    return false;
  memset (suf, 0, sizeof *suf);
  return true;
}

/* The names of the modifier fields whose bits are in VAR: "name@bit,..."
   for every modifier field of the row that the bits touch.  A refusal
   has to name the bits it cannot model, and the row's modifier list
   names more than the bits that actually differ between the instances
   of a printed form.  Returns false when no field of the row covers the
   bits (the bits are then not modifier bits at all).  */
static bool
cuda_varying_mods (const struct cuda_enc_insn *insn,
		   const struct cuda_enc_field *fields,
		   uint64_t var_lo, uint64_t var_hi,
		   char *buf, size_t size)
{
  size_t used = 0;
  unsigned int i;

  buf[0] = '\0';
  for (i = 0; i < insn->nfields; i++)
    {
      const struct cuda_enc_field *f = &fields[insn->first_field + i];
      uint64_t m_lo = 0, m_hi = 0;
      unsigned int w;

      if (f->kind != K_MODIFIER || f->name == NULL)
	continue;
      if (f->lo < 64)
	{
	  w = f->width < 64 - f->lo ? f->width : 64 - f->lo;
	  m_lo = (w >= 64 ? ~(uint64_t) 0 : (((uint64_t) 1 << w) - 1)) << f->lo;
	  if (f->width > w)
	    m_hi = (f->width - w >= 64 ? ~(uint64_t) 0
				      : (((uint64_t) 1 << (f->width - w)) - 1));
	}
      else
	{
	  w = f->width >= 64 ? 64 : f->width;
	  m_hi = (w >= 64 ? ~(uint64_t) 0
			  : (((uint64_t) 1 << w) - 1) << (f->lo - 64));
	}
      if (((var_lo & m_lo) | (var_hi & m_hi)) == 0)
	continue;
      if (used != 0 && used + 1 < size)
	buf[used++] = ',';
      if (used < size)
	used += (size_t) snprintf (buf + used, size - used, "%s@%d",
				   f->name, f->lo);
      if (used >= size)
	used = size - 1;
    }
  return buf[0] != '\0';
}

/* The bits of VAR as a list of ranges: "79", "64..79, 90".  A refusal
   has to name the bits it does not determine, and the bits a printed
   form does not carry are not always the modifier bits of the row: the
   barrier name of an R2B, for instance, is no field of the row at all.
   */

static void
cuda_bit_ranges (uint64_t var_lo, uint64_t var_hi, char *buf, size_t size)
{
  size_t used = 0;
  unsigned int b, first = 0;
  bool open = false;

  buf[0] = '\0';
  for (b = 0; b <= 128; b++)
    {
      bool set = b < 128 && (b < 64 ? ((var_lo >> b) & 1)
				    : ((var_hi >> (b - 64)) & 1));

      if (set && !open)
	{
	  first = b;
	  open = true;
	}
      else if (!set && open)
	{
	  open = false;
	  if (used + 1 < size)
	    used += (size_t) snprintf (buf + used, size - used, "%s%u",
				       used ? "," : "", first);
	  if (b - 1 > first && used + 1 < size)
	    used += (size_t) snprintf (buf + used, size - used, "..%u", b - 1);
	  if (used >= size)
	    used = size - 1;
	}
    }
}

/* What a refusal names: the modifier fields of the row the bits touch,
   or the bits themselves when no field of the row covers them.  */

static void
cuda_undetermined (const struct cuda_enc_insn *insn,
		   const struct cuda_enc_field *fields,
		   uint64_t var_lo, uint64_t var_hi,
		   char *buf, size_t size)
{
  char mods[128];

  if (cuda_varying_mods (insn, fields, var_lo, var_hi, mods, sizeof mods))
    snprintf (buf, size, "modifier '%s'", mods);
  else
    {
      char bits[128];

      cuda_bit_ranges (var_lo, var_hi, bits, sizeof bits);
      snprintf (buf, size, "bits %s", bits);
    }
}

/* The value of a field of the instruction word, as the corpus has it:
   the bits LO..LO+WIDTH-1 of the word (LO, HI).  */
static uint64_t
cuda_word_field (unsigned int lo, unsigned int width, uint64_t w_lo,
		 uint64_t w_hi)
{
  uint64_t v = 0;
  unsigned int b;

  for (b = 0; b < width; b++)
    {
      unsigned int pos = lo + b;
      uint64_t bit = (pos < 64 ? (w_lo >> pos) : (w_hi >> (pos - 64))) & 1;

      v |= bit << b;
    }
  return v;
}

/* The two values the corpus words of one printed text hold in the bits
   that differ: the value the form's facts record, and that value with
   the difference applied.  "0x5 and 0x6 (bits 87..89)".  A refusal has
   to name the words that differ, not only the bits: the reader has to
   see which values of the field the corpus holds (the reduction
   operations of RED.E.SM, 5 and 6, are one text on sm_70).  */

static void
cuda_hidden_values (const struct cuda_enc_insn *insn,
		    const struct cuda_enc_field *fields,
		    uint64_t var_lo, uint64_t var_hi,
		    uint64_t value_lo, uint64_t value_hi,
		    char *buf, size_t size)
{
  unsigned int i;

  buf[0] = '\0';
  for (i = 0; i < insn->nfields; i++)
    {
      const struct cuda_enc_field *f = &fields[insn->first_field + i];
      uint64_t v, w;
      char bits[64];

      if (f->kind != K_MODIFIER || f->name == NULL)
	continue;
      {
	uint64_t m_lo = 0, m_hi = 0;
	unsigned int b;

	for (b = 0; b < f->width; b++)
	  {
	    unsigned int pos = f->lo + b;

	    if (pos < 64)
	      m_lo |= (uint64_t) 1 << pos;
	    else
	      m_hi |= (uint64_t) 1 << (pos - 64);
	  }
	if (((var_lo & m_lo) | (var_hi & m_hi)) == 0)
	  continue;
      }
      v = cuda_word_field (f->lo, f->width, value_lo, value_hi);
      w = cuda_word_field (f->lo, f->width, value_lo ^ var_lo,
			   value_hi ^ var_hi);
      cuda_bit_ranges (f->lo < 64
		       ? (((uint64_t) 1 << f->width) - 1) << f->lo : 0,
		       f->lo < 64
		       ? 0
		       : (((uint64_t) 1 << f->width) - 1) << (f->lo - 64),
		       bits, sizeof bits);
      snprintf (buf, size, "0x%llx and 0x%llx (bits %s)",
		(unsigned long long) v, (unsigned long long) w, bits);
      return;
    }
  snprintf (buf, size, "two values");
}

/* A uniform global row whose source does not name the uniform register:
   the corpus may still say which register the printed form uses.  It
   does when every corpus word of the form agrees on every bit the row
   fills (the form's VARIANTS is 1): the printed form then determines
   them all, and the form's facts fill them.  A form the corpus does not
   know, or one whose words disagree on one of them, leaves the register
   unknown: the row is not this source's row.  */
static bool
cuda_form_uniform_known (const struct cuda_enc_insn *insn, const char *formkey,
			  unsigned int mach)
{
  const struct cuda_enc_form *f = cuda_find_form (insn, formkey, mach);

  return f != NULL && f->variants == 1;
}

/* The modifier fields of a row: the fields a modifier suffix could name.
   The encoding header of the family names them (the cache op, the size,
   the memory semantics, ...), so a suffix that names none of them is
   not one the encoder can model, and the refusal says so.  */
static void
cuda_modifier_fields (const struct cuda_enc_insn *insn,
		       const struct cuda_enc_field *fields,
		       char *buf, size_t size)
{
  size_t n = 0;
  unsigned int i;

  buf[0] = '\0';
  for (i = 0; i < insn->nfields; i++)
    {
      const struct cuda_enc_field *f = &fields[insn->first_field + i];

      if (f->kind != K_MODIFIER || f->name == NULL)
	continue;
      n += (size_t) snprintf (buf + n, size - n, "%s%s@%u",
			      n ? ", " : "", f->name, f->lo);
      if (n >= size)
	return;
    }
}

/* Parse the modifier suffixes of a mnemonic.  INSN is the row the
   suffixes belong to (its mnemonic is the part of the source mnemonic
   before them); TOKENS[0..NTOK-1] are the suffixes themselves.  Returns
   false when a suffix is not one the encoder can model, so the caller
   can fail closed instead of dropping it.  */
static bool
parse_suffixes (const struct cuda_enc_insn *insn,
		const struct cuda_enc_field *fields,
		const char *family,
		char *tokens[], unsigned int ntok,
		struct cuda_suffixes *out, const char **err)
{
  const char *prefix = insn->mnemonic;
  /* The front end lower-cases the mnemonic, so every classifier here has
     to be case-insensitive.  */
  bool atom = (strncasecmp (prefix, "atom", 4) == 0
	       || strncasecmp (prefix, "red", 3) == 0)
	      && strstr (prefix, ".cas") == NULL;
  bool setp = mnemonic_is_setp (prefix);
  bool imad = (strncasecmp (prefix, "imad", 4) == 0);
  unsigned int t;

  out->n = 0;
  out->strong_gpu = false;
  out->strong_scope = -1;
  out->syncall = false;

  for (t = 0; t < ntok; t++)
    {
      const char *token = tokens[t];
      unsigned int i;

      /* BAR.SYNCALL is the warp-wide barrier: NVIDIA prints it without
	 operands, because the barrier id and the count are both zero.  */
      if (strcasecmp (token, "SYNCALL") == 0)
	{
	  if (strcasecmp (prefix, "bar") != 0)
	    {
	      *err = "the .SYNCALL suffix belongs to BAR only";
	      return false;
	    }
	  out->syncall = true;
	  continue;
	}

      /* The kind of a branch (the cond field of the encoding, bits
	 33:32) is read from the mnemonic itself, in cuda_encode_insn: the
	 ".U", ".DIV" and ".CONV" of a BRA are not modifier suffixes of a
	 field but the value of that field.  They are not suffixes of this
	 row, so they are not looked up in the suffix table.  */
      if ((strcasecmp (prefix, "bra") == 0
	   || strcasecmp (prefix, "jmp") == 0)
	  && (strcasecmp (token, "U") == 0
	      || strcasecmp (token, "DIV") == 0
	      || strcasecmp (token, "CONV") == 0))
	continue;

      /* Variant spellings the printer takes from a header field or an
	 opcode, not from a modifier the suffix table names.  The bits are
	 written in encode_one from the mnemonic, and the row is the opcode
	 the spelling names.  */
      if (strcasecmp (prefix, "call") == 0 && strcasecmp (token, "ABS") == 0)
	continue;
      if (strcasecmp (prefix, "rpcmov") == 0 && strcasecmp (token, "32") == 0)
	continue;
      if (strcasecmp (prefix, "bar") == 0 && strcasecmp (token, "SCAN") == 0)
	continue;
      if (strcasecmp (prefix, "cctll") == 0 && strcasecmp (token, "IV") == 0)
	continue;
      if (strcasecmp (prefix, "cctl") == 0)
	{
	  unsigned int k;
	  bool ivall = false;

	  for (k = 0; k < ntok; k++)
	    if (strcasecmp (tokens[k], "IVALL") == 0)
	      ivall = true;
	  /* Only CCTL.C.IVALL / CCTL.I.IVALL.  Plain CCTL.IVALL stays a
	     form the corpus already names; swallowing IVALL there would
	     encode it as a different cache.  */
	  if (ivall
	      && (strcasecmp (token, "C") == 0 || strcasecmp (token, "I") == 0))
	    continue;
	  if (ivall && strcasecmp (token, "IVALL") == 0)
	    {
	      unsigned int j;
	      bool cache = false;

	      for (j = 0; j < ntok; j++)
		if (strcasecmp (tokens[j], "C") == 0
		    || strcasecmp (tokens[j], "I") == 0)
		  cache = true;
	      if (cache)
		continue;
	    }
	}

      /* IMAD.MOV/.SHL/.IADD are operand-value aliases: the operands
	 already carry RZ / the constant, so nothing is written here.  */
      if (imad
	  && (strcasecmp (token, "MOV") == 0 || strcasecmp (token, "SHL") == 0
	      || strcasecmp (token, "IADD") == 0))
	continue;
      if (strcasecmp (token, "STRONG") == 0)
	{
	  if (t + 1 >= ntok)
	    {
	      *err = "unrecognised .STRONG scope";
	      return false;
	    }
	  if (strcasecmp (tokens[t + 1], "GPU") == 0)
	    {
	      out->item[out->n].field = "sem";
	      out->item[out->n].value = 1;
	      out->n++;
	      out->strong_gpu = true;
	      out->strong_scope = 2;
	      t++;
	      continue;
	    }
	  if (strcasecmp (tokens[t + 1], "SYS") == 0)
	    {
	      out->item[out->n].field = "sem";
	      out->item[out->n].value = 2;
	      out->n++;
	      out->strong_scope = 3;
	      t++;
	      continue;
	    }
	  /* .STRONG.CTA and .STRONG.SM exist on sm_70..sm_75 only (the
	     sco field of gv10x/tu10x); apply_suffixes refuses them on a
	     later architecture.  */
	  if (strcasecmp (tokens[t + 1], "CTA") == 0
	      || strcasecmp (tokens[t + 1], "SM") == 0)
	    {
	      out->item[out->n].field = "sem";
	      out->item[out->n].value = 2;
	      out->n++;
	      out->strong_scope = toupper ((unsigned char) tokens[t + 1][0])
				  == 'C' ? 0 : 1;
	      t++;
	      continue;
	    }
	  *err = "unrecognised .STRONG scope";
	  return false;
	}
      /* The atomic operation is the only suffix of an ATOM or RED that
	 names an operation; every other suffix (the cache and scope
	 modifiers) is a modifier like any other and is looked up in the
	 general table below.  */
      if (atom)
	{
	  for (i = 0; cuda_atom_map[i].token != NULL; i++)
	    if (strcasecmp (token, cuda_atom_map[i].token) == 0)
	      break;
	  if (cuda_atom_map[i].token != NULL)
	    {
	      if (out->n >= CUDA_MAX_SUFFIX)
		{
		  *err = "too many modifier suffixes";
		  return false;
		}
	      out->item[out->n].field = "op";
	      out->item[out->n].value = cuda_atom_map[i].value;
	      out->n++;
	      continue;
	    }
	}
      /* The mode of a breakpoint (the header's cop_HI of the BPT row,
	 the bits 86..84): -M lossless writes it as a suffix of the name
	 ("BPT.PAUSE", "BPT.DRAIN", "BPT.PAUSE_QUIET"), so the source
	 names the value of the field.  The mode is a suffix of a BPT
	 only: the cop field of the other instructions holds the cache
	 operation (EF, EN, EL, LU, EU, NA) and not the mode of a
	 breakpoint.  */
      for (i = 0; cuda_bpt_mode_map[i].token != NULL; i++)
	if (strcasecmp (token, cuda_bpt_mode_map[i].token) == 0)
	  break;
      if (cuda_bpt_mode_map[i].token != NULL)
	{
	  if (strncasecmp (prefix, "bpt", 3) != 0)
	    {
	      *err = "the mode of a breakpoint is a suffix of a BPT only";
	      return false;
	    }
	  if (out->n >= CUDA_MAX_SUFFIX)
	    {
	      *err = "too many modifier suffixes";
	      return false;
	    }
	  out->item[out->n].field = "cop";
	  out->item[out->n].value = cuda_bpt_mode_map[i].value;
	  out->n++;
	  continue;
	}
      for (i = 0; cuda_suffix_map[i].token != NULL; i++)
	if (strcasecmp (token, cuda_suffix_map[i].token) == 0)
	  break;
      if (cuda_suffix_map[i].token == NULL)
	{
	  static char msg[320];
	  char mods[192];

	  cuda_modifier_fields (insn, fields, mods, sizeof mods);
	  snprintf (msg, sizeof msg,
		    "the encoding header of the %s family names no modifier "
		    "`%s' for the row `%s' (%s)", family, token, insn->name,
		    mods[0] ? mods : "the row has no modifier field");
	  *err = msg;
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
  /* The printer spells IMAD's sz (73) only when it is zero, ".U32"
     (opcodes/cuda-dis.c): a text without it has sz 1.  Left to the
     corpus facts, a row whose IMAD form the corpus does not know took
     the majority 0 ("IMAD R19, R12, R5, 0x20", sm_88, assembled to the
     .U32 word).  */
  if (imad)
    {
      bool u32 = false;

      for (t = 0; t < out->n; t++)
	if (strcmp (out->item[t].field, "sz") == 0)
	  u32 = true;
      if (!u32 && out->n < CUDA_MAX_SUFFIX)
	{
	  out->item[out->n].field = "sz";
	  out->item[out->n].value = 1;
	  out->n++;
	}
    }
  return true;
}

/* Apply the suffix values to the fields of the chosen row.  A suffix whose
   field is absent means this row cannot express it: return false so the
   caller can try another row, and if none fits, fail closed naming the
   suffix.  */

static bool
apply_suffixes (unsigned int mach, const struct cuda_enc_field *fields,
		const struct cuda_enc_insn *insn,
		const struct cuda_suffixes *suf, uint64_t *lo, uint64_t *hi,
		uint64_t *mask_lo, uint64_t *mask_hi)
{
  unsigned int s, i;

  /* sm_70..sm_75 (gv10x, tu10x) spell a strong access as sem (80:79)
     = STRONG (2) and its scope in sco (78:77; CTA 0, SM 1, GPU 2, SYS 3),
     the decoder's reading (opcodes/cuda-dis.c); sm_80.. as sem = 1 with
     bit 77 for GPU, or sem = 2 for SYS, and has no CTA/SM scope.  */
  bool sco = suf->strong_scope >= 0 && mach >= 70 && mach <= 75;

  if (suf->strong_scope >= 0 && suf->strong_scope < 2 && !sco)
    return false;
  *mask_lo = 0;
  *mask_hi = 0;
  for (s = 0; s < suf->n; s++)
    {
      size_t len = strlen (suf->item[s].field);
      bool found = false;
      unsigned int value = suf->item[s].value;

      if (sco && strcmp (suf->item[s].field, "sem") == 0)
	value = 2;

      for (i = 0; i < insn->nfields; i++)
	{
	  const struct cuda_enc_field *f = &fields[insn->first_field + i];
	  unsigned int b;

	  if (f->kind != 8 || f->name == NULL)
	    continue;
	  if (strncmp (f->name, suf->item[s].field, len) != 0)
	    continue;
	  put_bits (lo, hi, f->lo, f->width, value);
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
  if (sco)
    {
      put_bits (lo, hi, 77, 2, (uint64_t) suf->strong_scope);
      *mask_hi |= (uint64_t) 3 << 13;
    }
  else if (suf->strong_gpu)
    {
      /* .STRONG.GPU selects the GPU scope with bit 77 of the instruction
	 (bit 13 of the high word); the disassembler prints .STRONG.SYS
	 when that bit is clear.  */
      put_bits (lo, hi, 77, 1, 1);
      *mask_hi |= (uint64_t) 1 << 13;
    }
  return true;
}

/* The bit that selects the uniform predicate file (the header's UP field
   at bit 67: TU10X_FIELD_BITS_1_67_67_UP_HI and
   GA10X_FIELD_BITS_1_67_67_UP_HI).  The printer prints the fifth
   operand of a PLOP3.LUT as a uniform predicate ("UP0") when the bit is
   set and as an ordinary one ("P0") when it is not (opcodes/cuda-dis.c),
   and the corpus agrees over every architecture: of the 309 PLOP3.LUT
   words of the sm_70..sm_90 corpus, every word that prints "UPn" has
   the bit set and every word that prints "Pn" has it clear.  The
   number of the predicate is in the Pr field (68..70) either way.  */
#define CUDA_UNIFORM_FILE_BIT 67

/* True when the group's predicate field is the one the printer prints as
   a uniform predicate when the uniform file bit is set: the fifth
   operand of a PLOP3.LUT ("PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x0").
   The number goes into the field as it does for an ordinary predicate;
   the bit says which file it is read from.  */
static bool
cuda_uniform_file_group (const struct cuda_enc_insn *insn,
			 const struct cuda_enc_group *grp,
			 const struct cuda_enc_field *fields)
{
  const struct cuda_enc_field *f;

  if (insn->name == NULL || strcmp (insn->name, "PLOP3_LUT_2OUT") != 0)
    return false;
  if (grp->nf != 1)
    return false;
  f = &fields[insn->first_field + grp->fidx[0]];
  return f->kind == K_PRED && f->name != NULL
	 && strcmp (f->name, "Pr_HI") == 0;
}

static bool
encode_one (const struct cuda_insn_request *req, const char *family,
	    const struct cuda_enc_field *fields,
	    const struct cuda_enc_group *groups,
	    const struct cuda_enc_insn *insn,
	    const struct cuda_suffixes *suf, const char *form, int cond,
	    uint64_t *out_lo,
	    uint64_t *out_hi, unsigned int *cost,
	    struct cuda_reloc_request *relout, unsigned int *nrelout)
{
  uint64_t lo, hi;
  unsigned int g, i, opidx = 0;
  /* The bits the constant-bank descriptors of the source occupy: the
     corpus facts about the other bits must not overwrite them.  */
  uint64_t cbank_lo = 0, cbank_hi = 0;
  /* The negation bit of the row (the "!" the printer writes in front of
     the predicate it spells out) and the corpus facts of the row for that
     value: the predicate the printer writes negated and the one it writes
     plain are different printed forms.  */
  int neg;
  const struct cuda_enc_default *d;
  bool wide = cuda_cbank_wide (insn);
  /* The reuse bits the `.reuse' suffixes of the source set (bits 64..127
     of the word, i.e. the high word).  */
  uint64_t reuse_hi = 0;
  /* The negation bits the source states ("-Rn"): the corpus does not
     fill them, the source does.  */
  uint64_t neg_lo = 0, neg_hi = 0;
  bool next_is_pred;
  /* The source spells a predicate of the uniform file ("UP0" as the fifth
     operand of a PLOP3.LUT): the bit that selects the file is filled
     from the source, after the corpus facts, which hold the value of
     the ordinary shape.  */
  bool uniform_file = false;
  /* The source leaves out the row's predicate pair, which the printer does
     when both are PT (CUDA_ENC_F_OMIT_PT_PAIR): the source has exactly two
     operands fewer than the row has groups.  A constant-bank source is
     not taken this way: its printer (opcodes/cuda-dis.c,
     cuda_print_const_form) leaves out the second predicate even when it
     is not PT, so the text would not say what the pair is.  */
  bool omit_pair = ((insn->flags & CUDA_ENC_F_OMIT_PT_PAIR) != 0
		    && !cuda_has_operand_kind (req, CUDA_OP_CBANK)
		    && req->nops + 2 == insn->nops);

  /* BAR.SYNCALL spells no operand, so every BAR row would take it; its
     mode and predicate are modifier bits the corpus facts of the form
     fill.  Only a row the corpus prints as this form is one.  */
  if (suf->syncall && !cuda_form_known (insn, form, req->mach))
    return false;

  *nrelout = 0;
  lo = insn->opcode & 0xfff;
  hi = 0;
  if (insn->match | insn->value)
    lo = (lo & ~insn->match) | insn->value;
  if (insn->match_hi | insn->value_hi)
    hi = (hi & ~insn->match_hi) | insn->value_hi;

  /* BRA.DIV/BRA.CONV print the uniform register of BRA_UNIFORM (URb,
     24..29, "~" is bit 30) before the target when those bits are not
     zero ("BRA.CONV ~URZ, 0xf70", opcodes/cuda-dis.c), so a source
     without it has them zero.  The row holds them as modifier fields;
     the source states them and the corpus facts do not fill them.  */
  if (cond >= 2 && strcmp (insn->name, "BRA") == 0)
    {
      const struct cuda_enc_field *fur = NULL, *finv = NULL;

      for (i = 0; i < insn->nfields; i++)
	{
	  const struct cuda_enc_field *f = &fields[insn->first_field + i];

	  if (f->kind != K_MODIFIER || f->name == NULL)
	    continue;
	  if (strcmp (f->name, "URb_LO") == 0 && f->lo == 24 && f->width == 6)
	    fur = f;
	  else if (strcmp (f->name, "URb_invert_LO") == 0 && f->lo == 30
		   && f->width == 1)
	    finv = f;
	}
      if (req->nops > 0 && req->ops[0].kind == CUDA_OP_UGPR)
	{
	  const struct cuda_operand *uop = &req->ops[0];

	  /* CUDA_OPF_ZERO says the operand is the zero register of its
	     file (RZ, URZ).  Only the Blackwell encoder acts on it; the
	     Volta+ encoders only look at the register number, so the
	     flag must not make them refuse the operand.  */
	  if (fur == NULL || finv == NULL
	      || (uop->flags & ~(CUDA_OPF_COMPLEMENT | CUDA_OPF_UNIFORM
				 | CUDA_OPF_ZERO)) != 0)
	    return false;
	  put_bits (&lo, &hi, 24, 6, uop->reg);
	  put_bits (&lo, &hi, 30, 1,
		    (uop->flags & CUDA_OPF_COMPLEMENT) ? 1 : 0);
	  opidx = 1;
	}
      else if (fur != NULL && finv != NULL)
	put_bits (&lo, &hi, 24, 7, 0);
      if (fur != NULL && finv != NULL)
	neg_lo |= (uint64_t) 0x7f << 24;
    }

  for (g = 0; g < insn->nops; g++)
    {
      const struct cuda_enc_group *grp = &groups[insn->first_group + g];
      const struct cuda_operand *op;

      /* The next source operand a group would take: a constant-bank
	 source that no group holds is skipped, as the loop below does.  */
      {
	unsigned int nx = opidx;

	while (nx < req->nops && req->ops[nx].kind == CUDA_OP_CBANK
	       && !cuda_group_takes_cbank (insn, grp))
	  nx++;
	next_is_pred = nx < req->nops
		       && (req->ops[nx].kind == CUDA_OP_PRED
			   || req->ops[nx].kind == CUDA_OP_UPRED);
      }
      if (grp->kind == K_PRED
	  && (omit_pair
	      || ((insn->flags & CUDA_ENC_F_OPTIONAL_PT) != 0
		  && !next_is_pred)))
	{
	  /* PT; a negation bit in the group is set: the predicate the
	     printer leaves out is "!PT" (the IADD3 carry-ins of a form that
	     is not .X: bits 80 and 90 set in every such corpus word).  */
	  for (i = 0; i < grp->nf; i++)
	    {
	      const struct cuda_enc_field *f
		= &fields[insn->first_field + grp->fidx[i]];
	      put_bits (&lo, &hi, f->lo, f->width,
			f->kind == K_NEGPRED ? 1 : 7);
	    }
	  continue;
	}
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
      /* A constant-bank operand is an address, not a register: it fills a
	 group only when the row keeps a register for it (the index
	 register of LDC); otherwise it only sets the descriptor bits.  */
      while (opidx < req->nops
	     && req->ops[opidx].kind == CUDA_OP_CBANK
	     && !cuda_group_takes_cbank (insn, grp))
	{
	  uint64_t m_lo, m_hi;

	  if (!cuda_put_cbank (req, &req->ops[opidx], wide, &lo, &hi,
			       &m_lo, &m_hi))
	    return false;
	  cbank_lo |= m_lo;
	  cbank_hi |= m_hi;
	  opidx++;
	}
      if (opidx >= req->nops)
	{
	  /* BAR.SYNCALL has no operands: the barrier id and the count are
	     both zero.  Its barrier mode is the SYNCALL keyword, which
	     NVIDIA's headers give the value 4
	     (GA10X_KEYWORD_BARSYNCALL_SYNCALL, and the same in the gv10x
	     and tu10x headers); it is the Pq field of the row at bits
	     77..79, so the word of the barrier carries bit 79.  */
	  if (suf->syncall)
	    {
	      for (i = 0; i < grp->nf; i++)
		{
		  const struct cuda_enc_field *f
		    = &fields[insn->first_field + grp->fidx[i]];
		  put_bits (&lo, &hi, f->lo, f->width,
			    f->kind == K_PRED ? CUDA_BAR_SYNCALL_MODE : 0);
		}
	      continue;
	    }
	  /* The barrier name the printer leaves out: the B2R.WARP and
	     B2R.RESULT forms of sm_90 print only the destination register
	     (opcodes/cuda-dis.c leaves the barname out when the mode
	     bits 79..78 are not zero), and the name is zero in every
	     corpus word of the two forms (28 and 24 words of
	     samples/sm_90).  */
	  if (grp->kind == K_BAR && req->mach == 90
	      && cuda_bar_is_name (insn, fields, grp))
	    {
	      for (i = 0; i < grp->nf; i++)
		{
		  const struct cuda_enc_field *f
		    = &fields[insn->first_field + grp->fidx[i]];
		  put_bits (&lo, &hi, f->lo, f->width, 0);
		}
	      continue;
	    }
	  /* An immediate the header's short encoder fixes to zero is left
	     out when it is zero (binutils bcad2a8ad): "BPT.DRAIN",
	     "BRX R2", the count of "BAR.SYNC R2".

	     Two more instructions print an immediate only when it is not
	     zero, so a text that leaves it out means zero:

	       "JMX Rn" (0x94c): the decode table marks the immediate
	       (sImm, bits 34..81) PART_OPTIONAL_ZERO, which the header
	       says of a field its short encoder fixes to 0; the printer
	       leaves such an immediate out exactly when it holds 0
	       (nvbinutils/tools/gen_sass_tables.py, SHORT_ZERO).  Every
	       word of the sm_90 corpus that prints "JMX R10" holds 0
	       there (6 words).

	       "WARPSYNC.ALL" (0x948): the mask of the instruction (bits
	       32..63) is printed only when it is not 0 (opcodes/cuda-dis.c
	       spells it out for the confirmed name WARPSYNC.ALL), and
	       every word of the sm_90 corpus that prints "WARPSYNC.ALL"
	       holds 0 there (6 words).  */
	  if (grp->kind == K_IMM
	      && (strncasecmp (req->mnemonic, "bpt", 3) == 0
		  || strncasecmp (req->mnemonic, "brx", 3) == 0
		  || strcasecmp (req->mnemonic, "jmx") == 0
		  || strcasecmp (req->mnemonic, "warpsync.all") == 0
		  || (strncasecmp (req->mnemonic, "bar", 3) == 0
		      /* The barrier id is always printed.  */
		      && !(fields[insn->first_field + grp->fidx[0]].name != NULL
			   && strncmp (fields[insn->first_field
					      + grp->fidx[0]].name,
				       "barname", 7) == 0))))
	    {
	      for (i = 0; i < grp->nf; i++)
		{
		  const struct cuda_enc_field *f
		    = &fields[insn->first_field + grp->fidx[i]];
		  put_bits (&lo, &hi, f->lo, f->width, 0);
		}
	      continue;
	    }
	  /* BRA/CALL and RET print no predicate; it is implicit PT.  Only
	     where the header's short encoder fixes it to PT, or where every
	     corpus word of this printed form holds one value there (the
	     non-.EX ISETP's Pr): elsewhere a predicate the text leaves out
	     is not known.  */
	  if (grp->kind == K_PRED && opidx == req->nops
	      && g == insn->nops - 1)
	    {
	      const struct cuda_enc_form *pf = cuda_find_form (insn, form, req->mach);
	      bool pinned = pf != NULL;

	      for (i = 0; i < grp->nf && pinned; i++)
		{
		  const struct cuda_enc_field *f
		    = &fields[insn->first_field + grp->fidx[i]];
		  unsigned int b;

		  for (b = f->lo; b < f->lo + f->width; b++)
		    if (!(((b < 64 ? pf->predfix_lo >> b
			    : pf->predfix_hi >> (b - 64)) & 1)))
		      pinned = false;
		}
	      if (!pinned && (insn->flags & CUDA_ENC_F_SHORT_PT_LAST) == 0)
		return false;
	      for (i = 0; i < grp->nf; i++)
		{
		  const struct cuda_enc_field *f
		    = &fields[insn->first_field + grp->fidx[i]];
		  uint64_t v;

		  if (pinned)
		    v = (f->lo < 64
			 ? (pf->predval_lo >> f->lo)
			   | (f->lo + f->width > 64
			      ? pf->predval_hi << (64 - f->lo) : 0)
			 : pf->predval_hi >> (f->lo - 64));
		  else
		    /* PT, not negated: the printer writes a "!PT" out.  */
		    v = f->kind == K_NEGPRED ? 0 : 7;
		  put_bits (&lo, &hi, f->lo, f->width, v);
		}
	      continue;
	    }
	  return false;
	}
      /* A LEA that is not .HI does not print its Rc: it is RZ
	 ("LEA R6, R6, 0x27f, 0x7" has 0xff at 64..71 in every corpus
	 word; "LEA.HI R3, R13, R8, RZ, 0x1b" prints it).  */
      /* LEA.HI .SX32 has no Rc either: the header's SX32 encoders take
	 none and the word has RZ there ("LEA.HI.X.SX32 R3, R0,
	 c[0x0][0x16c], 0x1, P0", binutils eff4a949b).  */
      if (grp->kind == K_GPR && grp->nf == 1
	  && strncasecmp (req->mnemonic, "lea", 3) == 0
	  && (!cuda_has_token (req->mnemonic, "HI")
	      || cuda_has_token (req->mnemonic, "SX32"))
	  && fields[insn->first_field + grp->fidx[0]].name != NULL
	  && strncmp (fields[insn->first_field + grp->fidx[0]].name, "Rc", 2) == 0)
	{
	  put_bits (&lo, &hi, fields[insn->first_field + grp->fidx[0]].lo,
		    8, 0xff);
	  continue;
	}
      op = &req->ops[opidx++];
      if (op->kind == CUDA_OP_CBANK)
	{
	  /* The group holds the register the address is indexed by; the
	     descriptor itself lives in the bits no field covers.  */
	  uint64_t m_lo, m_hi;

	  if (!cuda_put_cbank (req, op, wide, &lo, &hi, &m_lo, &m_hi))
	    return false;
	  cbank_lo |= m_lo;
	  cbank_hi |= m_hi;
	  for (i = 0; i < grp->nf; i++)
	    {
	      const struct cuda_enc_field *f
		= &fields[insn->first_field + grp->fidx[i]];
	      put_bits (&lo, &hi, f->lo, f->width,
			op->reg == ~0U ? 0xff : op->reg);
	    }
	  continue;
	}
      /* A branch target may be written as a symbol: the immediate field
	 then receives zero and the front end emits a CUDA relocation, the
	 same shape nvcc produces for a cross-function branch.  */
      if (grp->kind == K_MEM && cuda_hidden_desc (req, op))
	return false;
      /* [Rn.X4] is LDS only (bit 78; nvdisasm -b SM80 prints it for the
	 words that have it set).  A scaled address anywhere else is
	 refused.  */
      if (op->kind == CUDA_OP_MEM
	  && (op->flags & (CUDA_OPF_SCALE_X4 | CUDA_OPF_SCALE_X8
			   | CUDA_OPF_SCALE_X16)))
	{
	  if (strcasecmp (insn->mnemonic, "LDS") != 0
	      || req->mach < 75 || req->mach > 90)
	    return false;
	  put_bits (&lo, &hi, 78, 2,
		    (op->flags & CUDA_OPF_SCALE_X4) ? 1
		    : (op->flags & CUDA_OPF_SCALE_X8) ? 2 : 3);
	  cbank_hi |= (uint64_t) 3 << 14;
	}
      /* An address indexed by a uniform register ("[R8+UR4]",
	 "[UR4+0x8]", "[R0.U32+UR0+0x200]"): the row's uniform register
	 of the address (the header's Ra_URc, 64..69) is the source's,
	 and the row's own fields take the address register and the
	 offset.  */
      if (grp->kind == K_MEM && op->kind == CUDA_OP_MEM
	  && (op->flags & (CUDA_OPF_UREG_INDEX | CUDA_OPF_UNIFORM))
	  && cuda_row_has_ur_index (insn))
	{
	  uint64_t m_lo, m_hi;

	  if (!cuda_put_ur_index (req, insn, fields, grp, op, &lo, &hi,
				   &m_lo, &m_hi))
	    return false;
	  cbank_lo |= m_lo;
	  cbank_hi |= m_hi;
	  continue;
	}
      /* The address of an LDGSTS is a descriptor: "desc[URn][Rk.64]".
	 The row's own fields take the base register and the offset, the
	 uniform register of the address (the header's Ra_URc, 64..69) and
	 the width of the address (bit 70) are the source's.  */
      if (grp->kind == K_MEM && op->kind == CUDA_OP_DESC
	  && insn->name != NULL
	  && strncmp (insn->name, "LDGSTS", 6) == 0)
	{
	  uint64_t m_lo, m_hi;

	  if (!cuda_put_ldgsts_desc (req, insn, fields, grp, op, &lo, &hi,
				    &m_lo, &m_hi))
	    return false;
	  cbank_lo |= m_lo;
	  cbank_hi |= m_hi;
	  continue;
	}
      if (grp->kind == K_MEM
	  && (op->kind == CUDA_OP_DESC
	      || (op->kind == CUDA_OP_MEM
		  && (op->flags & (CUDA_OPF_UREG_INDEX | CUDA_OPF_UNIFORM)))))
	{
	  uint64_t m_lo, m_hi;

	  if (!cuda_put_ur_address (req, insn, fields, grp, op, &lo, &hi,
				    &m_lo, &m_hi))
	    return false;
	  cbank_lo |= m_lo;
	  cbank_hi |= m_hi;
	  continue;
	}
      /* A barrier name the printer writes as a number ("B2R R4, 0x0",
	 "R2B 0xf, RZ") is an ordinary immediate operand in the source,
	 and the row's field is that name.  Every Volta+ architecture
	 prints it that way (the corpus of sm_70..sm_90 shows the number
	 on every B2R and R2B), so the row's field takes it on every
	 architecture, not only on sm_90.  */
      if (!operand_matches (grp->kind, op)
	  && !(grp->kind == K_BAR && op->kind == CUDA_OP_IMM
	       && cuda_bar_is_name (insn, fields, grp))
	  && !(grp->kind == K_IMM && op->kind == CUDA_OP_SYMBOL
	       && (insn->flags & CUDA_ENC_F_BRANCH)))
	return false;
      /* The PC register ("Rpc.LO" or "Rpc.HI") fills the RpcN field and
	 nothing else, and the RpcN field takes nothing else: a source
	 that names the PC register where the row has no such field, or
	 that fills that field with another spelling, is refused rather
	 than encoded into some other field.  */
      if (grp->kind == K_BAR
	  && ((op->flags & CUDA_OPF_PCREG) != 0)
	      != cuda_bar_is_rpcn (insn, fields, grp))
	return false;

      if (grp->kind == K_MEM)
	{
	  if (op->kind != CUDA_OP_MEM)
	    return false;
	  /* A ".U32" base names the uniform-window layout, which only
	     cuda_put_ur_address encodes.  */
	  if (op->flags & CUDA_OPF_U32)
	    return false;
	  for (i = 0; i < grp->nf; i++)
	    {
	      const struct cuda_enc_field *f
		= &fields[insn->first_field + grp->fidx[i]];
	      uint64_t v;
	      if (f->kind == K_GPR || f->kind == K_UGPR)
		{
		  /* An absolute address `[0x10]' is how the printer writes
		     a zero-register base (nvdisasm prints `STL [0xfffdc4], R1'
		     for Ra = RZ): fill the base field with RZ.  Only the
		     vector-register base; a uniform base field is not
		     printed this way.  */
		  if (op->reg == ~0U && f->kind == K_GPR)
		    v = 0xff;
		  else if (op->reg == ~0U)
		    return false;
		  else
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
      else if (grp->kind == K_PRED
	       && (op->kind == CUDA_OP_PRED || op->kind == CUDA_OP_UPRED))
	{
	  /* A field the header names UP* holds a uniform predicate: a
	     "P1" is not one (BRA_UNIFORM_PRED's UPq took "BRA P1, ...").  */
	  {
	    bool uniform_field = false;

	    for (i = 0; i < grp->nf; i++)
	      {
		const struct cuda_enc_field *f
		  = &fields[insn->first_field + grp->fidx[i]];

		if (f->kind == K_PRED && f->name != NULL
		    && strncmp (f->name, "UP", 2) == 0)
		  {
		    if (op->kind != CUDA_OP_UPRED)
		      return false;
		    uniform_field = true;
		  }
	      }
	    /* A uniform predicate ("UP1") fits a predicate field only when the
	       field holds one: the field the header names UP*, or any
	       predicate of a uniform-datapath encoding (the header names those
	       U*: UPLOP3_LUT_2OUT, UISETP...).  The predicate field of an
	       ordinary encoding holds a P: PLOP3.LUT prints its Pr as "UP1"
	       only when bit 67 selects the uniform file, a bit this row does
	       not carry, so writing the number alone would encode P1.  */
	    if (op->kind == CUDA_OP_UPRED && !uniform_field
		&& (insn->name == NULL || insn->name[0] != 'U')
		/* The destination predicate of a VOTEU is the exception:
		   the header's parameter of the Pu field (83..81) is UPu,
		   a uniform predicate, and the printer writes it as one
		   ("VOTEU.ALL UR4, UPT, PT"; opcodes/cuda-dis.c has the
		   same rule for the name it prints).  */
		&& !(insn->name != NULL
		     && strcasecmp (insn->name, "VOTEU") == 0
		     && grp->nf == 1
		     && fields[insn->first_field
			      + grp->fidx[0]].name != NULL
		     && strncmp (fields[insn->first_field
				 + grp->fidx[0]].name, "Pu", 2) == 0)
		     /* The fifth operand of a PLOP3.LUT is the exception too:
			     the printer prints it as a uniform predicate when bit 67
			     selects the uniform file, and the corpus holds that bit
			     in every word that prints "UPn" and in no other
			     (CUDA_UNIFORM_FILE_BIT).  */
		     && !cuda_uniform_file_group (insn, grp, fields))
	      return false;
	    if (op->kind == CUDA_OP_UPRED
		&& cuda_uniform_file_group (insn, grp, fields))
	      uniform_file = true;
	  }
	  for (i = 0; i < grp->nf; i++)
	    {
	      const struct cuda_enc_field *f
		= &fields[insn->first_field + grp->fidx[i]];
	      /* A predicate group may carry the negation bit of the
		 predicate (the "!" the printer writes in front of it,
		 bit 90 of LOP3.LUT).  That bit is the negation, not the
		 predicate number, so it is filled from the operand's
		 complement flag and not from the register number.  */
	      if (f->kind == K_NEGPRED)
		put_bits (&lo, &hi, f->lo, f->width,
			  (op->flags & CUDA_OPF_COMPLEMENT) ? 1 : 0);
	      else
		put_bits (&lo, &hi, f->lo, f->width, op->reg);
	    }
	}
      else if (grp->kind == K_F32 || grp->kind == K_F16)
	{
	  /* A constant the disassembler prints as a floating-point
	     value: the value of the source is the value of the
	     constant, and the bits of the field are the ones of that
	     value in the format the field holds.  */
	  uint64_t v;
	  unsigned int bits = 0;
	  unsigned int total = 0;

	  if (op->kind != CUDA_OP_IMM)
	    return false;
	  for (i = 0; i < grp->nf; i++)
	    total += fields[insn->first_field + grp->fidx[i]].width;
	  if (!cuda_float_bits (grp->kind, op, total, req->mnemonic,
			       req->mach, &bits))
	    return false;
	  v = bits;
	  for (i = 0; i < grp->nf; i++)
	    {
	      const struct cuda_enc_field *f
		= &fields[insn->first_field + grp->fidx[i]];
	      put_bits (&lo, &hi, f->lo, f->width, v);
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
	  if (op->kind == CUDA_OP_SYSREG)
	    {
	      /* A special register goes into the field as its number.  */
	      unsigned int sr;

	      if (!cuda_sr_number (op->name, req->mach, &sr))
		return false;
	      for (i = 0; i < grp->nf; i++)
		{
		  const struct cuda_enc_field *f
		    = &fields[insn->first_field + grp->fidx[i]];
		  put_bits (&lo, &hi, f->lo, f->width, sr);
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
		  /* BRX/BRXU print the displacement itself in bytes, not a
		     resolved target (opcodes/cuda-dis.c).  */
		  bool rel = (strncasecmp (req->mnemonic, "brx", 3) == 0);
		  /* A resolved target on sm_90+ is a count of 4-byte units
		     (split, below); BRX keeps its byte unit.  */
		  if (req->mach >= 90 && !rel)
		    unit = 4;
		  int64_t delta = rel ? target
				      : target - (int64_t) (req->pc + 0x10);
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
		  /* sm_90 and newer: a signed count of 4-byte units whose low
		     8 bits sit at 16..23 and the rest in the field at 34, the
		     decoder's reading (opcodes/cuda-dis.c), which nvdisasm
		     confirms on sm_90a (k_branch) and which every sm_90 corpus
		     BRA follows ("@!P3 BRA.U 0x1f0" at 0x1d0 is 4 at 16..23).
		     A 16-byte unit at bit 34 made every sm_90 branch
		     silent-wrong.  */
		  if (req->mach >= 90 && !rel)
		    {
		      int64_t count = vv;

		      put_bits (&lo, &hi, 16, 8, (uint64_t) count & 0xff);
		      /* The source spells these bits: no corpus fill.  */
		      neg_lo |= (uint64_t) 0xff << 16;
		      vv = count >> 8;
		    }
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
	      /* BSSY/SSY: the target is printed absolute, and the 30-bit
		 field at bit 34 holds (target - (pc + 16)) / 4 on every
		 generation (opcodes/cuda-dis.c, 319/319 barrier branches).
		 The row has no base bit, so .bra32 does not apply.  */
	      else if (strcasecmp (insn->mnemonic, "BSSY") == 0
		       || strcasecmp (insn->mnemonic, "SSY") == 0)
		{
		  int64_t delta = vv - (int64_t) (req->pc + 0x10);
		  if (delta % 4 != 0
		      || delta / 4 < -(1LL << 29) || delta / 4 > (1LL << 29) - 1)
		    {
		      snprintf (enc_err, sizeof (enc_err),
				"barrier target 0x%llx is not a 4-byte aligned "
				"signed 30-bit displacement from pc 0x%llx",
				(unsigned long long) vv,
				(unsigned long long) req->pc);
		      enc_err_fatal = true;
		      return false;
		    }
		  vv = delta / 4;
		}
	      /* RET.ABS prints bits 32..63 of lw raw, a relative RET the
		 target they resolve to (opcodes/cuda-dis.c); its sImm field
		 (34..81) holds the value divided by four, and 32..33 are
		 zero.  The bits of sImm above the printed 32 are the sign
		 extension of the printed value in every corpus word
		 ("RET.REL.NODEC R6 0xffffed80": 0x3ffff at 64..81,
		 "RET.ABS R12 0x20": zero).  */
	      else if (strcasecmp (insn->mnemonic, "RET") == 0)
		{
		  /* Without .ABS the return is relative and the text holds
		     the resolved target pc + 16 + value (opcodes/cuda-dis.c);
		     encode the displacement, which must fit signed 32.  */
		  if (!cuda_has_token (req->mnemonic, "ABS"))
		    {
		      int64_t delta;

		      if (vv < 0 || vv > 0xffffffffLL)
			{
			  snprintf (enc_err, sizeof (enc_err),
				    "RET target 0x%llx is not a 32-bit address",
				    (unsigned long long) vv);
			  enc_err_fatal = true;
			  return false;
			}
		      delta = vv - (int64_t) (req->pc + 0x10);
		      if (delta < INT32_MIN || delta > INT32_MAX)
			{
			  snprintf (enc_err, sizeof (enc_err),
				    "RET target 0x%llx is out of signed 32-bit "
				    "range from pc 0x%llx",
				    (unsigned long long) vv,
				    (unsigned long long) req->pc);
			  enc_err_fatal = true;
			  return false;
			}
		      vv = (int64_t) (uint32_t) (int32_t) delta;
		    }
		  if (vv < 0 || vv > 0xffffffffLL || (vv & 3) != 0)
		    {
		      snprintf (enc_err, sizeof (enc_err),
				"RET value 0x%llx is not a 4-byte aligned "
				"32-bit value",
				(unsigned long long) vv);
		      enc_err_fatal = true;
		      return false;
		    }
		  vv = (int64_t) (int32_t) (uint32_t) vv / 4;
		  v = (uint64_t) vv;
		  for (i = 0; i < grp->nf; i++)
		    {
		      const struct cuda_enc_field *f
			= &fields[insn->first_field + grp->fidx[i]];
		      put_bits (&lo, &hi, f->lo, f->width, v);
		    }
		  continue;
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
	  /* A group whose fields all carry one name is ONE immediate split
	     across them (the uimm8 truth table of PLOP3.LUT: 76..72 and
	     66..64).  The table lists the parts in the decoder's order, the
	     most significant first: the decoder prints (76..72 << 3) |
	     66..64.  Fill them from the least significant part upwards.  A
	     group whose fields carry different names holds the same value in
	     each of them.  The range of the whole value was checked above.  */
	  {
	    bool split = grp->nf > 1;

	    for (i = 1; i < grp->nf && split; i++)
	      {
		const char *a = fields[insn->first_field + grp->fidx[0]].name;
		const char *b = fields[insn->first_field + grp->fidx[i]].name;

		split = a != NULL && b != NULL && strcmp (a, b) == 0;
	      }
	    if (split)
	      {
		uint64_t rest = v;

		for (i = grp->nf; i-- > 0;)
		  {
		    const struct cuda_enc_field *f
		      = &fields[insn->first_field + grp->fidx[i]];

		    put_bits (&lo, &hi, f->lo, f->width,
			      rest & (((uint64_t) 1 << f->width) - 1));
		    rest >>= f->width;
		  }
	      }
	    else
	      for (i = 0; i < grp->nf; i++)
		{
		  const struct cuda_enc_field *f
		    = &fields[insn->first_field + grp->fidx[i]];

		  put_bits (&lo, &hi, f->lo, f->width, v);
		}
	  }
	}
      else if (grp->kind == K_BAR)
	{
	  unsigned int total = 0;
	  unsigned int v;

	  /* A named convergence-barrier state (16..31) only fits the
	     cbu_state field; the barReg slot of BSSY/BSYNC is 4 bits.  */
	  for (i = 0; i < grp->nf; i++)
	    total += fields[insn->first_field + grp->fidx[i]].width;
	  if (op->kind == CUDA_OP_IMM)
	    {
	      /* The printer writes the barrier name of a barrier
		 instruction as a number ("B2R R4, 0x0", "R2B 0xf, RZ"),
		 not as the "B<n>" slot of the other barrier fields, so
		 the source spells it as a plain number, and that number
		 is the field the row names.  Only the sm_90 barrier
		 instructions are taken this way: their corpus is the
		 evidence that the printed number is that field.  */
	      if (op->imm < 0 || (total < 32 && op->imm >= (1LL << total)))
		return false;
	      v = (unsigned int) op->imm;
	    }
	  else
	    {
	      if (total < 32 && op->reg >= (1u << total))
		return false;
	      v = op->reg;
	    }
	  for (i = 0; i < grp->nf; i++)
	    {
	      const struct cuda_enc_field *f
		= &fields[insn->first_field + grp->fidx[i]];
	      put_bits (&lo, &hi, f->lo, f->width, v);
	    }
	}
      else
	{
	  /* Plain GPR/UGPR group.  A `.reuse' on the register sets the
	     reuse bit of its field; a field without one refuses it.  */
	  if (op->flags & CUDA_OPF_REUSE)
	    {
	      int bit = cuda_reuse_bit (fields, insn, grp);

	      if (bit < 0)
		{
		  enc_reuse_unfit = true;
		  return false;
		}
	      reuse_hi |= (uint64_t) 1 << (bit - 64);
	    }
	  /* A source the printer writes as "-Rn" has a negation bit in the
	     encoding.  The source states it, so the bit is filled from the
	     source and the corpus does not fill it.  A source with no
	     negation bit in the row cannot express a negation: the row
	     refuses the instruction.  */
	  {
	    int fi = cuda_neg_field (insn, fields, g);

	    if (fi >= 0)
	      {
		const struct cuda_enc_field *f
		  = &fields[insn->first_field + fi];
		unsigned int b;

		/* In an extended-precision add (a ".X" in the printed
		   form) the same bit inverts the source, and NVIDIA prints
		   it "~Rn" (IMAD.X ... ~R3 and IADD3.X ... ~R11 are bit 75 in
		   the corpus, as "-R0" is in IMAD.MOV); elsewhere it
		   negates, "-Rn".  */
		bool ext = cuda_has_token (req->mnemonic, "X");
		unsigned int want = ext ? CUDA_OPF_COMPLEMENT : CUDA_OPF_NEGATE;
		unsigned int other = ext ? CUDA_OPF_NEGATE : CUDA_OPF_COMPLEMENT;

		if (op->flags & other)
		  {
		    enc_neg_unfit = true;
		    return false;
		  }
		put_bits (&lo, &hi, f->lo, f->width,
			  (op->flags & want) ? 1 : 0);
		for (b = 0; b < f->width; b++)
		  {
		    unsigned int pos = f->lo + b;

		    if (pos < 64)
		      neg_lo |= (uint64_t) 1 << pos;
		    else
		      neg_hi |= (uint64_t) 1 << (pos - 64);
		  }
	      }
	    else if (op->flags & (CUDA_OPF_NEGATE | CUDA_OPF_COMPLEMENT))
	      {
		/* The row has no negation bit for this source: it cannot
		   express the modifier.  Another row may.  */
		enc_neg_unfit = true;
		return false;
	      }
	  }
	  for (i = 0; i < grp->nf; i++)
	    {
	      const struct cuda_enc_field *f
		= &fields[insn->first_field + grp->fidx[i]];
	      put_bits (&lo, &hi, f->lo, f->width, op->reg);
	    }
	}
    }

  /* BAR.SCAN prints its count (Sc, 42..53) when the row has one and ends
     with the predicate Pp (87..89, "!" is bit 90); the other barrier
     modes print neither (binutils 4062bf3dd).  The row holds them as
     modifier fields, so the corpus facts of the other forms fill them
     (and refuse a form whose words differ in them); here the source
     states them, and their bits are excluded from the corpus fill like a
     source sign.  */
  if (strncasecmp (req->mnemonic, "bar.scan", 8) == 0 && opidx < req->nops)
    {
      const struct cuda_enc_field *fsc = NULL, *fpp = NULL, *fpn = NULL;
      const struct cuda_operand *pop;

      for (i = 0; i < insn->nfields; i++)
	{
	  const struct cuda_enc_field *f = &fields[insn->first_field + i];

	  if (f->kind != K_MODIFIER || f->name == NULL)
	    continue;
	  if (strncmp (f->name, "Sc", 2) == 0 && f->lo == 42 && f->width == 12)
	    fsc = f;
	  else if (strcmp (f->name, "Pp_HI") == 0 && f->lo == 87
		   && f->width == 3)
	    fpp = f;
	  else if (strcmp (f->name, "Pp_neg_HI") == 0 && f->lo == 90
		   && f->width == 1)
	    fpn = f;
	}
      if (fsc != NULL)
	{
	  pop = &req->ops[opidx];
	  if (opidx + 2 != req->nops || pop->kind != CUDA_OP_IMM
	      || pop->flags & (CUDA_OPF_NEGATE | CUDA_OPF_COMPLEMENT
			       | CUDA_OPF_FLOAT)
	      || pop->imm < 0 || pop->imm >= (1 << 12))
	    return false;
	  put_bits (&lo, &hi, 42, 12, (uint64_t) pop->imm);
	  neg_lo |= (uint64_t) 0xfff << 42;
	  opidx++;
	}
      pop = &req->ops[opidx];
      if (fpp == NULL || fpn == NULL || opidx + 1 != req->nops
	  || pop->kind != CUDA_OP_PRED
	  || (pop->flags & ~CUDA_OPF_COMPLEMENT) != 0)
	return false;
      put_bits (&lo, &hi, 87, 3, pop->reg);
      put_bits (&lo, &hi, 90, 1, (pop->flags & CUDA_OPF_COMPLEMENT) ? 1 : 0);
      neg_hi |= (uint64_t) 0xf << (87 - 64);
      opidx++;
    }

  /* A constant-bank operand that no group holds (the source of a form
     without a register slot, e.g. ULDC) still has to set its
     descriptor bits.  */
  for (; opidx < req->nops; opidx++)
    if (req->ops[opidx].kind == CUDA_OP_CBANK)
      {
	uint64_t m_lo, m_hi;

	if (!cuda_put_cbank (req, &req->ops[opidx], wide, &lo, &hi,
			     &m_lo, &m_hi))
	  return false;
	cbank_lo |= m_lo;
	cbank_hi |= m_hi;
      }
    else
      /* A source operand no group of the row takes: the row cannot
	 express it, and dropping it would encode a different
	 instruction (the shift of a LEA was dropped this way and the
	 corpus facts filled its bits).  */
      return false;

  /* The sign of a constant-bank source ("-c[0x0][0x160]", and "~c[...]"
     in a .X form): bit 63 of the row's S?_negate field (binutils
     253ac89a5, bcad2a8ad).  A sign the row has no bit for is refused.  */
  {
    unsigned int oi;

    for (oi = 0; oi < req->nops; oi++)
      {
	const struct cuda_operand *cop = &req->ops[oi];
	unsigned int sign = cop->flags & (CUDA_OPF_NEGATE | CUDA_OPF_COMPLEMENT);
	bool ext = cuda_has_token (req->mnemonic, "X");
	const struct cuda_enc_field *nf = NULL;

	if (cop->kind != CUDA_OP_CBANK)
	  continue;
	for (i = 0; i < insn->nfields; i++)
	  {
	    const struct cuda_enc_field *f = &fields[insn->first_field + i];
	    if (f->lo == 63 && f->width == 1 && f->name != NULL
		&& strstr (f->name, "negate") != NULL)
	      nf = f;
	  }
	if (nf == NULL)
	  {
	    if (sign != 0)
	      {
		enc_neg_unfit = true;
		return false;
	      }
	    continue;
	  }
	if (sign == (ext ? CUDA_OPF_NEGATE : CUDA_OPF_COMPLEMENT))
	  {
	    enc_neg_unfit = true;
	    return false;
	  }
	put_bits (&lo, &hi, 63, 1, sign != 0);
	neg_lo |= (uint64_t) 1 << 63;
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
	if (!apply_suffixes (req->mach, fields, insn, suf, &lo, &hi, &suf_lo, &suf_hi))
	  return false;		/* this row cannot express the suffix  */
      }
    else
      suf_lo = suf_hi = 0;
    /* Bits the new spelling names and no suffix field of the row holds.
       Written from the mnemonic and kept out of the corpus fill.  */
    if (strncasecmp (req->mnemonic, "bar.scan", 8) == 0)
      {
	put_bits (&lo, &hi, 77, 3, 3);		/* Pq = BARSCAN_SCAN */
	suf_hi |= (uint64_t) 7 << (77 - 64);
      }
    else if (strcasecmp (req->mnemonic, "cctl.c.ivall") == 0
	     || strcasecmp (req->mnemonic, "cctl.i.ivall") == 0)
      {
	put_bits (&lo, &hi, 78, 3,
		  strcasecmp (req->mnemonic, "cctl.c.ivall") == 0 ? 2 : 3);
	put_bits (&lo, &hi, 87, 4, 4);		/* op = IVALL */
	suf_hi |= (uint64_t) 7 << (78 - 64);
	suf_hi |= (uint64_t) 0xf << (87 - 64);
      }
    else if (strcasecmp (req->mnemonic, "cctll.iv") == 0)
      {
	put_bits (&lo, &hi, 87, 4, 3);		/* op = the IV form */
	suf_hi |= (uint64_t) 0xf << (87 - 64);
      }

    neg = cuda_neg_value (insn, fields, lo, hi);
    d = find_default (family, insn->opcode, insn->name, neg);


    /* What the corpus says about the bits the macros do not describe.  */
    {
      const struct cuda_enc_form *f = cuda_find_form (insn, form, req->mach);

      if (f != NULL)
	{
	  /* The corpus knows this printed form.  The bits the encoder has
	     to fill (the ones no field of the row covers, plus the
	     modifier bits) have one value in this form; the modifier bits
	     that still differ between its instances are named, and such a
	     form is refused rather than guessed.  */
	  uint64_t mm_lo = f->mask_lo & ~suf_lo & ~cbank_lo & ~neg_lo;
	  uint64_t mm_hi = f->mask_hi & ~suf_hi & ~cbank_hi & ~neg_hi;
	  uint64_t mv_lo = f->modvar_lo & ~suf_lo & ~neg_lo;
	  uint64_t mv_hi = f->modvar_hi & ~suf_hi & ~neg_hi;

	  bool hid_here = (req->mach < 64 || req->mach >= 96
			   || (f->hidden_machs >> (req->mach - 64)) & 1);
	  uint64_t hv_lo = hid_here ? f->hidden_lo & ~suf_lo & ~neg_lo : 0;
	  uint64_t hv_hi = hid_here ? f->hidden_hi & ~suf_hi & ~neg_hi : 0;

	  /* A field that differs between corpus words printing this very
	     text is not in the text: whatever its majority, filling it
	     would be a guess.  The fix is on the printer side (spell it,
	     under -M lossless if NVIDIA does not).  */
	  if ((hv_lo | hv_hi) != 0)
	    {
	      char what[160], vals[128];

	      cuda_undetermined (insn, fields, hv_lo, hv_hi, what,
				 sizeof what);
	      cuda_hidden_values (insn, fields, hv_lo, hv_hi, f->value_lo,
				  f->value_hi, vals, sizeof vals);
	      snprintf (enc_err, sizeof (enc_err),
			"the printed text of `%s' does not carry the %s "
			"on sm_%u: the corpus words with this very text hold "
			"%s there; refusing to guess",
			req->mnemonic, what, req->mach, vals);
	      enc_err_fatal = true;
	      enc_err_text = true;
	      return false;
	    }
	  if ((mv_lo | mv_hi) != 0
	      && (((f->value_lo & mv_lo) | (f->value_hi & mv_hi)) != 0))
	    {
	      char what[160];

	      cuda_undetermined (insn, fields, mv_lo, mv_hi, what,
				 sizeof what);
	      snprintf (enc_err, sizeof (enc_err),
			"the %s of `%s' cannot be modelled on sm_%u; "
			"refusing to emit a different instruction",
			what, req->mnemonic, req->mach);
	      enc_err_fatal = true;
	      enc_err_text = true;
	      return false;
	    }
	  lo = (lo & ~mm_lo) | (f->value_lo & mm_lo & ~mv_lo);
	  hi = (hi & ~mm_hi) | (f->value_hi & mm_hi & ~mv_hi);
	}
      else if (d != NULL)
	{
	  uint64_t mask_lo = d->mask_lo & ~suf_lo & ~cbank_lo & ~neg_lo;
	  uint64_t mask_hi = d->mask_hi & ~suf_hi & ~cbank_hi & ~neg_hi;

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
	    uint64_t mm_lo = d->modmask_lo & ~suf_lo & ~cbank_lo & ~neg_lo;
	    uint64_t mm_hi = d->modmask_hi & ~suf_hi & ~cbank_hi & ~neg_hi;

	    if ((mm_lo | mm_hi) != 0)
	      {
		uint64_t mv_lo = d->modvar_lo & ~suf_lo & ~neg_lo;
		uint64_t mv_hi = d->modvar_hi & ~suf_hi & ~neg_hi;

		if ((mv_lo | mv_hi) == 0)
		  {
		    lo = (lo & ~mm_lo) | (d->mod_lo & mm_lo);
		    hi = (hi & ~mm_hi) | (d->mod_hi & mm_hi);
		  }
		else if (((d->mod_lo & mm_lo) | (d->mod_hi & mm_hi)) != 0)
		  {
		    char mods[128];

		    if (!cuda_varying_mods (insn, fields, mv_lo, mv_hi, mods,
					    sizeof mods))
		      strcpy (mods, insn->mods != NULL ? insn->mods : "?");
		    snprintf (enc_err, sizeof (enc_err),
			      "modifier '%s' is not modelled for `%s' on sm_%u; "
			      "refusing to emit a different instruction",
			      mods, req->mnemonic, req->mach);
		    enc_err_fatal = true;
		    return false;
		  }
		else
		  {
		    /* Zero in the majority.  Clearing it is right only when
		       the printer spells the field: then every printed form
		       of the row the corpus has pins it (no form of the row
		       has it varying), and a text that names none of its
		       values means zero.  A row with no corpus form, or one
		       of whose forms leaves the field varying, does not
		       spell it (gv10x ISETP's icmp/bop): refuse.  */
		    uint64_t rv_lo = 0, rv_hi = 0;
		    unsigned int nforms;

		    nforms = cuda_forms_here (insn, req->mach, &rv_lo, &rv_hi);
		    if (nforms == 0
			|| ((rv_lo & mv_lo) | (rv_hi & mv_hi)) != 0)
		      {
			char what[160];

			cuda_undetermined (insn, fields, mv_lo, mv_hi, what,
					   sizeof what);
			snprintf (enc_err, sizeof (enc_err),
				  "%s of `%s': the printer does not spell "
				  "it and the corpus varies on it; refusing "
				  "to guess", what, req->mnemonic);
			enc_err_fatal = true;
			return false;
		      }
		    lo &= ~mm_lo;
		    hi &= ~mm_hi;
		  }
	      }
	  }
	}
    }
  }

  /* The uniform predicate file: the source states it (the fifth
     operand of a PLOP3.LUT is a uniform predicate when it is spelled
     "UPn"), so the bit that selects the file is filled from the
     source and not from the corpus facts, which hold the value of
     the ordinary shape.  */
  if (uniform_file)
    put_bits (&lo, &hi, CUDA_UNIFORM_FILE_BIT, 1, 1);

  /* The uniform-predicate file of a branch: the row BRA_UNIFORM_PRED
     (the opcode 0x547 of the uniform-predicate file; the ordinary
     branch is the opcode 0x947) carries the bit 91 that tells the two
     files apart, and the negation of its uniform predicate at bit 27
     (the header's UPq_not_LO).  The header's opcode is twelve bits
     wide and does not carry the bit 91, so the corpus says what it
     is: every word of the ga10x corpus with the opcode 0x547 has the
     bit set (12 of 12), and the words of the ordinary branch have it
     clear except for the ones that carry a uniform register ("BRA.DIV
     UR4, 0xf00": 9 of 721).  Set it for the row.

     The corpus has words of this row only with the uniform predicate
     negated, so a source that spells the predicate without the "!"
     names a word the corpus does not have, and the bit 91 is not known
     for it either: refuse it rather than guess.  */
  if (insn->opcode == 0x547 && insn->name != NULL
      && strcmp (insn->name, "BRA_UNIFORM_PRED") == 0)
    {
      if (neg == 0)
	{
	  snprintf (enc_err, sizeof (enc_err),
		    "the corpus has no word of the row `%s' whose uniform "
		    "predicate is not negated; refusing to guess the bit 91 "
		    "that tells the uniform-predicate file from the "
		    "ordinary one", insn->name);
	  enc_err_fatal = true;
	  return false;
	}
      put_bits (&lo, &hi, 91, 1, 1);
    }

  /* A predicate field the printed form does not spell out at all: the
     assembler has no source syntax for it, so the corpus says what it is
     worth.  A corpus whose instances disagree about it cannot be
     encoded, and a form the corpus has never seen cannot be encoded
     either: refuse rather than guess a value.  */
  /* A row where every predicate is a printed operand has no hidden
     predicate value for the corpus default to supply.  Its "!" bit is
     fully determined by the source (UIADD3.X/IADD3.X carry-in Pp/Pq).  */
  if (neg >= 0 && d == NULL)
    {
      unsigned int fi;
      bool hidden_pred = false;

      for (fi = 0; fi < insn->nfields; fi++)
	if (fields[insn->first_field + fi].kind == K_PRED)
	  {
	    unsigned int gg;
	    bool grouped = false;
	    for (gg = 0; gg < insn->nops; gg++)
	      {
		const struct cuda_enc_group *gr
		  = &groups[insn->first_group + gg];
		unsigned int gj;
		for (gj = 0; gj < gr->nf; gj++)
		  if (gr->fidx[gj] == fi)
		    grouped = true;
	      }
	    if (!grouped)
	      hidden_pred = true;
	  }
      if (!hidden_pred)
	goto no_hidden_pred;
      snprintf (enc_err, sizeof (enc_err),
		"the corpus does not know the printed form of `%s' with a "
		"%s predicate on sm_%u; refusing to guess the value of the "
		"predicate it does not print",
		req->mnemonic, neg ? "negated" : "plain", req->mach);
      enc_err_fatal = true;
      return false;
    }
no_hidden_pred:
  if (d != NULL && (d->implmask_lo | d->implmask_hi) != 0)
    {
      if ((d->implvar_lo | d->implvar_hi) != 0)
	{
	  snprintf (enc_err, sizeof (enc_err),
			"modifier '%s' is not modelled for `%s' on sm_%u; "
			"refusing to emit a different instruction",
			insn->mods != NULL ? insn->mods : "?",
			req->mnemonic, req->mach);
	  enc_err_fatal = true;
	  return false;
	}
      lo = (lo & ~d->implmask_lo) | (d->implval_lo & d->implmask_lo);
      hi = (hi & ~d->implmask_hi) | (d->implval_hi & d->implmask_hi);
    }

  /* The cond field of a branch or of a jump (bits 33:32).  The printed
     form names it: "BRA" is NOCOND (0), "BRA.U" is U (1), "BRA.DIV" is
     DIV (2) and "BRA.CONV" is CONV (3), and the disassembler prints
     those suffixes from that very field.  A jump has the same field
     (the headers name it cond_LO) and the same spellings ("JMP.U"),
     so the source fills it the same way.  The value is applied after
     the corpus facts: they describe the same printed form and agree
     with it.

     COND is the value the source names (-1 when it names none).  Only a
     BRA or a JMP row may take it: every other row holds an operand or
     an immediate at bits 32..33, and writing a cond there would be a
     different instruction.  A row that is a plain BRA covers all four
     kinds of branch (they share the opcode and the fixed bits), so a
     source that names no kind is a NOCOND branch.  A JMP row leaves
     bits 32..33 to the condition, and the corpus facts of its printed
     form fill it when the source names none.  */
  if (cond >= 0)
    {
      bool is_branch = (strncmp (insn->name, "BRA", 3) == 0);
      bool is_jump = (strncmp (insn->name, "JMP", 3) == 0);
      unsigned int i;
      bool cond_free = true;

      if (!is_branch && !is_jump)
	{
	  snprintf (enc_err, sizeof (enc_err),
		    "the kind of a branch is only modelled for BRA and "
		    "JMP; `%s' is not a BRA or a JMP row", req->mnemonic);
	  enc_err_fatal = true;
	  return false;
	}
      /* A row that holds an operand or an immediate at the bits of the
	 condition cannot take one: writing it there would be a different
	 instruction.  */
      for (i = 0; i < insn->nfields; i++)
	{
	  const struct cuda_enc_field *f = &fields[insn->first_field + i];

	  if (f->lo < CUDA_BRANCH_COND_LO + CUDA_BRANCH_COND_WIDTH
	      && f->hi >= CUDA_BRANCH_COND_LO)
	    cond_free = false;
	}
      if (!cond_free)
	{
	  snprintf (enc_err, sizeof (enc_err),
		    "the kind of a branch is not modelled for `%s': the row "
		    "holds an operand at the bits of the condition",
		    req->mnemonic);
	  enc_err_fatal = true;
	  return false;
	}
      put_bits (&lo, &hi, CUDA_BRANCH_COND_LO, CUDA_BRANCH_COND_WIDTH,
		(uint64_t) cond);
    }
  else if (strcmp (insn->name, "BRA") == 0)
    put_bits (&lo, &hi, CUDA_BRANCH_COND_LO, CUDA_BRANCH_COND_WIDTH, 0);

  /* Control/scheduling word.  Gas has no scheduler: encode only what the
     caller supplied, zero otherwise.  */
  if (req->has_control)
    {
      hi &= ~((((uint64_t) 1 << 23) - 1) << (105 - 64));
      hi |= (req->control & (((uint64_t) 1 << 23) - 1)) << (105 - 64);
    }
  /* The `.reuse' suffixes add their bits to whatever `.control' gave.  */
  hi |= reuse_hi;

  *out_lo = lo;
  *out_hi = hi;
  *cost = (unsigned int) __builtin_popcountll (insn->match) * 2 + insn->nops;
  return true;
}

static bool
cuda_encode_insn_1 (const struct cuda_insn_request *req,
		    struct cuda_encode_result *res, const char **err);
static bool
cuda_encode_insn_0 (const struct cuda_insn_request *req,
		    struct cuda_encode_result *res, const char **err);

/* "BRA P1, 0x4f0": the decoder prints the predicate Pp of a BRA (87..89)
   before the target when it is not PT (opcodes/cuda-dis.c), while the
   BRA row lists the target first.  The source is put in row order here,
   and a relocation's operand index is mapped back.  Without this the
   line matched BRA_UNIFORM_PRED, whose first predicate is the uniform
   UPq, and the P1 went there (sm_80/sm_86 corpus, 80 lines).  */

/* Bit access to an encoded 16-byte instruction (bit 0 is the least
   significant bit of byte 0).  */

static void
sm90_words (const struct cuda_encode_result *res, uint64_t *lo, uint64_t *hi)
{
  unsigned int k;

  *lo = 0;
  *hi = 0;
  for (k = 0; k < 8; k++)
    {
      *lo |= (uint64_t) res->bytes[k] << (8 * k);
      *hi |= (uint64_t) res->bytes[8 + k] << (8 * k);
    }
}

static void
sm90_store (struct cuda_encode_result *res, uint64_t lo, uint64_t hi)
{
  unsigned int k;

  for (k = 0; k < 8; k++)
    {
      res->bytes[k] = (unsigned char) (lo >> (8 * k));
      res->bytes[8 + k] = (unsigned char) (hi >> (8 * k));
    }
}

/* Write COUNT, a signed number of 4-byte units, in the split field of the
   sm_90 branches: the low 8 bits at 16..23, the rest at 34..81.  */

static void
sm90_put_split (uint64_t *lo, uint64_t *hi, long long count)
{
  put_bits (lo, hi, 16, 8, (uint64_t) count & 0xff);
  put_bits (lo, hi, 34, 48, ((uint64_t) (count >> 8)) & 0xffffffffffffULL);
}

static bool
sm90_refuse (struct cuda_encode_result *res, const char **err,
	     const char *why, const struct cuda_insn_request *req)
{
  snprintf (enc_err, sizeof (enc_err), "`%s' on sm_90: %s", req->mnemonic,
	    why);
  *err = enc_err;
  res->len = 0;
  res->nrelocs = 0;
  return false;
}

/* sm_90 is encoded through the ga10x (sm_80..sm_88) rows.  Where the
   Hopper word differs from the Ampere one, measured on the samples/sm_90
   corpus (nvbinutils tests/gas_corpus_roundtrip.py, nvdisasm 13.5), the
   word is corrected here, or the line is refused when the corpus does
   not say how.  */

static bool
cuda_sm90_fixup (const struct cuda_insn_request *req,
		 struct cuda_encode_result *res, const char **err)
{
  uint64_t lo, hi;
  unsigned int opc;

  if (res->len != 16)
    return true;
  sm90_words (res, &lo, &hi);
  opc = (unsigned int) (lo & 0xfff);

  /* R2UR is opcode 0x2ca on sm_90 (0x3c2 on sm_80..sm_88), the rest of
     the word alike: 724 of 724 corpus words.  */
  if (opc == 0x3c2 && strcasecmp (req->mnemonic, "r2ur") == 0)
    {
      lo = (lo & ~(uint64_t) 0xfff) | 0x2ca;
      sm90_store (res, lo, hi);
      return true;
    }

  /* WARPSYNC Rn (0x348) has its register at 24..31 on sm_90, at 32..39
     on sm_80..sm_88: "WARPSYNC R20" is 0x0000000014007348 (114 corpus
     words).  WARPSYNC.COLLECTIVE stays refused: no *_sass.h names it,
     and its target is not a field of the ga10x rows.  WARPSYNC.EXCLUSIVE
     is the header's keyword (GA10X_KEYWORD_EXCLUSIVE_EXCLUSIVE).  The
     header macro writes ex_HI at bit 86, but the two corpus words
     NVIDIA prints as WARPSYNC.EXCLUSIVE hold bit 85 and not bit 86
     (bit 86 is the COLLECTIVE form).  Filling bit 86 would not be those
     words, so the encoder fills bit 85 from the .EXCLUSIVE suffix.  */
  if (opc == 0x348 && strncasecmp (req->mnemonic, "warpsync", 8) == 0)
    {
      bool exclusive = strcasecmp (req->mnemonic, "warpsync.exclusive") == 0;

      if (strcasecmp (req->mnemonic, "warpsync.collective") == 0
	  || (!exclusive && ((hi >> 21) & 3) == 2))
	return sm90_refuse (res, err, "the ga10x rows do not encode this "
			    "WARPSYNC form", req);
      if (!exclusive && (strcasecmp (req->mnemonic, "warpsync") != 0
			 || ((hi >> 21) & 3) != 0))
	return sm90_refuse (res, err, "the ga10x rows do not encode this "
			    "WARPSYNC form", req);
      if (req->nops != 1)
	return sm90_refuse (res, err, "the ga10x rows do not encode this "
			    "WARPSYNC form", req);
      put_bits (&lo, &hi, 24, 8, (lo >> 32) & 0xff);
      put_bits (&lo, &hi, 32, 8, 0);
      if (exclusive)
	{
	  put_bits (&lo, &hi, 85, 1, 1);
	  put_bits (&lo, &hi, 86, 1, 0);
	}
      sm90_store (res, lo, hi);
      return true;
    }

  /* RET.ABS: the value is the split 4-byte-unit count of the sm_90
     branches, "RET.ABS R12 0x20" is 0x000000000c087950 (46 corpus
     words); the relative RET is not in the corpus.  */
  if (opc == 0x950)
    {
      unsigned long long v;

      if (((hi >> 21) & 1) == 0)
	return sm90_refuse (res, err, "the relative RET is not confirmed",
			    req);
      v = (lo >> 32) & 0xffffffffULL;
      if (res->nrelocs != 0 || (v & 3) != 0)
	return sm90_refuse (res, err, "the RET value is not a multiple of 4",
			    req);
      put_bits (&lo, &hi, 32, 32, 0);
      sm90_put_split (&lo, &hi, (long long) (v >> 2));
      sm90_store (res, lo, hi);
      return true;
    }

  /* BRX Rn disp: the byte displacement is the split count too, "BRX R4
     -0xf0" is 0xfffffffc04c47949 (25 corpus words).  */
  if (opc == 0x949 && strcasecmp (req->mnemonic, "brx") == 0
      && req->nops == 2 && req->ops[1].kind == CUDA_OP_IMM
      && res->nrelocs == 0)
    {
      long long d = req->ops[1].imm;

      if (d % 4 != 0)
	return sm90_refuse (res, err, "the BRX displacement is not a "
			    "multiple of 4", req);
      put_bits (&lo, &hi, 16, 8, 0);
      put_bits (&lo, &hi, 32, 50, 0);
      sm90_put_split (&lo, &hi, d / 4);
      sm90_store (res, lo, hi);
      return true;
    }

  /* ATOMS (0x38c): bits 64..71 are not a field of the ga10x row, and
     the sm_90 word "ATOMS.EXCH.U8 R4, [RZ], R0" holds 0 there where the
     Ampere default is 0xff (cilp_traphandler, 2 words); refused.  */
  if (opc == 0x38c)
    return sm90_refuse (res, err, "bits 64..71 of ATOMS are not given by "
			"the text", req);

  /* A uniform predicate of a branch: the ga10x row BRA_UNIFORM_PRED
     carries the negation of its uniform predicate (the header's
     UPq_not_LO, bit 27) and the bit 91 that tells the uniform
     predicate file from the ordinary one; both are set by the encoder
     itself (see the bit 91 in cuda_encode_insn_0), so the row is
     encoded here and not refused.  */

  return true;
}

bool
cuda_encode_insn (const struct cuda_insn_request *req,
		  struct cuda_encode_result *res, const char **err)
{
  bool ok = cuda_encode_insn_0 (req, res, err);

  if (ok && req->mach == 90)
    ok = cuda_sm90_fixup (req, res, err);
  return ok;
}

static bool
cuda_encode_insn_0 (const struct cuda_insn_request *req,
		    struct cuda_encode_result *res, const char **err)
{
  struct cuda_insn_request swapped;
  unsigned int i;
  bool ok;

  /* "ENDCOLLECTIVE": a Hopper instruction the Ampere table does not
     contain, so no ga10x row carries it.  The disassembler prints it
     from its own table of the Hopper instructions (opcodes/cuda-dis.c,
     cuda_hopper_table), whose row (0x91b) carries the guard and
     nothing else: the printed form names no operand.  Every word of
     the corpus that prints it holds the same bits (the sm_90 corpus has
     ten of them: the opcode, the guard and the bits 87..89, which hold
     PT; the rest of the word is the scheduling word, which the source
     states).  So the source -- the guard and the control word -- builds
     the word.  A guard other than the one the corpus holds would be
     another instruction, but the corpus does not show one.  */
  if (req->mach == 90 && strcasecmp (req->mnemonic, "endcollective") == 0
      && req->nops == 0)
    {
      uint64_t lo = 0x791bULL, hi = 0x03800000ULL;

      put_bits (&lo, &hi, 12, 3, (uint64_t) req->guard);
      if (req->guard_neg)
	lo |= (uint64_t) 1 << 15;
      else
	lo &= ~((uint64_t) 1 << 15);
      if (req->has_control)
	{
	  hi &= ~((((uint64_t) 1 << 23) - 1) << (105 - 64));
	  hi |= (req->control & (((uint64_t) 1 << 23) - 1)) << (105 - 64);
	}
      for (i = 0; i < 8; i++)
	{
	  res->bytes[i] = (unsigned char) (lo >> (8 * i));
	  res->bytes[8 + i] = (unsigned char) (hi >> (8 * i));
	}
      res->len = 16;
      res->nrelocs = 0;
      return true;
    }

  /* "WARPGROUPSET.SB UR7, gsb0": a Hopper word that no Volta+ header
     names, so no ga10x row carries it and the row lookup cannot find
     one.  The disassembler prints the word from its own table of the
     Hopper words (opcodes/cuda-dis.c, cuda_hopper_words): the word is
     0x0000000700007d5e with the bits 64..104 of the high word equal to
     0x08008000, and the text it prints names the uniform register and
     the group selector the word holds.  The corpus has one word of this
     form (two instances in the sm_90 corpus, differing only in the
     control word the source states), and the decoder prints this text
     for exactly that word, so the printed text and the fixed bits of
     the row agree.  A uniform register other than the one the word
     holds is refused: the decoder prints another text for that word.  */
  if (req->mach == 90 && strcasecmp (req->mnemonic, "warpgroupset.sb") == 0
      && req->nops == 2 && req->ops[0].kind == CUDA_OP_UGPR
      && req->ops[1].kind == CUDA_OP_SYMBOL
      && strcmp (req->ops[1].name, "gsb0") == 0)
    {
      uint64_t lo = 0x0000000700007d5eULL, hi = 0x0000000008008000ULL;

      if (req->ops[0].reg != 7)
	{
	  snprintf (enc_err, sizeof (enc_err),
		    "`%s' on sm_90: the word of this form holds the uniform "
		    "register 7, and the decoder prints another text for any "
		    "other one", req->mnemonic);
	  *err = enc_err;
	  res->len = 0;
	  res->nrelocs = 0;
	  return false;
	}
      if (req->has_control)
	hi |= (req->control & (((uint64_t) 1 << 23) - 1)) << (105 - 64);
      for (i = 0; i < 8; i++)
	{
	  res->bytes[i] = (unsigned char) (lo >> (8 * i));
	  res->bytes[8 + i] = (unsigned char) (hi >> (8 * i));
	}
      res->len = 16;
      res->nrelocs = 0;
      return true;
    }

  if (strncasecmp (req->mnemonic, "bra", 3) == 0
      && (req->mnemonic[3] == '\0' || req->mnemonic[3] == '.')
      && req->nops == 2 && req->ops[0].kind == CUDA_OP_PRED
      && (req->ops[1].kind == CUDA_OP_IMM
	  || req->ops[1].kind == CUDA_OP_SYMBOL))
    {
      swapped = *req;
      swapped.ops[0] = req->ops[1];
      swapped.ops[1] = req->ops[0];
      ok = cuda_encode_insn_1 (&swapped, res, err);
      if (ok)
	for (i = 0; i < res->nrelocs; i++)
	  if (res->relocs[i].op_index < 2)
	    res->relocs[i].op_index ^= 1;
      return ok;
    }

  /* "BAR.SYNC R3, R3": the register form of BAR.SYNC (opcode 0x31d,
     BAR_SYNC_RR_RR) has no register field in the header's encoder; the
     decoder prints the byte at 32..39 twice, as nvdisasm does, when
     24..31 are zero (opcodes/cuda-dis.c).  The row is encoded without
     operands and the register is written there.  */
  if (strcasecmp (req->mnemonic, "bar.sync") == 0 && req->nops == 2
      && req->ops[0].kind == CUDA_OP_GPR && req->ops[1].kind == CUDA_OP_GPR
      && req->ops[0].flags == 0 && req->ops[1].flags == 0
      && req->ops[0].reg == req->ops[1].reg)
    {
      unsigned int reg = req->ops[0].reg == ~0U ? 0xff : req->ops[0].reg;

      swapped = *req;
      swapped.nops = 0;
      ok = cuda_encode_insn_1 (&swapped, res, err);
      if (ok && res->len == 16
	  && (res->bytes[0] | ((res->bytes[1] & 0xf) << 8)) == 0x31d
	  && res->bytes[3] == 0)
	{
	  res->bytes[4] = (unsigned char) reg;
	  return true;
	}
      if (ok)
	{
	  snprintf (enc_err, sizeof (enc_err),
		    "`%s' with register operands has no encoding on sm_%u",
		    req->mnemonic, req->mach);
	  *err = enc_err;
	  res->len = 0;
	}
      return false;
    }
  ok = cuda_encode_insn_1 (req, res, err);
  /* The register form prints its registers: a bare BAR.SYNC that
     encodes as it would leave the register byte to the corpus.  */
  if (ok && strcasecmp (req->mnemonic, "bar.sync") == 0 && req->nops == 0
      && res->len == 16
      && (res->bytes[0] | ((res->bytes[1] & 0xf) << 8)) == 0x31d)
    {
      snprintf (enc_err, sizeof (enc_err),
		"`%s' without operands is the register form, whose registers "
		"the text does not give on sm_%u; write `BAR.SYNC Rn, Rn'",
		req->mnemonic, req->mach);
      *err = enc_err;
      res->len = 0;
      return false;
    }
  return ok;
}

static bool
cuda_encode_insn_1 (const struct cuda_insn_request *req,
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
  bool found = false, ambiguous = false, best_confirmed = false;
  unsigned int cur_pass;
  /* A candidate whose source slot did not hold: a row that may leave a
     predicate out shifts the operands of the operand list.  */
  bool best_weak = false;
  const struct cuda_enc_insn *tied = NULL;
  char tied_key[CUDA_MAX_FORM], best_key[CUDA_MAX_FORM];
  struct cuda_suffixes suf;
  char mbuf[64], form[CUDA_MAX_FORM], formkey[CUDA_MAX_FORM];
  /* The diagnostic of a row that could not encode the source, kept
     while another row is tried.  */
  char row_err[512];
  bool saw_row_fatal = false;
  char *tokens[CUDA_MAX_TOKEN];
  unsigned int ntok;
  int cond;
  const char *suf_err = NULL;
  bool saw_suffix_unfit = false, saw_suffix_error = false;
  bool saw_suffix_parsed = false;

  res->len = 0;
  res->nrelocs = 0;
  enc_err_fatal = false;
  enc_reuse_unfit = false;
  enc_neg_unfit = false;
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

  /* The printed form of an instruction is the contract between the
     disassembler and the assembler: it is the mnemonic the source spells,
     and the corpus is grouped by it.  The corpus is grouped by the
     printed form AND the shape of the row's operand list, so the key
     the encoder looks the facts up by has both: the printed form and the
     row's structural discriminator.  */
  cuda_upper (form, sizeof form, req->mnemonic);

  ntok = cuda_split_mnemonic (req->mnemonic, mbuf, sizeof mbuf, tokens,
			       CUDA_MAX_TOKEN);
  if (ntok == 0)
    {
      snprintf (enc_err, sizeof (enc_err),
		"the mnemonic `%s' has too many dotted parts",
		req->mnemonic);
      *err = enc_err;
      return false;
    }

  /* The kind of a branch or of a jump: the cond field of the encoding
     (bits 33:32) says whether the branch is a uniform, a divergent or a
     convergent one.  The disassembler prints it as the ".U", ".DIV" and
     ".CONV" of a BRA and of a JMP, so the printed form names the value
     and the source fills the field.  No other instruction has such a
     suffix.  */
  cond = -1;
  if (ntok >= 2 && (strcasecmp (tokens[0], "bra") == 0
		   || strcasecmp (tokens[0], "jmp") == 0))
    {
      if (strcasecmp (tokens[1], "u") == 0)
	cond = 1;
      else if (strcasecmp (tokens[1], "div") == 0)
	cond = 2;
      else if (strcasecmp (tokens[1], "conv") == 0)
	cond = 3;
    }

  /* The rows are tried twice at most.  The first pass takes a source
     literally: a row whose address takes a uniform register is only
     tried when the source names that register.  The second pass allows
     those rows to stand in for a source that does not name it, when the
     corpus says which register the printed form uses (the plain RED
     forms of the corpus use URZ).  The second pass runs only when the
     first one found no row at all, so a source that a plain row can
     encode is never encoded by a uniform row instead.  */
  cur_pass = 0;
  for (i = 0; i < count * 2; i++)
    {
      const struct cuda_enc_insn *insn = &insns[i % count];
      char **suf_tokens;
      unsigned int cost;
      bool confirmed;
      bool weak = false;

      if ((unsigned int) (i / count) != cur_pass)
	{
	  if (found)
	    break;
	  found = false;
	  ambiguous = false;
	  tied = NULL;
	  best_cost = 0;
	  best_confirmed = false;
	  best_weak = false;
	  saw_suffix_error = false;
	  saw_suffix_parsed = false;
	  saw_suffix_unfit = false;
	  enc_err[0] = '\0';
	  cur_pass = (unsigned int) (i / count);
	}

      /* The row's mnemonic may name the instruction outright ("LOP3.LUT",
	 "ATOM.CAS"); what is left of the source mnemonic are the modifier
	 suffixes of that row.  */
      suf_tokens = cuda_suffix_tokens (insn->mnemonic, tokens, ntok);
      if (suf_tokens == NULL)
	continue;
      /* CALL.ABS is the ABS opcode (0x343/0x943/0xb43), not a modifier of
	 CALL_REL.  RPCMOV.32 is the 32-bit opcode (0x352/0x353/0x952).  */
      if (strcasecmp (req->mnemonic, "call.abs") == 0
	  && insn->opcode != 0x343 && insn->opcode != 0x943
	  && insn->opcode != 0xb43)
	continue;
      if (strncasecmp (req->mnemonic, "rpcmov.32", 9) == 0
	  && insn->opcode != 0x352 && insn->opcode != 0x353
	  && insn->opcode != 0x952)
	continue;
      /* A row of its own carries one printed name and the corpus facts
	 of that name (the modifier bits of the name are in them), so the
	 source has to spell that name: a source that spells a longer one
	 (LDG.E.128 for the row of LDG.E) would be encoded with the
	 modifier bits of the shorter name, which is another
	 instruction.  */
      if ((insn->flags & CUDA_ENC_F_EXACT_NAME) != 0
	  && strcasecmp (insn->mnemonic, req->mnemonic) != 0)
	continue;
      /* The key the corpus facts of this row are grouped by: the printed
	 form of the instruction and the shape of the row's operand list.
	 Two rows can print the same form, and the shape of their operand
	 lists says which of them the facts belong to.  */
      snprintf (formkey, sizeof formkey, "%s{%s}", form,
		insn->disc != NULL ? insn->disc : "");
      /* The shared-memory uniform rows (STS_UNIFORM, STL_UNIFORM) are
	 known to the corpus in the printed form that names the kind of
	 the address ("STS.UNIFORM") only, so a source in any other
	 spelling is not encoded by them: the facts that would fill the
	 bits the printed form does not name (the size and the stride)
	 are not there, and the row's defaults are the ones of another
	 architecture.  A source that names the kind is encoded by the
	 row, and the two rows of the header no longer fit one printed
	 form.  */
      if (cuda_row_has_smem_ur_index (insn)
	  && !cuda_form_known (insn, formkey, req->mach))
	continue;
      /* A row may declare more operand groups than the source spells: the
	 printer folds a trailing implicit PT predicate, and some rows carry
	 both a guard group and a predicate group.  encode_one fills only a
	 trailing PRED group with PT and fails on anything else, so a looser
	 precheck here cannot silently accept a wrong shape.  A row with FEWER
	 groups than the source is always wrong.  A constant-bank operand is
	 an address: the form that computes one has no register slot for it,
	 so it does not take a group of its own.  */
      {
	unsigned int oi, ncbank = 0;

	for (oi = 0; oi < req->nops; oi++)
	  if (req->ops[oi].kind == CUDA_OP_CBANK)
	    ncbank++;
	/* Optional predicate groups are real row groups but the source may
	   omit them; conversely they must not make a row appear able to take
	   more non-predicate operands than it has.  encode_one validates kinds,
	   while this precheck only rejects an impossible total.  */
	{
	  unsigned int gp, npred = 0;
	  for (gp = 0; gp < insn->nops; gp++)
	    if (groups[insn->first_group + gp].kind == K_PRED)
	      npred++;
	  /* BAR.SCAN's count and predicate are modifier fields of the row
	     that its source spells (encode_one takes them).  */
	  unsigned int extra
	    = strncasecmp (req->mnemonic, "bar.scan", 8) == 0 ? 2
	      /* BRA.DIV/.CONV's uniform register (encode_one).  */
	      : (cond >= 2 && req->nops > 0
		 && req->ops[0].kind == CUDA_OP_UGPR) ? 1 : 0;
	  if (insn->nops + extra < req->nops - ncbank)
	    continue;
	}
      }
      /* A row with a source that has no field group, at a fixed printed
	 slot: "|c2" (IMAD_RCR prints c[] third), "|c3" (IMAD_RRC prints it
	 last), "|u2"/"|u3" (the uniform register of IMAD_RUR/IMAD_RRU),
	 "|c1"/"|u1" (the source of a MOV), "|c2"/"|u2" (the source of an
	 IADD3, a LEA or an ISETP).  The shape of the operand list alone
	 cannot tell these rows apart; the kind of the source and its slot
	 can (nvbinutils/enc/volta.py:cbank_slot, hidden_source_slot).

	 The kind of the source is what the printed form says: a
	 "c[bank][offset]" or a "URn".  The slot says where the source sits
	 in the operand list, which is fixed only when the row prints all
	 its operands: a row that may leave a predicate out shifts the
	 operands, and then the kind alone decides.  */
      if (insn->disc != NULL)
	{
	  const char *cb = strchr (insn->disc, '|');

	  if (cb != NULL && (cb[1] == 'c' || cb[1] == 'u'))
	    {
	      unsigned int slot = (unsigned int) (cb[2] - '0');
	      enum cuda_operand_kind want
		= cb[1] == 'c' ? CUDA_OP_CBANK : CUDA_OP_UGPR;
	      unsigned int oi, n = 0;

	      /* The source the row takes is not spelled out in the encoding: the
	         printed form says which it is (a "c[bank][offset]" or a "URn"),
	         and a row that takes another kind of source is not a candidate.  */
	      for (oi = 0; oi < req->nops; oi++)
	      	if (req->ops[oi].kind == want)
	      	  n++;
	      if (n == 0)
	        continue;
	      /* The slot of the source in the operand list is fixed only when the
	         row prints all its operands: a row that may leave a predicate out
	         shifts them.  Such a row is a candidate, but a weaker one than a
	         row whose slot holds.  */
	      if (slot >= req->nops || req->ops[slot].kind != want)
	        weak = true;
	    }
	}
      /* A MEMDESC form needs descriptor operands; without them the
	 plain SIMMOFFSET variant is the only meaningful choice.  */
      if (cuda_ur_global_row (insn))
	{
	  unsigned int oi;
	  bool has_desc = false;
	  for (oi = 0; oi < req->nops; oi++)
	    if (req->ops[oi].kind == CUDA_OP_DESC
		|| req->ops[oi].kind == CUDA_OP_TMEM
		|| (req->ops[oi].kind == CUDA_OP_MEM
		    && (req->ops[oi].flags
			& (CUDA_OPF_U32 | CUDA_OPF_UREG_INDEX
			   | CUDA_OPF_UNIFORM))))
	      has_desc = true;
	  if (!has_desc
	      && !(cur_pass > 0 && cuda_form_uniform_known (insn, formkey, req->mach)))
	    continue;
	}
      memset (&suf, 0, sizeof suf);
      if (!parse_suffixes (insn, fields, family, suf_tokens,
			   (unsigned int) (tokens + ntok - suf_tokens), &suf,
			   &suf_err)
	  && !cuda_form_suffixes (insn, formkey, &suf, req->mach))
	{
	  /* A suffix the encoder cannot model: fail closed instead of
	     dropping it.  */
	  if (!saw_suffix_error)
	    {
	      saw_suffix_error = true;
	      snprintf (enc_err, sizeof (enc_err),
			"%s in `%s' on sm_%u; refusing to guess",
			suf_err != NULL ? suf_err
			: "unparsable modifier suffix",
			req->mnemonic, req->mach);
	    }
	  continue;
	}
      saw_suffix_parsed = true;
      enc_err[0] = '\0';
      enc_err_fatal = false;
      enc_err_text = false;
      if (!encode_one (req, family, fields, groups, insn, &suf, formkey, cond,
		       &lo, &hi, &cost, &crel, &cnrel)
	  && !(!enc_err_fatal && (suf.n != 0 || suf.strong_gpu)
	       && cuda_form_known (insn, formkey, req->mach)
	       && (suf.n = 0, suf.strong_gpu = false, suf.strong_scope = -1,
		   encode_one (req, family, fields, groups, insn, &suf,
			       formkey, cond, &lo, &hi, &cost, &crel,
			       &cnrel))))
	{
	  /* (A suffix the row has no field for -- the gv10x compare is
	     icmp_HI, not dstfmt_HI -- is still the printed form the corpus
	     knows for the row: its facts pin the modifier bits, so the
	     row is retried without the suffix table.)  */
	  if (enc_err_fatal && enc_err_text)
	    {
	      /* The printed form does not determine the word: no row of
		 this instruction can encode it.  */
	      *err = enc_err;
	      return false;
	    }
	  if (enc_err_fatal && !saw_row_fatal)
	    {
	      /* This row cannot encode the source.  Another row of the
		 same instruction may: keep the diagnostic and go on.  */
	      saw_row_fatal = true;
	      snprintf (row_err, sizeof row_err, "%s", enc_err);
	    }
	  if (suf.n != 0 || suf.strong_gpu)
	    saw_suffix_unfit = true;
	  continue;
	}
      /* The corpus knows this row in this printed form.  A row it does
	 not know is never preferred over one it does: the printed form is
	 what tells the two apart, not the individual suffixes.  */
      confirmed = cuda_form_known (insn, formkey, req->mach);
      if (found)
	{
	  if (confirmed != best_confirmed)
	    {
	      if (!confirmed)
		continue;
	    }
	  else if (weak != best_weak)
	    {
	      if (weak)
	        continue;
	    }
	  else if (cost <= best_cost)
	    {
	      if (cost == best_cost && (lo != best_lo || hi != best_hi))
		{
		  if (!ambiguous)
		    {
		      tied = insn;
		      snprintf (tied_key, sizeof tied_key, "%s", formkey);
		    }
		  ambiguous = true;
		}
	      continue;
	    }
	}
      best_lo = lo;
      best_hi = hi;
      best_cost = cost;
      chosen = insn;
      best_rel = crel;
      best_nrel = cnrel;
      found = true;
      ambiguous = false;
      best_confirmed = confirmed;
	      best_weak = weak;
      snprintf (best_key, sizeof best_key, "%s", formkey);
    }

  if (!found)
    {
      if (saw_row_fatal)
	{
	  *err = row_err;
	  return false;
	}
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
      if (saw_suffix_error && !saw_suffix_parsed)
	;			/* the diagnostic is already in enc_err */
      else if (enc_reuse_unfit)
	snprintf (enc_err, sizeof (enc_err),
		  "`.reuse' in `%s' names a register whose field has no "
		  "reuse slot on sm_%u (only the fields at bits 24, 32 and "
		  "64 have one); refusing to drop it",
		  req->mnemonic, req->mach);
      else if (enc_neg_unfit)
	snprintf (enc_err, sizeof (enc_err),
		  "the negation of an operand of `%s' is not modelled by any "
		  "encoding row for its operand form on sm_%u; refusing to "
		  "drop it", req->mnemonic, req->mach);
      else if (saw_suffix_unfit)
	snprintf (enc_err, sizeof (enc_err),
		  "modifier suffix in `%s' cannot be expressed by any "
		  "encoding row for its operand form on sm_%u; refusing to "
		  "drop it", req->mnemonic, req->mach);
      else if (cuda_has_operand_kind (req, CUDA_OP_CBANK))
	snprintf (enc_err, sizeof (enc_err),
		  "constant-bank operand in `%s' has no encoding on sm_%u: the "
		  "descriptor (bank 54..58, offset 40..53 in 4-byte units) is "
		  "modelled, but this form has no row that takes one",
		  req->mnemonic, req->mach);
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
      else if (strncasecmp (req->mnemonic, "ret", 3) == 0)
	snprintf (enc_err, sizeof (enc_err),
		  "RET is parsed (`RET R12 0x20`) but the encoder table row "
		  "requires 3 operand groups and no RET encoding is implemented "
		  "for sm_%u", req->mach);
      else if (req->mach == 90 && cuda_whole_word_only (req->mnemonic))
	snprintf (enc_err, sizeof (enc_err),
		  "the layout of `%s' is not known: on sm_90 the printer "
		  "recognises this instruction only as a whole word, so its "
		  "fields cannot be assembled", req->mnemonic);
      else
	{
	  /* A complemented operand is only meaningful where the row has a
	     field for it (the negated predicate of LOP3.LUT).  */
	  unsigned int oi;
	  bool complemented = false;

	  for (oi = 0; oi < req->nops; oi++)
	    if (req->ops[oi].flags & CUDA_OPF_COMPLEMENT)
	      complemented = true;
	  if (complemented)
	    snprintf (enc_err, sizeof (enc_err),
		      "unary modifier on an operand of `%s' is not "
		      "supported by the SASS encoder yet", req->mnemonic);
	  else
	    snprintf (enc_err, sizeof (enc_err),
		      "no encoding for `%s' with %u operand(s) on sm_%u",
		      req->mnemonic, req->nops, req->mach);
	}
      *err = enc_err;
      return false;
    }
  if (chosen != NULL && (chosen->flags & CUDA_ENC_F_BRANCH))
    {
      if (!req->has_bra32)
	{
	  snprintf (enc_err, sizeof (enc_err),
		    "the branch base bit is not modelled; add .bra32 0 or "
		    ".bra32 1");
	  *err = enc_err;
	  return false;
	}
      /* The value of .bra32 sets no bit: the Volta+ branch encoding has
	 no base bit.  Bit 32 of a branch is the low bit of its cond field
	 (bits 33:32, NOCOND 0, U 1, DIV 2, CONV 3), which the printed form
	 of the branch names ("BRA", "BRA.U", "BRA.DIV", "BRA.CONV") and
	 which encode_one fills from the source.  Writing the base bit
	 there would turn a plain BRA into a uniform one, which is a
	 different instruction.  */
    }

  if (ambiguous)
    {
      snprintf (enc_err, sizeof (enc_err),
		"ambiguous encoding for `%s' on sm_%u: rows %s %s and %s %s "
		"tie (%s by the corpus); supply a variant",
		req->mnemonic, req->mach, chosen->name, best_key,
		tied != NULL ? tied->name : "?", tied != NULL ? tied_key : "",
		best_confirmed ? "both confirmed" : "neither confirmed");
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
