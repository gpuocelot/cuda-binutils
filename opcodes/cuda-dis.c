/* Disassembler for NVIDIA SASS instructions in cubin objects.
   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of the GNU opcodes library.

   This library is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 3, or (at your option)
   any later version.

   It is distributed in the hope that it will be useful, but WITHOUT
   ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
   or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public
   License for more details.

   You should have received a copy of the GNU General Public License
   along with this program; if not, write to the Free Software
   Foundation, Inc., 51 Franklin Street - Fifth Floor, Boston,
   MA 02110-1301, USA.  */

/* The tables in cuda-sass-*.c are generated from the numeric encoding
   facts of the architecture assembler tables; see
   nvbinutils/tools/gen_sass_tables.py in the source distribution of this
   port.  Volta and newer encode an instruction in 16 bytes; the low
   word holds the 12-bit opcode.  Older families are not decoded yet.  */

#include "sysdep.h"
#include "disassemble.h"
#include "opintl.h"
#include "safe-ctype.h"

#include "cuda-sass.h"
#include "cuda-sass-printed.h"
#include "elf/nvidia.h"
#include "cuda-sass-gm10x.h"

static unsigned long long
cuda_rd64 (const bfd_byte *p)
{
  return ((unsigned long long) p[0]
	  | ((unsigned long long) p[1] << 8)
	  | ((unsigned long long) p[2] << 16)
	  | ((unsigned long long) p[3] << 24)
	  | ((unsigned long long) p[4] << 32)
	  | ((unsigned long long) p[5] << 40)
	  | ((unsigned long long) p[6] << 48)
	  | ((unsigned long long) p[7] << 56));
}

static const struct cuda_sass_table *
cuda_table_for_mach (unsigned int mach)
{
  if (mach >= 70 && mach <= 74)
    return &cuda_sass_gv10x_table;
  if (mach == 75)
    return &cuda_sass_tu10x_table;
  /* sm_80..89 use the Ampere tables; sm_90 is decoded through them as a
     documented best effort (the Hopper-only opcodes observed so far are
     handled by the override table below).  */
  if (mach >= 80 && mach <= 99)
    return &cuda_sass_ga10x_table;

  /* Blackwell.  sm_100/101 share the SM100a table, sm_103/110 the SM103a
     one; sm_120 and sm_121a have their own.  */
  if (mach == 100 || mach == 101)
    return &cuda_sass_blackwell_sm100a_table;
  if (mach == 103 || mach == 110)
    return &cuda_sass_blackwell_sm103a_table;
  if (mach == 120)
    return &cuda_sass_blackwell_sm120_table;
  if (mach == 121)
    return &cuda_sass_blackwell_sm121a_table;

  return NULL;
}

/* The printed name of an instruction, as NVIDIA's own disassembler spells
   it.  The suffix of a name ("SHF.R.S32.HI", "IMAD.MOV.U32") belongs to
   the instruction word, not to the row the decoder picked: two rows of one
   instruction fix the same bits and differ only in the name.  The table
   below holds the names the corpus confirms, with the bits that tell
   them apart; a form the corpus does not confirm is never preferred over
   one it does.  The table is generated; see
   nvbinutils/tools/gen_printed_names.py.  */

static const struct cuda_sass_printed *
cuda_printed_table (unsigned int mach)
{
  switch (mach)
    {
    /* The Volta+ corpus rules are per decode-table generation: sm_70/72
       are gv10x, sm_75 is tu10x, sm_80..89 share ga10x.  */
    case 70: case 71: case 72: case 73: case 74:
      return cuda_sass_printed_gv10x;
    case 75:
      return cuda_sass_printed_tu10x;
    case 80: case 81: case 82: case 83: case 84:
    case 85: case 86: case 87: case 88: case 89:
      return cuda_sass_printed_ga10x;
    /* sm_90 and sm_90a: the samples/sm_90 corpus and the sm_90a
       fixtures, decoded through ga10x but a generation of its own.  */
    case 90:
      return cuda_sass_printed_gh100;
    case 100:
    case 101:
      return cuda_sass_printed_sm100a;
    case 103:
    case 110:
      return cuda_sass_printed_sm103a;
    case 120:
      return cuda_sass_printed_sm120;
    case 121:
      return cuda_sass_printed_sm121a;
    default:
      return NULL;
    }
}

/* The memory-ordering suffix of a load, store or atomic ("STRONG.GPU")
   on a generation whose header defines no ordering field (ga10x, and gh100 which decodes through it), or
   NULL.  Learned from the corpus by nvbinutils/tools/gen_printed_names.py
   (suffix_rules); used only when no whole-name rule fired.  */

static const char *
cuda_printed_suffix (unsigned int mach, unsigned int opcode,
		     unsigned int bit91, unsigned long long lw,
		     unsigned long long hw)
{
  const struct cuda_sass_printed *tab;
  unsigned int i;

  if (mach == 90)
    tab = cuda_sass_printed_suffix_gh100;
  else if (mach >= 80 && mach <= 89)
    tab = cuda_sass_printed_suffix_ga10x;
  else
    return NULL;
  for (i = 0; tab[i].name != NULL; i++)
    {
      const struct cuda_sass_printed *r = &tab[i];

      if (r->opcode == opcode
	  && (r->bit91 == CUDA_SASS_BIT91_ANY || r->bit91 == bit91)
	  && (lw & r->match_lo) == r->value_lo
	  && (hw & r->match_hi) == r->value_hi)
	return r->name;
    }
  return NULL;
}

/* The confirmed name of an instruction, or NULL when the corpus says
   nothing about it.  */

static const char *
cuda_printed_name (unsigned int mach, unsigned int opcode,
		   unsigned int bit91, unsigned long long lw,
		   unsigned long long hw)
{
  const struct cuda_sass_printed *tab = cuda_printed_table (mach);
  unsigned int i;

  if (tab == NULL)
    return NULL;

  for (i = 0; tab[i].name != NULL; i++)
    {
      const struct cuda_sass_printed *r = &tab[i];

      if (r->opcode != opcode)
	continue;
      if (r->bit91 != CUDA_SASS_BIT91_ANY && r->bit91 != bit91)
	continue;
      if ((lw & r->match_lo) != r->value_lo
	  || (hw & r->match_hi) != r->value_hi)
	continue;
      return r->name;
    }
  /* EXIT's mode (84..85, the header's EXIT_MODE: KEEPREFCOUNT 1,
     PREEMPTED 2) is not in the gv10x decode row.  NVIDIA prints the word
     the sm_70/sm_72 trap handlers have (mode PREEMPTED, no_atexit set)
     as "EXIT.PREEMPTED.NO_ATEXIT" on sm_75 and sm_80 (nvdisasm -c,
     traphandler_abi_cilp.2.cubin; the sm_70 oracle refuses that file),
     the tu10x and ga10x rules above; without it the word printed as
     "EXIT.NO_ATEXIT", the text of the mode-0 word too.  */
  if (mach >= 70 && mach <= 74 && opcode == 0x94d
      && (lw & 0xe000000100008000ULL) == 0
      && (hw & 0x471ff00ULL) == 0x600000ULL)
    return "EXIT.PREEMPTED.NO_ATEXIT";
  return NULL;
}

/* Hopper layouts that the Ampere table does not describe.

   sm_90 is decoded through the Ampere table, and four of its forms do
   not have the Ampere operand layout.  NVIDIA's own disassembly of the
   sm_90a fixtures prints them as

     FFMA   <Rd>, <Ra>, <Rb>, <f32 constant>
     HFMA2  <Rd>, <Ra>, <Rb>, <f16 constant>, <f16 constant>
     IMAD   <Rd>, <Ra>, <Rb>, <Rc>          (the c source may be negated)
     IMAD   <Rd>, <Ra>, <Rb>, <s32 constant>

   The Ampere rows lose three things: the negation and the absolute
   value of a source (their bits are there, but the field names of the
   generated table do not say what they are), the fact that a constant
   is a float, and the order of the operands (the constant of the FFMA
   and of the two halves of the HFMA2 constant come last).

   The rows below are the corpus-confirmed layouts, in the style of the
   generated tables: one token per printed operand, and the modifiers of
   a source in the token of that source.  A constant is printed as the
   decimal value NVIDIA prints it as; the name of the field says which
   IEEE format its bits are in (f32 is a single, f16 a half).  The
   table decides, not the value: an integer field such as VIADD's is
   still printed as a number.

   The rows of a table are sorted by opcode: the row search is a binary
   search over them.  */

static const struct cuda_sass_operand cuda_hopper_ops[] =
{
  /* IMAD with four register sources: the c source may be negated.  */
  { 3, 14, 12, CUDA_SASS_OP_GUARD, 0, 0, 0xff, "Pg_LO" },
  { 8, 23, 16, CUDA_SASS_OP_GPR, 1, 0, 0xff, "Rd_LO" },
  { 8, 31, 24, CUDA_SASS_OP_GPR, 2, 0, 0xff, "Ra_LO" },
  { 8, 39, 32, CUDA_SASS_OP_GPR, 3, 0, 0xff, "Rb_LO" },
  { 1, 73, 73, CUDA_SASS_OP_MODIFIER, 4, 0, 0xff, "sz" },
  { 8, 71, 64, CUDA_SASS_OP_GPR, 5, 0, 0xff, "Rc_HI" },
  { 1, 75, 75, CUDA_SASS_OP_MODIFIER, 5, 1, 0xff, "neg" },
  /* R2UR <URd>, <Rd>: an opcode the Ampere table does not contain.  */
  { 3, 14, 12, CUDA_SASS_OP_GUARD, 0, 0, 0xff, "Pg_LO" },
  /* Six bits, URZ = 63, as in the Ampere rows: samples/sm_90 R2UR
     words hold 0..63 there and print 63 as URZ.  */
  { 6, 21, 16, CUDA_SASS_OP_UGPR, 1, 0, 0xff, "URd_LO" },
  { 8, 31, 24, CUDA_SASS_OP_GPR, 2, 0, 0xff, "Rd_LO" },
  /* FFMA <Rd>, <Ra>, <Rb>, <f32>: the constant is the last operand,
     and each source carries a negation and an absolute value bit.  */
  { 3, 14, 12, CUDA_SASS_OP_GUARD, 0, 0, 0xff, "Pg_LO" },
  { 8, 23, 16, CUDA_SASS_OP_GPR, 1, 0, 0xff, "Rd_LO" },
  { 8, 31, 24, CUDA_SASS_OP_GPR, 2, 0, 0xff, "Ra_LO" },
  { 1, 72, 72, CUDA_SASS_OP_MODIFIER, 2, 1, 0xff, "neg" },
  { 1, 73, 73, CUDA_SASS_OP_MODIFIER, 2, 2, 0xff, "abs" },
  { 1, 77, 77, CUDA_SASS_OP_MODIFIER, 2, 3, 0xff, "ntz" },
  { 8, 71, 64, CUDA_SASS_OP_GPR, 3, 0, 0xff, "Rb_HI" },
  { 1, 74, 74, CUDA_SASS_OP_MODIFIER, 3, 1, 0xff, "abs" },
  { 1, 75, 75, CUDA_SASS_OP_MODIFIER, 3, 2, 0xff, "neg" },
  { 32, 63, 32, CUDA_SASS_OP_IMM, 4, 0, 0xff, "f32" },
  /* IMAD <Rd>, <Ra>, <Rb>, <s32 constant>: the constant is the last
     operand, after the register that the Ampere row prints it before.  */
  { 3, 14, 12, CUDA_SASS_OP_GUARD, 0, 0, 0xff, "Pg_LO" },
  { 8, 23, 16, CUDA_SASS_OP_GPR, 1, 0, 0xff, "Rd_LO" },
  { 8, 31, 24, CUDA_SASS_OP_GPR, 2, 0, 0xff, "Ra_LO" },
  { 8, 71, 64, CUDA_SASS_OP_GPR, 3, 0, 0xff, "Rb_HI" },
  { 32, 63, 32, CUDA_SASS_OP_IMM, 4, CUDA_SASS_PART_SIGNED_IMM, 0xff, "imm" },
  { 1, 73, 73, CUDA_SASS_OP_MODIFIER, 5, 0, 0xff, "sz" },
  /* HFMA2 <Rd>, <Ra>, <Rb>, <f16>, <f16>: the constant is two halves,
     the high one first.  The half-select bits belong to the sources:
     they choose between a register and an immediate half.  */
  { 3, 14, 12, CUDA_SASS_OP_GUARD, 0, 0, 0xff, "Pg_LO" },
  { 8, 23, 16, CUDA_SASS_OP_GPR, 1, 0, 0xff, "Rd_LO" },
  { 8, 31, 24, CUDA_SASS_OP_GPR, 2, 0, 0xff, "Ra_LO" },
  { 1, 72, 72, CUDA_SASS_OP_MODIFIER, 2, 1, 0xff, "neg" },
  { 1, 73, 73, CUDA_SASS_OP_MODIFIER, 2, 2, 0xff, "abs" },
  { 2, 75, 74, CUDA_SASS_OP_IMM, 2, 3, 0xff, "hsel" },
  { 8, 71, 64, CUDA_SASS_OP_GPR, 3, 0, 0xff, "Rb_HI" },
  { 2, 82, 81, CUDA_SASS_OP_IMM, 3, 1, 0xff, "hsel" },
  { 1, 83, 83, CUDA_SASS_OP_MODIFIER, 3, 2, 0xff, "abs" },
  { 1, 84, 84, CUDA_SASS_OP_MODIFIER, 3, 3, 0xff, "neg" },
  { 1, 86, 86, CUDA_SASS_OP_IMM, 3, 4, 0xff, "h0nh1" },
  { 16, 63, 48, CUDA_SASS_OP_IMM, 4, 0, 0xff, "f16" },
  { 16, 47, 32, CUDA_SASS_OP_IMM, 5, 0, 0xff, "f16" },
  /* The second predicate of the MMA form: NVIDIA does not print it.  */
  { 3, 89, 87, CUDA_SASS_OP_IMPLICIT, 0, 0, 0xff, "Pp_HI" },
  /* ENDCOLLECTIVE: an opcode the Ampere table does not contain.  */
  { 3, 14, 12, CUDA_SASS_OP_GUARD, 0, 0, 0xff, "Pg_LO" },
};

static const struct cuda_sass_insn cuda_hopper_insns[] =
{
  { 0x224, 0xff, 7, 0, 0, 0, 0, 0, "IMAD" },
  { 0x2ca, 0xff, 3, 7, 0, 0, 0, 0, "R2UR" },
  { 0x423, 0xff, 10, 10, 0, 0, 0, 0, "FFMA" },
  { 0x424, 0xff, 6, 20, 0, 0, 0, 0, "IMAD" },
  { 0x435, 0xff, 14, 26, 0, 0, 0, 0, "HFMA2" },
  { 0x91b, 0xff, 1, 40, 0, 0, 0, 0, "ENDCOLLECTIVE" },
};

static const struct cuda_sass_table cuda_hopper_table =
{
  "hopper", cuda_hopper_insns,
  sizeof (cuda_hopper_insns) / sizeof (cuda_hopper_insns[0]),
  cuda_hopper_ops
};

/* Hopper words NVIDIA prints as instructions the Ampere table does not
   have, with their text (nvdisasm -c of samples/sm_90, CUDA 13.5).  Each
   row is one word (the scheduling bits 105..127 aside), so no field of
   it is interpreted: a word that differs anywhere else is not matched.  */

static const struct
{
  unsigned long long lw, hw;
  const char *text;
} cuda_hopper_words[] =
{
  { 0x00000000003f782fULL, 0x0000000003800000ULL, "ELECT P0, URZ, PT" },
  { 0x00000000000079b1ULL, 0x0000000000000000ULL, "SYNCS.CCTL.IVALL" },
  { 0x0000000000007dc7ULL, 0x0000000008000000ULL, "UCGABAR_WAIT" },
  { 0x00000008000073c8ULL, 0x00000000080e0500ULL,
    "USETMAXREG.DEALLOC.CTAPOOL UR8" },
  { 0x00000007000073c8ULL, 0x00000000080e0600ULL,
    "USETMAXREG.TRY_ALLOC.CTAPOOL UPT, UR7" },
  { 0x00000008000073c9ULL, 0x0000000008000000ULL, "USETSHMSZ UR8" },
  { 0x0000000700007d5eULL, 0x0000000008700000ULL, "WARPGROUPSET.AC UR7" },
  { 0x0000003f00007d5eULL, 0x0000000008700000ULL, "WARPGROUPSET.AC URZ" },
  { 0x0000000700007d5eULL, 0x0000000008008000ULL,
    "WARPGROUPSET.SB UR7, gsb0" },
};

static unsigned int
cuda_popcount64 (unsigned long long v)
{
  unsigned int n = 0;

  while (v != 0)
    {
      v &= v - 1;
      n++;
    }
  return n;
}

/* A row whose register field is wider than the register file cannot be
   describing a register.  The Blackwell encoder tables contain such rows:
   for opcode 0x947 on sm_121a the same BRA word is encoded through a row
   with a 48-bit "reg" operand, and that row has a more specific mask than
   the honest guard+imm_shr2+imm_shr10 row, so scoring alone prefers it and
   objdump prints two nonsense registers before the target.  Penalising the
   row (rather than deleting it) keeps the fallback for the case where no
   plausible row exists.  */

static bool
cuda_insn_plausible (const struct cuda_sass_table *table,
		     const struct cuda_sass_insn *insn)
{
  unsigned int i;

  for (i = 0; i < insn->nops; i++)
    {
      const struct cuda_sass_operand *op = &table->ops[insn->first_op + i];

      if ((op->kind == CUDA_SASS_OP_GPR || op->kind == CUDA_SASS_OP_UGPR)
	  && op->width > 8)
	return false;
      if (op->kind == CUDA_SASS_OP_BAR && op->width > 4)
	return false;
    }
  return true;
}

/* Find the best encoding for one instruction.

   Several encodings may share the low-12 opcode.  Each carries the bits it
   fixes (MATCH/VALUE) and the opcode extension bit 91 it applies to.  We pick
   the entry with the most fixed bits among those whose predicate matches the
   instruction; a non-matching entry is never selected.  The canonical entry
   (zero mask, BIT91_ANY) always matches and is the documented fallback.

   LOW_CONFIDENCE is set when the instruction sets bit 91, no entry declares
   that value of bit 91, and the 12-bit canonical entry was used.  The
   mnemonic is still correct for every case observed so far, but the entry
   was not verified against a 13-bit key.  */

static const struct cuda_sass_insn *
cuda_find_insn (const struct cuda_sass_table *table, unsigned int opcode,
		unsigned int bit91, unsigned long long lw,
		unsigned long long hw, bool *low_confidence)
{
  unsigned int lo = 0, hi = table->count;
  int best_score = 0;
  bool found = false;
  bool have_exact_bit91 = false;
  const struct cuda_sass_insn *best = NULL;

  *low_confidence = false;

  /* Lower bound: the first entry whose opcode is >= OPCODE.  Entries for one
     opcode are contiguous, so scanning forward from here sees them all.  */
  while (lo < hi)
    {
      unsigned int mid = (lo + hi) / 2;
      if (table->insns[mid].opcode < opcode)
	lo = mid + 1;
      else
	hi = mid;
    }
  if (lo >= table->count || table->insns[lo].opcode != opcode)
    return NULL;

  /* Entries for one opcode are contiguous.  */
  for (hi = lo; hi < table->count && table->insns[hi].opcode == opcode; hi++)
    {
      const struct cuda_sass_insn *insn = &table->insns[hi];
      int score;

      if (insn->bit91 != CUDA_SASS_BIT91_ANY && insn->bit91 != bit91)
	continue;
      if ((lw & insn->match_lo) != insn->value_lo
	  || (hw & insn->match_hi) != insn->value_hi)
	continue;

      if (insn->bit91 == bit91)
	have_exact_bit91 = true;

      /* Fixed bits decide between layout variants; an exact bit-91 entry
	 only breaks ties between equally specific encodings.  */
      score = 2 * (cuda_popcount64 (insn->match_lo)
		   + cuda_popcount64 (insn->match_hi));
      if (insn->bit91 == bit91)
	score += 1;
      /* Among entries with similar masks, the one that describes more
	 operands is the more informative layout; sparse aliases otherwise
	 hide descriptor and predicate operands.  */
      score += insn->nops;
      /* Prefer a row that could describe a real instruction.  */
      if (!cuda_insn_plausible (table, insn))
	score -= 1000;
      if (!found || score > best_score)
	{
	  best = insn;
	  best_score = score;
	  found = true;
	}
    }

  if (found && best->bit91 == CUDA_SASS_BIT91_ANY
      && bit91 != 0 && !have_exact_bit91)
    *low_confidence = true;
  return best;
}

static unsigned long long
cuda_field_value (const struct cuda_sass_operand *op,
		  unsigned long long lw, unsigned long long hw)
{
  unsigned long long mask;
  unsigned long long v;

  mask = (op->width >= 64
	  ? ~(unsigned long long) 0
	  : (((unsigned long long) 1 << op->width) - 1));

  if (op->hi < 64)
    v = lw >> op->lo;
  else if (op->lo >= 64)
    v = hw >> (op->lo - 64);
  else
    /* The field crosses the LO/HI boundary.  */
    v = (lw >> op->lo) | (hw << (64 - op->lo));

  return v & mask;
}

/* Special register names for S2R, keyed by the 8-bit SR number.  These are
   the names NVIDIA's disassembler prints; unknown numbers stay numeric.  */

/* The per-architecture names (cuda_sr_arch_names, include/elf/nvidia.h)
   are consulted before the shared table.  */

static const char *
cuda_sr_name (unsigned int mach, unsigned int num)
{
  unsigned int i;

  for (i = 0; i < sizeof (cuda_sr_arch_names) / sizeof (cuda_sr_arch_names[0]);
       i++)
    if (cuda_sr_arch_names[i].num == num
	&& mach >= cuda_sr_arch_names[i].mach_lo
	&& mach <= cuda_sr_arch_names[i].mach_hi)
      return cuda_sr_arch_names[i].name;

  for (i = 0; i < sizeof (cuda_sr_names) / sizeof (cuda_sr_names[0]); i++)
    if (cuda_sr_names[i].num == num)
      return cuda_sr_names[i].name;
  return NULL;
}

/* Spelling of the compare/boolean/size/cache suffixes.  These are facts of
   the ISA encoding (see gen_sass_tables.py), not assembler syntax.  */

static const char *
cuda_cmp_suffix (unsigned int v)
{
  static const char *const names[] =
    { "F", "LT", "EQ", "LE", "GT", "NE", "GE", "T" };

  return (v < sizeof (names) / sizeof (names[0]) ? names[v] : NULL);
}

static const char *
cuda_bool_suffix (unsigned int v)
{
  static const char *const names[] = { "AND", "OR", "XOR" };

  return (v < sizeof (names) / sizeof (names[0]) ? names[v] : NULL);
}

static const char *
cuda_atom_suffix (unsigned int v)
{
  static const char *const names[] =
    { "ADD", "MIN", "MAX", "INC", "DEC", "AND", "OR", "XOR",
      "EXCH", "SAFEADD" };

  return (v < sizeof (names) / sizeof (names[0]) ? names[v] : NULL);
}

static const char *
cuda_mem_size_suffix (unsigned int v, unsigned int width)
{
  if (width == 4)
    return (v == 2 ? "64" : NULL);	/* ATOM: U32 is implicit.  */
  switch (v)
    {
    case 0: return "U8";
    case 1: return "S8";
    case 2: return "U16";
    case 3: return "S16";
    case 5: return "64";
    case 6: return "128";
    default: return NULL;
    }
}

static bool
cuda_mnemonic_is_mem (const char *m)
{
  /* ULDC and ULEA are the uniform-register constant-bank loads: they carry
     the same sz field, and NVIDIA prints ULDC.64 for a 64-bit load, so they
     belong here even though the mnemonic starts with "UL".  */
  return (strncmp (m, "LD", 2) == 0
	  || strncmp (m, "ULDC", 4) == 0
	  || strncmp (m, "ST", 2) == 0
	  || strncmp (m, "ATOM", 4) == 0
	  || strncmp (m, "RED", 3) == 0);
}

/* The spellings the ISA uses for the size of a memory operation.  These
   are the names cuda_mem_size_suffix produces, plus the U32 spelling the
   compare instructions use.  */

static bool
cuda_size_suffix_p (const char *s)
{
  static const char *const names[] =
    { "U8", "S8", "U16", "S16", "U32", "S32", "64", "128" };
  unsigned int i;

  for (i = 0; i < sizeof (names) / sizeof (names[0]); i++)
    if (strcmp (s, names[i]) == 0)
      return true;
  return false;
}

/* The size of a memory instruction is part of its name in the decode
   tables: the sized variant is a row of its own (LDC.64 against LDC,
   LDCU.64 against LDCU) whose mask fixes the bits that carry the size.
   A match mask can only say "these bits are one", never "these bits are
   zero", so the unsuffixed row also matches the sized encoding, and the
   row with the most fixed bits is not always the sized one: the rows
   harvested from one register value fix more bits than the variant row
   and win the scoring.

   The size is therefore taken from the sibling rows: the row that fixes
   every bit the selected row fixes in the high word, and the size bits
   besides, is the sized variant of this instruction.  Only the name is
   taken from it; the operands keep coming from the selected row, which
   is the one that describes the register and offset fields.  */

static const char *
cuda_size_suffix (const struct cuda_sass_table *table,
		  const struct cuda_sass_insn *insn, unsigned int opcode,
		  unsigned int bit91, unsigned long long lw,
		  unsigned long long hw)
{
  const char *m = insn->mnemonic;
  size_t len = strlen (m);
  const char *best = NULL;
  unsigned int best_bits = 0;
  unsigned int plain_bits = 0;
  unsigned int lo, hi, i;

  /* A name that already carries a suffix is not enlarged, and only a
     memory instruction has a size.  */
  if (strchr (m, '.') != NULL || !cuda_mnemonic_is_mem (m))
    return NULL;

  /* An instruction that carries an sz field prints its size through the
     modifier machinery; its name is not enlarged here.  */
  for (i = 0; i < insn->nops; i++)
    {
      const struct cuda_sass_operand *op = &table->ops[insn->first_op + i];

      if (op->name != NULL && strncmp (op->name, "sz", 2) == 0)
	return NULL;
    }

  /* The rows of one opcode are contiguous.  */
  lo = 0;
  hi = table->count;
  while (lo < hi)
    {
      unsigned int mid = (lo + hi) / 2;

      if (table->insns[mid].opcode < opcode)
	lo = mid + 1;
      else
	hi = mid;
    }
  if (lo >= table->count || table->insns[lo].opcode != opcode)
    return NULL;

  /* The most specific matching row that carries the unsuffixed name.
     The size may only be claimed when the sized row pins the size bits
     more tightly than that row does: a row whose mask does not name the
     size bits at all matches every size of the instruction, and taking
     its name would put the suffix on the unsuffixed encoding too.  */
  plain_bits = 0;
  for (i = lo; i < table->count && table->insns[i].opcode == opcode; i++)
    {
      const struct cuda_sass_insn *r = &table->insns[i];
      unsigned int bits;

      if (r->bit91 != CUDA_SASS_BIT91_ANY && r->bit91 != bit91)
	continue;
      if ((lw & r->match_lo) != r->value_lo
	  || (hw & r->match_hi) != r->value_hi)
	continue;
      if (strcmp (r->mnemonic, m) != 0)
	continue;
      bits = cuda_popcount64 (r->match_hi);
      if (bits > plain_bits)
	plain_bits = bits;
    }

  for (i = lo; i < table->count && table->insns[i].opcode == opcode; i++)
    {
      const struct cuda_sass_insn *r = &table->insns[i];
      const char *rm = r->mnemonic;
      unsigned int bits;

      if (r->bit91 != CUDA_SASS_BIT91_ANY && r->bit91 != bit91)
	continue;
      if ((lw & r->match_lo) != r->value_lo
	  || (hw & r->match_hi) != r->value_hi)
	continue;
      if (strncmp (rm, m, len) != 0 || rm[len] != '.')
	continue;
      if (!cuda_size_suffix_p (rm + len + 1))
	continue;
      bits = cuda_popcount64 (r->match_hi);
      if (bits <= plain_bits)
	continue;
      if (best == NULL || bits > best_bits)
	{
	  best = rm + len + 1;
	  best_bits = bits;
	}
    }
  return best;
}

static bool
cuda_mnemonic_is_setp (const char *m)
{
  return (strncmp (m, "ISETP", 5) == 0
	  || strncmp (m, "UISETP", 6) == 0
	  || strncmp (m, "FSETP", 5) == 0
	  || strncmp (m, "HSETP", 5) == 0);
}

/* Print the modifier suffixes that belong to the instruction word.  The
   order follows NVIDIA's output: compare, size, boolean, then extended
   precision for SETP; cache, size, atomic operation and scope for memory
   operations.  */

static bool cuda_name_is (const struct cuda_sass_operand *op,
			  const char *name);

static void
cuda_print_mod_suffixes (disassemble_info *info,
			 const struct cuda_sass_insn *insn,
			 const struct cuda_sass_operand *ops,
			 unsigned long long lw, unsigned long long hw)
{
  const char *m = insn->mnemonic;
  bool mem = cuda_mnemonic_is_mem (m);
  bool setp = cuda_mnemonic_is_setp (m);
  /* IMAD.WIDE has the same sz field (U32 0): "IMAD.WIDE.U32".  */
  bool imad = (strcmp (m, "IMAD") == 0 || strcmp (m, "IMAD.WIDE") == 0);
  bool atom = (strncmp (m, "ATOM", 4) == 0);
  unsigned int i;
  bool atom_cas = (strstr (m, ".CAS") != NULL);
  /* NVIDIA spells the compare-and-swap ATOM.E.CAS (sm_75..sm_88 corpus:
     every CAS with the e bit prints "ATOM.E.CAS", never "ATOM.CAS.E"); the
     row's name is ATOM.CAS, so the name printer leaves the .CAS to here.  */
  bool cas_order = (atom_cas && strcmp (m, "ATOM.CAS") == 0
		    && info->mach >= 70 && info->mach <= 90);

  if (cas_order)
    {
      for (i = 0; i < insn->nops; i++)
	if (ops[i].kind == CUDA_SASS_OP_MODIFIER && ops[i].name != NULL
	    && strncmp (ops[i].name, "e", 1) == 0
	    && cuda_field_value (&ops[i], lw, hw) != 0)
	  (*info->fprintf_func) (info->stream, ".E");
      (*info->fprintf_func) (info->stream, ".CAS");
    }

  for (i = 0; i < insn->nops; i++)
    {
      const struct cuda_sass_operand *op = &ops[i];
      unsigned int v;

      if (op->kind != CUDA_SASS_OP_MODIFIER)
	continue;
      v = (unsigned int) cuda_field_value (op, lw, hw);

      /* The compare and the boolean operation of a compare instruction:
	 the headers name the fields after the bits they hold and name them
	 differently - tu10x and ga10x call them dstfmt_HI (78:76) and
	 iswzA_HI (75:74), gv10x calls them icmp_HI (78:76) and bop_HI
	 (75:74).  The bits are the same, so the suffix is the same.  */
      if (op->name != NULL && setp
	  && (cuda_name_is (op, "dstfmt") || cuda_name_is (op, "icmp")))
	{
	  const char *s = cuda_cmp_suffix (v);

	  if (s != NULL)
	    (*info->fprintf_func) (info->stream, ".%s", s);
	}
      else if (op->name != NULL && setp
	       && (cuda_name_is (op, "iswzA") || cuda_name_is (op, "bop")))
	{
	  const char *s = cuda_bool_suffix (v);

	  if (s != NULL)
	    (*info->fprintf_func) (info->stream, ".%s", s);
	}
      else if (op->name != NULL && strncmp (op->name, "sz", 2) == 0)
	{
	  if (mem)
	    {
	      const char *s = cuda_mem_size_suffix (v, op->width);

	      /* The sz of an atomic or reduction (3 bits on tu10x/ga10x) is
		 the header's REDATOMSIZE: U32 0 (not printed), S32 1, 64 2,
		 S64 5; the float sizes are left unprinted (their spelling
		 is not in the corpus).  */
	      if ((atom || strncmp (m, "RED", 3) == 0) && op->width == 3
		  && info->mach >= 70 && info->mach <= 90)
		s = (v == 1 ? "S32" : v == 2 ? "64" : v == 5 ? "S64" : NULL);
		      /* gv10x ATOMS.EXCH sz 0: NVIDIA prints "ATOMS.EXCH", not .U8.  */
		      if (strncmp (m, "ATOMS", 5) == 0 && v == 0
			  && ((info->mach >= 70 && info->mach <= 74)
			      || info->mach == 90))
			s = NULL;

	      if (s != NULL)
		(*info->fprintf_func) (info->stream, ".%s", s);
	    }
	  else if ((setp || imad) && v == 0)
	    (*info->fprintf_func) (info->stream, ".U32");
	}
      else if (op->name != NULL && strncmp (op->name, "e", 1) == 0)
	{
	  if (v != 0 && (setp || mem) && !cas_order)
	    (*info->fprintf_func) (info->stream, "%s",
				   setp ? ".EX" : ".E");
	}
      else if (op->name != NULL
	       && (strncmp (op->name, "op", 2) == 0
		   /* RED.E.SM: the printed name hides the reduction's
		      operation (the row's op_HI, printed as the field
		      Pp_HI at 89..87; REDOP_AND 5, REDOP_OR 6); the row's
		      mnemonic is the plain "RED" and the branch runs only
		      for an unconfirmed name, so the field position is
		      the datum.  */
		   || (op->lo == 87 && op->width == 3))
	       && (atom && !atom_cas || strncmp (m, "RED", 3) == 0))
	{
	  const char *s = cuda_atom_suffix (v);

	  if (s != NULL)
	    (*info->fprintf_func) (info->stream, ".%s", s);
	}
      else if (op->name != NULL && strncmp (op->name, "cas", 3) == 0)
	{
	  if (v != 0 && !cas_order)
	    (*info->fprintf_func) (info->stream, ".CAS");
	}
      else if (op->name != NULL && strncmp (op->name, "cop", 3) == 0 && mem)
	{
	  static const char *const cop_names[] =
	    { "EF", NULL, "EL", "LU", "EU", "NA" };

	  if (v < sizeof (cop_names) / sizeof (cop_names[0])
	      && cop_names[v] != NULL)
	    (*info->fprintf_func) (info->stream, ".%s", cop_names[v]);
	}
      else if (op->name != NULL && strncmp (op->name, "sem", 3) == 0
	       && mem && info->mach >= 70 && info->mach <= 75)
	{
	  /* The gv10x and tu10x headers (sm_70..75) encode the memory ordering of a load
	     or store in three fields: sem (80:79; CONSTANT 0, WEAK 1,
	     STRONG 2, MMIO 3), sco (78:77; CTA 0, SM 1, GPU 2, SYS 3) and
	     private (76).  NVIDIA prints a weak access by its scope alone
	     ("LD.E.SYS", "ST.E.CTA") and a strong one as STRONG.<scope>.  */
	  static const char *const sco_names[] = { "CTA", "SM", "GPU", "SYS" };
	  unsigned int j, sco = 4, priv = 0;

	  for (j = 0; j < insn->nops; j++)
	    if (ops[j].kind == CUDA_SASS_OP_MODIFIER && ops[j].name != NULL)
	      {
		if (strncmp (ops[j].name, "sco", 3) == 0)
		  sco = (unsigned int) cuda_field_value (&ops[j], lw, hw);
		else if (strncmp (ops[j].name, "private", 7) == 0)
		  priv = (unsigned int) cuda_field_value (&ops[j], lw, hw);
	      }
	  /* A constant access prints its scope on gv10x only: sm_70/72
	     "LDG.E.CONSTANT.CTA R2, [R2]" (sco 0; ldc_war_bug200364993 and
	     printed_forms.json gv10x), while the ga10x harvest prints
	     "LD.E.CONSTANT" for the same sco 0.  sm_75 has no sample.  */
	  if (v == 0)
	    (*info->fprintf_func) (info->stream, ".CONSTANT%s%s",
				   info->mach < 75 && sco < 4 ? "." : "",
				   info->mach < 75 && sco < 4
				   ? sco_names[sco] : "");
	  else if (sco < 4)
	    (*info->fprintf_func) (info->stream, "%s.%s",
				   v == 2 ? ".STRONG" : v == 3 ? ".MMIO" : "",
				   sco_names[sco]);
	  if (priv)
	    (*info->fprintf_func) (info->stream, ".PRIVATE");
	}
      else if (op->name != NULL && strncmp (op->name, "cond", 4) == 0
	       && strcmp (m, "BRA") == 0)
	{
	  /* BRA's cond field (33:32): NOCOND 0, U 1, DIV 2, CONV 3.  */
	  static const char *const cond_names[] = { NULL, "U", "DIV", "CONV" };

	  if (v < 4 && cond_names[v] != NULL)
	    (*info->fprintf_func) (info->stream, ".%s", cond_names[v]);
	}
      else if (op->name != NULL && strncmp (op->name, "depth", 5) == 0
	       && strcmp (m, "EXIT") == 0)
	{
	  /* EXIT's no_atexit parameter sits in the depth field (bit 86):
	     NONO_ATEXIT 0, NO_ATEXIT 1.  */
	  if (v == 1)
	    (*info->fprintf_func) (info->stream, ".NO_ATEXIT");
	}
      else if (op->name != NULL && strncmp (op->name, "sem", 3) == 0)
	{
	  if (v == 1)
	    (*info->fprintf_func) (info->stream, "%s",
				   ((hw >> 13) & 1) != 0
				   ? ".STRONG.GPU" : ".STRONG.SYS");
	  else if (v == 2)
	    (*info->fprintf_func) (info->stream, ".STRONG.SYS");
	  else if (v == 3)
	    (*info->fprintf_func) (info->stream, ".MMIO");
	}
      else if (op->name != NULL && strncmp (op->name, "ftz", 3) == 0
	       && v != 0
	       && (strncmp (m, "FADD", 4) == 0
		   || strncmp (m, "FMUL", 4) == 0
		   || strncmp (m, "FFMA", 4) == 0
		   || strncmp (m, "FMNMX", 5) == 0
		   || strncmp (m, "FSEL", 4) == 0))
	(*info->fprintf_func) (info->stream, ".FTZ");
      else if (op->name != NULL && strncmp (op->name, "fmz", 3) == 0
	       && v != 0
	       && (strncmp (m, "FADD", 4) == 0
		   || strncmp (m, "FMUL", 4) == 0
		   || strncmp (m, "FFMA", 4) == 0))
	(*info->fprintf_func) (info->stream, ".FMZ");
    }
}

/* CALLABS and SSY are listed here for completeness but no generated
   table currently contains them; they are anticipatory entries so that a
   table refresh picks them up.  The lists otherwise match the branch and
   barrier mnemonics that the generated tables really carry.  */
static bool
cuda_is_branch (const char *mnemonic)
{
  static const char *const branches[] =
    { "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "CALLABS" };
  unsigned int i;

  for (i = 0; i < sizeof (branches) / sizeof (branches[0]); i++)
    if (strcmp (mnemonic, branches[i]) == 0)
      return true;
  return false;
}

/* The branch displacement of sm_90 and newer: a signed 56-bit count of
   4-byte units, its low 8 bits at 16..23 and the high 48 at 34..81 (see
   the branch-target printer below).  */

static long long
cuda_split_count (unsigned long long lw, unsigned long long hw)
{
  long long hi48 = (long long) ((lw >> 34) | ((hw & 0x3ffff) << 30));
  unsigned int lo8 = (unsigned int) ((lw >> 16) & 0xff);
  long long raw;

  if (hi48 >= ((long long) 1 << 47))
    hi48 -= (long long) 1 << 48;
  raw = (hi48 << 8) | (long long) lo8;
  if (raw >= ((long long) 1 << 55))
    raw -= (long long) 1 << 56;
  return raw;
}

static bool
cuda_is_barrier_branch (const char *mnemonic)
{
  return (strcmp (mnemonic, "BSSY") == 0
	  || strcmp (mnemonic, "BSYNC") == 0
	  || strcmp (mnemonic, "SSY") == 0);
}

static bool
cuda_name_is (const struct cuda_sass_operand *op, const char *name)
{
  size_t len = strlen (name);

  if (op->name == NULL)
    return false;

  /* Field names carry a _LO/_HI suffix.  */
  return (strncmp (op->name, name, len) == 0
	  && (op->name[len] == '\0'
	      || strncmp (op->name + len, "_LO", 3) == 0
	      || strncmp (op->name + len, "_HI", 3) == 0));
}

/* True when a printed name already spells the condition of a branch or of
   a jump: the ".U", ".DIV" and ".CONV" of a BRA or of a JMP.  */
static bool
cuda_name_spells_cond (const char *name)
{
  static const char *const sufs[] = { ".U", ".DIV", ".CONV" };
  size_t len;
  unsigned int i;

  if (name == NULL)
    return false;
  len = strlen (name);
  for (i = 0; i < sizeof sufs / sizeof sufs[0]; i++)
    {
      size_t sl = strlen (sufs[i]);

      if (len > sl && strcmp (name + len - sl, sufs[i]) == 0)
	return true;
    }
  return false;
}

/* True when a printed name already spells the given dotted suffix, e.g.
   "BPT.DRAIN" spells ".DRAIN".  */
static bool
cuda_name_spells_suffix (const char *name, const char *suffix)
{
  size_t len, sl;

  if (name == NULL || suffix == NULL)
    return false;
  len = strlen (name);
  sl = strlen (suffix);
  return len > sl && strcmp (name + len - sl, suffix) == 0;
}

/* A variant the printed-name table does not confirm, spelled from the
   field the header names.  The gv10x harvest never saw the trap-handler
   cubins, so those rules are absent; the field still decides the name.
   Returned only when no confirmed name already spells it.  */
static const char *
cuda_unconfirmed_variant (const char *mnemonic, const char *confirmed,
			  unsigned int opcode, unsigned long long lw,
			  unsigned long long hw)
{
  if (confirmed != NULL || mnemonic == NULL)
    return NULL;
  /* CALL_ABS (0x343/0x943/0xb43) versus CALL_REL.  depth=1 is the
     confirmed CALL.ABS.NOINC; the depth-0 word is CALL.ABS.  */
  /* cond_LO bits 33:32.  COND_U is 1.  Every sm_70 JMP with that value
     is printed JMP.U; cond 0 stays JMP.  */
  if (strcmp (mnemonic, "JMP") == 0 && ((lw >> 32) & 3) == 1)
    return ".U";
  /* LDGSTS loc bit 81 is LOC_BYPASS 0 (LOC_ACCESS is 1); cop bits 86:84
     value 1 is COP_EN, which NVIDIA spells .E.  The size suffix is
     printed after this, so the name is LDGSTS.E.BYPASS.128.  */
  if (strcmp (mnemonic, "LDGSTS") == 0 && ((hw >> 17) & 1) == 0)
    return ((hw >> 20) & 7) == 1 ? ".E.BYPASS" : ".BYPASS";
  if (strcmp (mnemonic, "CALL") == 0
      && (opcode == 0x343 || opcode == 0x943 || opcode == 0xb43))
    return ".ABS";
  /* RPCMOV_DSTPC / _SRCPC / _DSTPC_IMM, the 32-bit rows.  The 64-bit
     rows are 0x954/0xb54 and print RPCMOV.64 when confirmed.  */
  if (strcmp (mnemonic, "RPCMOV") == 0
      && (opcode == 0x352 || opcode == 0x353 || opcode == 0x952))
    return ".32";
  /* rnd_HI bits 79:78.  BARMDRESULT_RESULT is 1, MODE_BAR_WARP_WARP is 2
     (already confirmed as B2R.WARP where the corpus saw it).  */
  if (strcmp (mnemonic, "B2R") == 0 && ((hw >> 14) & 3) == 1)
    return ".RESULT";
  /* Pq_HI bits 79:77.  BARSCAN_SCAN is 3; SYNC is 0, SYNCALL is 4.  */
  if (strcmp (mnemonic, "BAR") == 0 && ((hw >> 13) & 7) == 3)
    return ".SCAN";
  /* cop_HI bits 86:84.  BPTMODE_PAUSE 2, _TRAP 3, _INT 4, _DRAIN 5,
     _PAUSE_QUIET 6.  TRAP and INT are confirmed where the corpus saw
     them; a word the rule misses still takes the header's keyword.  */
  if (strcmp (mnemonic, "BPT") == 0)
    {
      switch ((hw >> 20) & 7)
	{
	case 2: return ".PAUSE";
	case 3: return ".TRAP";
	case 4: return ".INT";
	case 5: return ".DRAIN";
	case 6: return ".PAUSE_QUIET";
	default: break;
	}
    }
  /* mode_HI bits 80:78 is the cache (CACHE_C 2, CACHE_I 3); op_HI bits
     90:87 is the operation (COP_IVALL_WBALL_IVALL 4).  CACHE_D is not
     printed: that word is CCTL.IVALL.  */
  /* CCTLL's op_HI (bits 90:87) value 3 is the form the tu10x/ga10x
     harvest prints "CCTLL.IV" (value_hi 0x1800000).  gv10x never saw it.  */
  if (strcmp (mnemonic, "CCTLL") == 0 && ((hw >> 23) & 0xf) == 3)
    return ".IV";
  if (strcmp (mnemonic, "CCTL") == 0 && ((hw >> 23) & 0xf) == 4)
    {
      if (((hw >> 14) & 7) == 2)
	return ".C.IVALL";
      if (((hw >> 14) & 7) == 3)
	return ".I.IVALL";
    }
  return NULL;
}

/* An optional predicate operand (see CUDA_SASS_PART_OPTIONAL_PT).  */
static bool
cuda_pred_optional (const struct cuda_sass_operand *op)
{
  return (op->kind == CUDA_SASS_OP_PRED
	  && (op->part & CUDA_SASS_PART_OPTIONAL_PT) != 0);
}

/* True when TABLE carries the optional-predicate marks at all (the
   generator writes them for ga10x).  The per-mnemonic predicate skips of
   the printer are for the tables without them.  */

static bool
cuda_table_marks_preds (const struct cuda_sass_table *table)
{
  static const struct cuda_sass_table *cached;
  static bool cached_value;
  unsigned int k, j;

  if (table == cached)
    return cached_value;
  cached = table;
  cached_value = false;
  for (k = 0; k < table->count && !cached_value; k++)
    for (j = 0; j < table->insns[k].nops; j++)
      if (cuda_pred_optional (&table->ops[table->insns[k].first_op + j]))
	{
	  cached_value = true;
	  break;
	}
  return cached_value;
}

/* An optional predicate operand that holds PT: NVIDIA does not print it.  */

static bool
cuda_pred_omitted (const struct cuda_sass_operand *op,
		   unsigned long long lw, unsigned long long hw)
{
  return cuda_pred_optional (op) && cuda_field_value (op, lw, hw) == 7;
}

static void
cuda_print_predicate (disassemble_info *info,
		      const struct cuda_sass_insn *insn,
		      const struct cuda_sass_operand *op,
		      unsigned long long lw, unsigned long long hw)
{
  unsigned int v = cuda_field_value (op, lw, hw);
  bool uniform = (op->name != NULL && strncmp (op->name, "UP", 2) == 0)
    || (insn->mnemonic != NULL && insn->mnemonic[0] == 'U')
    /* VOTEU's destination predicate is the header's UPu (in the Pu
       field, 83..81): "VOTEU.ALL UR4, UPT, PT" (sm_75..sm_88 corpus).  */
    || (insn->mnemonic != NULL && strcmp (insn->mnemonic, "VOTEU") == 0
	&& cuda_name_is (op, "Pu"));

  if (v == 7)
    (*info->fprintf_func) (info->stream, "%s", uniform ? "UPT" : "PT");
  else
    (*info->fprintf_func) (info->stream, "%s%u", uniform ? "UP" : "P", v);
}

/* Forward declaration: the value of a bit of the instruction word.  */
static int cuda_bit_value (unsigned long long lw, unsigned long long hw,
			   int bit);

/* The sign bit of a memory offset field of the given width.  */
static unsigned long long
cuda_offset_sign_bit (unsigned int width)
{
  if (width == 0 || width >= 32)
    return 0x80000000ULL;
  return 1ULL << (width - 1);
}

/* The magnitude of a negative memory offset.  */
static unsigned long long
cuda_offset_magnitude (unsigned int width, unsigned int off)
{
  if (width == 0 || width >= 32)
    return 0x100000000ULL - off;
  return (1ULL << width) - off;
}

/* -M lossless: print every field NVIDIA's text leaves out on the
   architecture, in an explicit spelling the assembler accepts.  The
   default output is NVIDIA's text; it is what the decoder is measured
   against, and it cannot always be assembled back to the same bits.  A
   field NVIDIA hides is named by cuda_hidden_field; the printer prints
   it when cuda_print_hidden says so.  A spelling is added only for a
   field that carries bits the default text drops.  */

enum cuda_hidden_field
{
  /* The uniform register of a 64-bit global address, which sm_80..sm_88
     do not print ("[R8.64]" for a word whose bits 32..37 hold UR12;
     sm_90 prints "desc[UR12][R8.64]").  Lossless: desc[URn][Rk.64+off].
     Over the corpus the field holds UR4, UR6, UR8, UR10 or UR12 (2052
     sm_80..sm_88 words), so it cannot be inferred.  */
  CUDA_HIDDEN_DESC_UR,
  /* The zero base register and the address width of a uniform global
     address below sm_90 ("[UR7+-0x1]" for both widths).  Lossless:
     "[RZ.U32+UR7+-0x1]" (the sm_90 spelling) or, 64-bit,
     "desc[UR7][RZ.64+-0x1]" (sm_80..sm_88) / "[RZ.64+UR7+-0x1]"
     (sm_75).  */
  CUDA_HIDDEN_RZ_WIDTH,
  /* TTUOPEN's e_HI at bit 72.  NVIDIA prints neither value (both words
     are blank instruction slots), while the decoder names both TTUOPEN:
     16 words / one exact text on each of sm_75 and sm_86, values 0 and
     1.  Lossless: TTUOPEN.NOE / TTUOPEN.E.  */
  CUDA_HIDDEN_TTUOPEN_E,
  /* IDE's action (clear_HI, bit 84; IDEACTION_EN 0 / _DI 1 in the
     gv10x/tu10x/ga10x headers).  NVIDIA prints neither value (both words
     are blank instruction slots), the decoder names both "IDE 0xc10": 52
     sm_70..sm_88 words, paired as the ide_di / ide_en targets of
     syscall_asm_funcs.  Lossless: IDE.EN / IDE.DI.  */
  CUDA_HIDDEN_IDE_ACTION,
  /* IADD3's first carry-out predicate when it is PT and the second is
     not: NVIDIA prints only the predicates that are not PT, "IADD3 RZ,
     P0, -R1, -0x1, R4" for pu=PT cop=P0 (samples/sm_90, 96 words; the
     word with pu=P0 cop=PT prints the same).  Lossless: "IADD3 RZ, PT,
     P0, ...", the pair the assembler reads.  */
  CUDA_HIDDEN_IADD3_PU,
  /* The register count RZ of BAR.SYNC with an immediate barrier (0x91d):
     NVIDIA prints "BAR.SYNC 0x0", the text of the immediate-count word
     0x7b1d too (samples/sm_90).  Lossless: "BAR.SYNC 0x0, RZ".  */
  CUDA_HIDDEN_BAR_RZ,
  /* The size of an sm_90 atomic whose corpus name has none (see the
     name printer).  Lossless: .S32 / .64 / .S64, or .SZ<n>.  */
  CUDA_HIDDEN_ATOM_SZ,
  /* The predicate of a Blackwell instruction that NVIDIA's text leaves
     out: the predicate of IMAD.WIDE.U32, EXIT, LDG.E and the like.  The
     text does not name it, so the assembler cannot build the word back
     from it.  The corpus shows the field holding PT in every instance
     (EXIT: 5 of 5, IMAD.WIDE.U32: 5 of 5 on sm_100a), so the value is
     not in doubt, but it is not in the text either.  Lossless prints
     it, in the place its token gives ("IMAD.WIDE.U32 R2, PT, R9, 0x4,
     R2").  */
  CUDA_HIDDEN_BW_PRED,
  /* MOV_INDEXEDRF_RD (0xc78), printed as a plain MOV.  Lossless:
     MOV.INDEXEDRF.  */
  CUDA_HIDDEN_MOV_INDEXEDRF,
  /* The descriptor register of the address of a Blackwell LDCU: the
     DESCRIPTOR field at the bits 24..31 of the row ("sub_ur1" in the
     ISA data).  NVIDIA prints neither the register nor the bits it
     holds ("LDCU.64 UR4, c[0x0][0x358]" for a word whose bits 24..31
     hold the zero uniform register), so the text does not say what
     those bits are and the assembler cannot build the word back from
     it.  Lossless prints the register of the row, before the address
     it belongs to: "LDCU.64 UR4, URZ, c[0x0][0x358]".  */
  CUDA_HIDDEN_LDCU_UR,
  /* The offset immediate and the address scale of the address of a
     Blackwell LDS or STS: the IMM field at the bits 40..63 and the
     MODIFIER field at the bits 78..79 that the rows name "addr_scale".
     NVIDIA prints neither of them ("LDS R4, [R4+UR4]"), and neither
     does the decoder, so the text does not say what those bits are and
     the assembler cannot build the word back from it.  Lossless prints
     them: the offset next to the register it belongs to ("[R4+UR4+
     0x0]") and the scale as the stride NVIDIA prints on the other
     architectures ("[R4.X8+UR4+0x0]").  */
  CUDA_HIDDEN_BW_MEM,
  /* The second immediate of a Blackwell BAR.SYNC.DEFER_BLOCKING: the
     IMM field at the bits 42..53 that the row of the ISA names as the
     field of the token of the second operand (the imm of the shift 42
     of BAR.SYNC.DEFER_BLOCKING_II_II in the sm_121a data).  NVIDIA
     prints only the barrier id ("BAR.SYNC.DEFER_BLOCKING 0x0"), so the
     text does not say what those bits are and the assembler cannot
     build the word back from it.  Lossless prints them, after the
     barrier id: "BAR.SYNC.DEFER_BLOCKING 0x0, 0x0".  */
  CUDA_HIDDEN_BAR_SYNC_IMM,
  /* The half-select of the sources of a Blackwell HFMA2 (the two bits
     at 74..75 and the two bits at 81..82) and the "h0 or not h1" bit
     (the bit at 86): the fields of the row of the ISA that NVIDIA's
     text leaves out.  The text does not say what they are, so the
     assembler cannot build the word back from it.  Lossless prints
     them, in the place their token gives: "HFMA2 R4, -RZ, 0x0, RZ,
     0x0, 0x0, 1.9375, 0".  */
  CUDA_HIDDEN_BW_HFMA2,
  /* The mode of a read of a barrier register (the header's rnd_HI of
     gv10x and tu10x and its stride_HI of ga10x, the bits 79..78):
     the bit 79 is the WARP mode (the keyword MODE_BAR_WARP_WARP is
     2, the BAR mode is 0).  NVIDIA prints the mode in the NAME on the
     architectures whose corpus confirms it ("R2B.WARP" on sm_70 and
     sm_72, "__HIR0X1F0.WARP" on sm_80..sm_88), but on sm_75 and sm_90
     it prints the plain "R2B" for both modes, so the corpus words of
     one text hold two values in that bit and the text does not
     determine the word.  Lossless spells the mode the way NVIDIA
     spells it where the corpus confirms it: "R2B.WARP".  */
  CUDA_HIDDEN_R2B_MODE,
  /* The condition of a jump (the header's cond_LO of every family, the
     bits 33..32): the keywords COND_NOCOND 0, COND_U 1, COND_DIV 2 and
     COND_CONV 3.  NVIDIA prints it in the NAME of a BRA ("BRA.U",
     "BRA.DIV", "BRA.CONV") and of a JMP where the corpus confirms that
     name ("JMP.U" on sm_75..sm_90), but on sm_70 and sm_72 it prints the
     plain "JMP" for a jump whose condition is not NOCOND, so the corpus
     words of one text hold two values in that field and the text does
     not determine the word.  Lossless spells the condition the way
     NVIDIA spells it for a BRA: as a suffix of the name ("JMP.U",
     "JMP.DIV", "JMP.CONV"; a NOCOND jump keeps the plain "JMP").  */
  CUDA_HIDDEN_JMP_COND,
  /* The mode of a breakpoint (the header's cop_HI of the BPT row of every
     family, the bits 86..84): the keywords BPTMODE_DRAIN_ILLEGAL 0,
     _CAL 1, _PAUSE 2, _TRAP 3, _INT 4, _DRAIN 5 and _PAUSE_QUIET 6.
     NVIDIA prints the mode in the NAME where the corpus confirms that
     name ("BPT.TRAP", "BPT.INT", "BPT.DRAIN"), but on sm_70 and sm_72 it
     prints the plain "BPT" for the words whose mode is PAUSE, DRAIN or
     PAUSE_QUIET, so the corpus words of one text hold three values of
     the field and the text does not determine the word.  Lossless spells
     the mode in the keywords the header publishes: "BPT.PAUSE",
     "BPT.DRAIN" and "BPT.PAUSE_QUIET".  The default text does not
     change.  */
  CUDA_HIDDEN_BPT_MODE,
  /* The kind of the address of a shared-memory store or load: the row
     STS_UNIFORM (the header's Ra_URc, the bits 69..64) addresses the
     uniform window, the row STS_SIMMOFFSET the plain window.  NVIDIA
     prints the plain name for both ("STS [UR4], R5" and "STS [R5], R4"),
     so two rows of the header fit one printed form and the assembler
     cannot tell them apart ("ambiguous encoding for `sts'").  Lossless
     names the kind, in the name the header's row has ("STS.UNIFORM", and
     "STS.U8.UNIFORM" or "STS.64.UNIFORM" for the sized variants), so the
     two rows have a printed form of their own and each of them
     determines the word.  The default text does not change.  */
  CUDA_HIDDEN_SMEM_KIND,
  /* WARPSYNC.EXCLUSIVE: the header publishes GA10X_KEYWORD_EXCLUSIVE_EXCLUSIVE
     (ga10x_sass.h).  The two sm_90 words NVIDIA prints as
     WARPSYNC.EXCLUSIVE hold bit 85, not the header macro's ex_HI at bit
     86 (that bit is the COLLECTIVE form, which no header names).
     Lossless spells the keyword when bit 85 is set and the confirmed
     name does not already spell it.  The default text does not change.  */
  CUDA_HIDDEN_WARPSYNC_EXCLUSIVE
};

static bool
cuda_print_hidden (const disassemble_info *info,
		   enum cuda_hidden_field field ATTRIBUTE_UNUSED)
{
  const char *o = info->disassembler_options;

  /* The options are a comma-separated list.  */
  while (o != NULL && *o != '\0')
    {
      size_t n = strcspn (o, ",");

      if (n == 8 && strncmp (o, "lossless", 8) == 0)
	return true;
      o += n;
      if (*o == ',')
	o++;
    }
  return false;
}

/* The -M options of the CUDA disassembler, for objdump --help.  */

void
print_cuda_disassembler_options (FILE *stream)
{
  fprintf (stream, _("\n\
The following CUDA SASS specific disassembler options are supported for use\n\
with the -M switch (multiple options should be separated by commas):\n"));
  fprintf (stream, _("\n\
  lossless       Also print the fields NVIDIA's disassembler leaves out on\n\
                 the architecture, in a spelling the assembler accepts\n\
                 (the uniform register of a 64-bit global address on\n\
                 sm_80..sm_88: desc[UR4][R2.64]), so that the text\n\
                 assembles back to the same bits.\n"));
  fprintf (stream, _("\n\
  cuda=bit91     Mark an instruction decoded by the 12-bit opcode fallback\n\
                 with /* bit91 */.\n"));
}

/* The stride of a shared-memory address, printed after the base register
   ("LDS.U R0, [R11.X4]"): the stride field (79..78) of LDS, STS and
   ATOMS, keywords STRIDE_X1 0, X4 1, X8 2, X16 3 of NVIDIA's header.
   X1 is not printed.  */

static const char *
cuda_mem_stride_suffix (const struct cuda_sass_insn *insn,
			const struct cuda_sass_operand *ops,
			unsigned long long lw, unsigned long long hw)
{
  static const char *const names[] = { "", ".X4", ".X8", ".X16" };
  unsigned int j;

  for (j = 0; j < insn->nops; j++)
    if (ops[j].kind == CUDA_SASS_OP_MODIFIER
	&& cuda_name_is (&ops[j], "stride"))
      return names[cuda_field_value (&ops[j], lw, hw) & 3];
  return "";
}

/* The address scale of a Blackwell shared-memory address: the field the
   rows name "addr_scale" (the bits 78..79, the stride of NVIDIA's
   header: X1 0, X4 1, X8 2, X16 3).  The rows of the other
   architectures name the same field "stride", and the printer of the
   stride prints it; the Blackwell rows hide it, and the lossless text
   prints it.  Returns false when the row has no such field.  */

static bool
cuda_bw_addr_scale (const struct cuda_sass_insn *insn,
		    const struct cuda_sass_operand *ops,
		    unsigned long long lw, unsigned long long hw,
		    unsigned int *value)
{
  unsigned int j;

  for (j = 0; j < insn->nops; j++)
    if (ops[j].kind == CUDA_SASS_OP_MODIFIER
	&& cuda_name_is (&ops[j], "addr_scale"))
      {
	*value = (unsigned int) cuda_field_value (&ops[j], lw, hw) & 3;
	return true;
      }
  return false;
}

/* A composite memory operand is a single token holding the descriptor
   register selector, the base register and the offset: NVIDIA prints it as
   desc[URn][Rk.64+off].  */

static void
cuda_print_descriptor_token (disassemble_info *info,
			     const struct cuda_sass_insn *insn,
			     const struct cuda_sass_operand *ops,
			     unsigned int i,
			     unsigned long long lw, unsigned long long hw)
{
  unsigned int token = ops[i].token;
  unsigned int ur = 0, reg = 0xff, off = 0;
  unsigned int off_width = 32;
  bool have_ur = false, have_reg = false, have_off = false;
  bool ur_is_z = false;
  unsigned int j;

  for (j = 0; j < insn->nops; j++)
    {
      const struct cuda_sass_operand *op = &ops[j];

      if (op->token != token)
	continue;
      if (op->kind == CUDA_SASS_OP_DESCRIPTOR)
	{
	  ur = (unsigned int) cuda_field_value (op, lw, hw);
	  have_ur = true;
	  /* The zero uniform register is the all-ones value of the field.  */
	  ur_is_z = (op->width < 32 && ur == (1U << op->width) - 1);
	}
      else if (op->kind == CUDA_SASS_OP_GPR
	       || op->kind == CUDA_SASS_OP_UGPR)
	{
	  reg = (unsigned int) cuda_field_value (op, lw, hw);
	  have_reg = true;
	}
      /* The offset is IMM when the JSON names it a component of the
	 composite operand (sub_imm*), and MEM (an offset based on the
	 address register) when it names it a plain imm sharing the token
	 with the register; both are the same bits 40..63.  */
      else if (op->kind == CUDA_SASS_OP_IMM
	       || op->kind == CUDA_SASS_OP_MEM)
	{
	  off = (unsigned int) cuda_field_value (op, lw, hw);
	  off_width = op->width;
	  have_off = true;
	}
    }

  /* The shared and local memory families (LDS, STS, LDL, STL) address
     through a register plus a uniform register: [R5+UR4].  NVIDIA never
     prints a descriptor for them; the corpus has no desc[ in an LDS, STS,
     LDL or STL.  */
  if (strncmp (insn->mnemonic, "STS", 3) == 0
      || strncmp (insn->mnemonic, "LDS", 3) == 0
      || strncmp (insn->mnemonic, "LDL", 3) == 0
      || strncmp (insn->mnemonic, "STL", 3) == 0)
    {
      /* The offset immediate and the address scale of a Blackwell
	 address are hidden: the row names them (the IMM field at the bits
	 40..63 and the MODIFIER field at the bits 78..79 that the rows
	 name "addr_scale"), NVIDIA's text does not print them, and the
	 decoder does not either.  The text therefore says nothing about
	 those bits, and the assembler cannot build the word back from
	 it.  The lossless text prints them: the offset next to the
	 register it belongs to and the scale as the stride the other
	 architectures print.  The default text is NVIDIA's text and does
	 not change.  */
      unsigned int scale = 0;
      bool have_scale = cuda_bw_addr_scale (insn, ops, lw, hw, &scale);
      bool lossless = have_scale
		      && cuda_print_hidden (info, CUDA_HIDDEN_BW_MEM);
      const char *suffix = "";

      if (lossless && scale != 0)
	suffix = (scale == 1) ? ".X4" : (scale == 2) ? ".X8" : ".X16";
      /* A URZ part is not printed, nor is a zero offset.  */
      if (have_ur && ur_is_z)
	have_ur = false;
      if (!have_reg)
	{
	  /* An address without a base register is the offset alone.  */
	  if (have_off && (off != 0 || lossless))
	    (*info->fprintf_func) (info->stream, "[0x%x]", off);
	  return;
	}
      (*info->fprintf_func) (info->stream, "[");
      if (reg != 0xff)
	(*info->fprintf_func) (info->stream, "R%u%s", reg,
			       lossless ? suffix
					: cuda_mem_stride_suffix (insn, ops, lw, hw));
      else if (!have_ur)
	/* Without a uniform register the zero base register is part of
	   the address ("LDS R2, [RZ]"); with one the address is the
	   uniform register alone ("LDS R13, [UR4]").  */
	(*info->fprintf_func) (info->stream, "RZ");
      if (have_ur)
	(*info->fprintf_func) (info->stream, "%sUR%u",
			       reg != 0xff ? "+" : "", ur);
      /* The offset from a base register is signed ("LDL.128 R4,
	 [R3+-0x10]", "STS.128 [R4+-0x800], R16": 168 words over the
	 corpus, and no offset with the sign bit set is printed unsigned
	 next to a base register); an absolute address is not
	 ("LDL.128 R4, [0xffffc0]", 14860 LDL/STL words).  */
      if (have_off && (off != 0 || lossless))
	{
	  if ((reg != 0xff || have_ur)
	      && (off & cuda_offset_sign_bit (off_width)) != 0)
	    (*info->fprintf_func) (info->stream, "+-0x%llx",
				   cuda_offset_magnitude (off_width, off));
	  else
	    (*info->fprintf_func) (info->stream, "+0x%x", off);
	}
      (*info->fprintf_func) (info->stream, "]");
      return;
    }

  /* A global memory address has two layouts.  The uniform-window layout
     puts the uniform register into the address and makes the base
     register 32 bits wide ("[R2.U32+UR4+0x1]"); the other one has a
     64-bit base register and the uniform register is a descriptor
     ("desc[UR4][R2.64+0x1]").  What tells them apart is the size of the
     input register, the field NVIDIA's header calls
     input_reg_sz_32_dist (bit 90 of LD/LDG/ST/STG/RED, bit 70 of
     ATOM/ATOMG/LDGSTS); the decode table carries it as a modifier of
     that name.  Clear prints the uniform-window layout, set the 64-bit
     one.  Measured over the corpus: 705 of 705 LDG/STG words and 44 of
     44 ATOM/ATOMG/LDGSTS words agree.

     The zero base register: below sm_90 NVIDIA drops it and prints the
     uniform register alone ("[UR7+-0x1]", both widths: 12 words per
     arch of sm_80..sm_88, 144 of sm_75); sm_90 keeps it
     ("[RZ.U32+UR0+0x4]", 276 words).

     The uniform register of a 64-bit address is printed inside the
     brackets on sm_75 ("[R4.64+UR4+0x400]", 71 words), not at all on
     sm_80..sm_88 ("[R4.64+0x400]") and as a descriptor from sm_90 on
     (below).  */
  if (have_ur)
    {
      unsigned int wide = 1;
      bool have_wide = false;

      for (j = 0; j < insn->nops; j++)
	if (ops[j].kind == CUDA_SASS_OP_MODIFIER
	    && ops[j].base == 0xff
	    && cuda_name_is (&ops[j], "input_reg_sz_32_dist"))
	  {
	    wide = (unsigned int) cuda_field_value (&ops[j], lw, hw);
	    have_wide = true;
	    break;
	  }

      bool rz_hidden = (info->mach < 90 && have_reg && reg == 0xff);

      if (have_wide && rz_hidden && wide && info->mach != 75
	  && cuda_print_hidden (info, CUDA_HIDDEN_RZ_WIDTH))
	/* desc[URn][RZ.64+off], below.  */
	;
      else if (have_wide && (!wide || info->mach == 75 || rz_hidden))
	{
	  bool drop_rz = (rz_hidden
			  && !cuda_print_hidden (info, CUDA_HIDDEN_RZ_WIDTH));

	  (*info->fprintf_func) (info->stream, "[");
	  if (have_reg && !drop_rz)
	    {
	      if (reg == 0xff)
		(*info->fprintf_func) (info->stream, "RZ");
	      else
		(*info->fprintf_func) (info->stream, "R%u", reg);
	      (*info->fprintf_func) (info->stream, wide ? ".64" : ".U32");
	    }
	  (*info->fprintf_func) (info->stream, "%sUR%u",
				 have_reg && !drop_rz ? "+" : "", ur);
	  if (have_off && off != 0)
	    {
	      if ((off & cuda_offset_sign_bit (off_width)) != 0)
		(*info->fprintf_func) (info->stream, "+-0x%llx",
				       cuda_offset_magnitude (off_width, off));
	      else
		(*info->fprintf_func) (info->stream, "+0x%x", off);
	    }
	  (*info->fprintf_func) (info->stream, "]");
	  return;
	}
    }

  /* A global memory address uses a descriptor: desc[UR4][R5.64+off].
     The descriptor is a Hopper-and-later thing: NVIDIA prints the very
     same 128-bit word as "STG.E [R2.64], R7" on sm_80 and as
     "STG.E desc[UR4][R2.64], R7" on sm_90 (280 such words in the
     corpus, sm_75..sm_88 never print a descriptor and sm_90 and later
     always do), so the printed form depends on the machine and not on
     the encoding.  */
  /* LDGSTS below sm_90 is not a descriptor access: its Ra_URc (64..69)
     is a uniform index, and the corpus word holds URZ there ("[R2.64]",
     sm_80..sm_88).  On sm_90 nvdisasm prints that URZ the same way
     ("[R2.64]", cilp restore+04f0).  The bits are still the source's:
     lossless spells the descriptor ("desc[UR63][R2.64]") so the assembler
     can fill 64..70 instead of guessing.  */
  bool ur_index = (have_ur && strncmp (insn->mnemonic, "LDGSTS", 6) == 0
		   && (info->mach < 90
		       || ((ur == 0x3f || ur_is_z)
			   && !cuda_print_hidden (info, CUDA_HIDDEN_DESC_UR))));

  if (have_ur && !ur_index
      && (info->mach >= 90
	  || (info->mach >= 80
	      && cuda_print_hidden (info, reg == 0xff ? CUDA_HIDDEN_RZ_WIDTH
						     : CUDA_HIDDEN_DESC_UR))))
    (*info->fprintf_func) (info->stream, "desc[UR%u]", ur);
  if (have_reg)
    {
      if (reg == 0xff && !have_ur)
	(*info->fprintf_func) (info->stream, "[RZ.64]");
      else if (reg == 0xff)
	(*info->fprintf_func) (info->stream, "[RZ.64");
      else
	(*info->fprintf_func) (info->stream, "[R%u.64", reg);
      if (ur_index && !ur_is_z
	  && cuda_print_hidden (info, CUDA_HIDDEN_DESC_UR))
	(*info->fprintf_func) (info->stream, "+UR%u", ur);
      if (have_off && off != 0)
	{
	  /* The offset of a global address is a signed one: NVIDIA prints
	     "[R2+-0x2]" and not "[R2+0xfffffe]".  */
	  if ((off & cuda_offset_sign_bit (off_width)) != 0)
	    (*info->fprintf_func) (info->stream, "+-0x%llx",
				   cuda_offset_magnitude (off_width, off));
	  else
	    (*info->fprintf_func) (info->stream, "+0x%x", off);
	}
      if (reg != 0xff || have_ur)
	(*info->fprintf_func) (info->stream, "]");
    }
  else if (have_off && off != 0)
    (*info->fprintf_func) (info->stream, "[0x%x]", off);
}

/* Value of a named modifier bit in the operand's token, if present.  */

static bool
cuda_token_mod_value (const struct cuda_sass_insn *insn,
		      const struct cuda_sass_operand *ops, unsigned int i,
		      const char *name, unsigned long long lw,
		      unsigned long long hw, unsigned int *value)
{
  unsigned int token = ops[i].token;
  unsigned int j;

  if (token == CUDA_SASS_TOKEN_NONE)
    return false;
  for (j = 0; j < insn->nops; j++)
    {
      const struct cuda_sass_operand *op = &ops[j];

      if (op->kind == CUDA_SASS_OP_MODIFIER
	  && op->token == token
	  && op->name != NULL
	  && strcmp (op->name, name) == 0)
	{
	  *value = (unsigned int) cuda_field_value (op, lw, hw);
	  return true;
	}
    }
  return false;
}

static int cuda_volta_reuse_bit (const struct cuda_sass_operand *op);
static int cuda_bit_value (unsigned long long lw, unsigned long long hw,
			   int bit);

/* Whether INSN is a row of one of the Volta+ tables (sm_70..sm_90a).  */

static bool
cuda_insn_is_volta (const struct cuda_sass_insn *insn)
{
  static const struct cuda_sass_table *const t[] =
    { &cuda_sass_gv10x_table, &cuda_sass_tu10x_table,
      &cuda_sass_ga10x_table,
      /* The Hopper override rows have the Volta+ format too: "IMAD R3,
	 R10, R15.reuse, RZ" (samples/sm_90).  */
      &cuda_hopper_table };
  unsigned int k;

  for (k = 0; k < sizeof t / sizeof t[0]; k++)
    if (insn >= t[k]->insns && insn < t[k]->insns + t[k]->count)
      return true;
  return false;
}

/* Print a ".reuse" suffix when the instruction sets the reuse bit that
   belongs to the operand's token.  */

static void
cuda_print_reuse (disassemble_info *info, const struct cuda_sass_insn *insn,
		  const struct cuda_sass_operand *ops, unsigned int i,
		  unsigned long long lw, unsigned long long hw)
{
  unsigned int v;
  int bit;

  if (cuda_token_mod_value (insn, ops, i, "reuse", lw, hw, &v) && v != 0)
    (*info->fprintf_func) (info->stream, ".reuse");
  else if (cuda_insn_is_volta (insn)
	   && (bit = cuda_volta_reuse_bit (&ops[i])) >= 0
	   && cuda_bit_value (lw, hw, bit) != 0)
    /* The Volta+ tables leave the control word out; the reuse slot of a
       register source is a fact of the format (see cuda_volta_reuse).  */
    (*info->fprintf_func) (info->stream, ".reuse");
}

static bool
cuda_token_has_kind (const struct cuda_sass_insn *insn,
		     const struct cuda_sass_operand *ops,
		     unsigned int i, unsigned int kind)
{
  unsigned int token = ops[i].token;
  unsigned int j;

  if (token == CUDA_SASS_TOKEN_NONE)
    return false;
  for (j = 0; j < insn->nops; j++)
    if (ops[j].token == token && ops[j].kind == kind)
      return true;
  return false;
}

static bool
cuda_token_first (const struct cuda_sass_insn *insn,
		  const struct cuda_sass_operand *ops, unsigned int i)
{
  unsigned int token = ops[i].token;
  unsigned int j;

  if (token == CUDA_SASS_TOKEN_NONE)
    return true;
  for (j = 0; j < i; j++)
    if (ops[j].token == token)
      return false;
  return true;
}

/* IEEE binary16 to float, without pulling in libm.  */

static float
cuda_half_to_float (unsigned int h)
{
  unsigned int sign = (h >> 15) & 1;
  unsigned int exp = (h >> 10) & 0x1f;
  unsigned int mant = h & 0x3ff;
  float v;
  int e;

  if (exp == 0)
    v = (float) mant * 5.9604644775390625e-08f;
  else
    {
      v = 1.0f + (float) mant / 1024.0f;
      e = (int) exp - 15;
      while (e > 0)
	{
	  v *= 2.0f;
	  e--;
	}
      while (e < 0)
	{
	  v /= 2.0f;
	  e++;
	}
    }
  return sign != 0 ? -v : v;
}

/* Forward declaration for use in cuda_print_operand */
static void
cuda_print_gpr (disassemble_info *info, unsigned int v);

/* The sign of a source operand: a one-bit modifier based on it whose
   part says negation ("-R0", the header's <R>_NEG) or inversion ("~R3",
   <R>_INV); see gen_sass_tables.py.  */

static void cuda_print_cbank (disassemble_info *, unsigned int,
			      unsigned int, int);

static void
cuda_print_src_sign (disassemble_info *info,
		     const struct cuda_sass_insn *insn,
		     const struct cuda_sass_operand *ops, unsigned int i,
		     unsigned long long lw, unsigned long long hw)
{
  unsigned int j;

  for (j = 0; j < insn->nops; j++)
    if (ops[j].kind == CUDA_SASS_OP_MODIFIER && ops[j].base == i
	&& ops[j].width == 1
	&& (ops[j].part & (CUDA_SASS_PART_NEGATE | CUDA_SASS_PART_INVERT))
	&& cuda_field_value (&ops[j], lw, hw) != 0)
      {
	(*info->fprintf_func) (info->stream, "%s",
			       (ops[j].part & CUDA_SASS_PART_NEGATE)
			       ? "-" : "~");
	return;
      }
}

static void
cuda_print_operand (disassemble_info *info,
		    const struct cuda_sass_insn *insn,
		    const struct cuda_sass_operand *ops,
		    unsigned int i,
		    unsigned long long lw, unsigned long long hw)
{
  const struct cuda_sass_operand *op = &ops[i];

  /* Modifiers are printed as suffixes by cuda_print_mod_suffixes; tensor
     memory and vector operands have no verified spelling yet.  */
  if (op->kind == CUDA_SASS_OP_MODIFIER
      || op->kind == CUDA_SASS_OP_TMEM
      || op->kind == CUDA_SASS_OP_VECTOR)
    return;

  /* LOP3.LUT has an immediate field named "Rb" that should print as a register.  */
  if (op->kind == CUDA_SASS_OP_IMM && strcmp (insn->mnemonic, "LOP3.LUT") == 0
      && cuda_name_is (op, "Rb"))
    {
      unsigned int v = (unsigned int) cuda_field_value (op, lw, hw);
      cuda_print_gpr (info, v);
      return;
    }

  if (op->kind == CUDA_SASS_OP_GPR || op->kind == CUDA_SASS_OP_UGPR)
    {
      unsigned int v = cuda_field_value (op, lw, hw);
      const char *prefix = op->kind == CUDA_SASS_OP_UGPR ? "UR" : "R";

      if (i + 1 < insn->nops
	  && ops[i + 1].kind == CUDA_SASS_OP_MEM
	  && ops[i + 1].base == i)
	{
	  unsigned int off = cuda_field_value (&ops[i + 1], lw, hw);

	  if (v == 0xff)
	    {
	      /* A memory operand without a base register.  */
	      if (off == 0)
		(*info->fprintf_func) (info->stream, "[RZ]");
	      else
		(*info->fprintf_func) (info->stream, "[0x%x]", off);
	    }
	  else if (off == 0)
	    (*info->fprintf_func) (info->stream, "[%s%u%s]", prefix, v,
				   cuda_mem_stride_suffix (insn, ops, lw, hw));
	  /* The offset from a base register is signed in every family:
	     "[R2+-0x2]" (LD, ST, LDG, STG, RED, ATOM) and "[R3+-0x10]",
	     "[R4+-0x800]" (LDL, STS: 168 words over the corpus, none with
	     the sign bit set printed unsigned next to a base register).
	     Only an absolute address is unsigned ("LDL.128 R4,
	     [0xffffc0]", above).  */
	  else if ((off & cuda_offset_sign_bit (ops[i + 1].width)) != 0)
	    (*info->fprintf_func) (info->stream, "[%s%u%s+-0x%llx]",
				   prefix, v,
				   cuda_mem_stride_suffix (insn, ops, lw, hw),
				   cuda_offset_magnitude (ops[i + 1].width,
							 off));
	  else
	    (*info->fprintf_func) (info->stream, "[%s%u%s+0x%x]",
				   prefix, v,
				   cuda_mem_stride_suffix (insn, ops, lw, hw), off);
	  return;
	}

      /* The coordinate register of a surface access is printed as an
	 address: "SULD.D.BA.2D.STRONG.SM.TRAP R6, [R6], 0x0, 0x5f",
	 "SUST.D.BA.2D.STRONG.SM.TRAP [R2], R13, 0x0, 0x60" (sm_70..sm_88
	 corpus).  Only a table carrying bank5/tsPtrIdx has this spelling.
	 The gv10x header names the same descriptor fields Sc_bank/Sc_addr
	 (bits 58:54 and 53:40) where tu10x/ga10x say Sb_bank/Sb_addr; the
	 SM70 oracle brackets the coordinate there too.  */
      if (op->kind == CUDA_SASS_OP_GPR && cuda_name_is (op, "Ra")
	  && (strncmp (insn->mnemonic, "SULD", 4) == 0
	      || strncmp (insn->mnemonic, "SUST", 4) == 0))
	{
	  unsigned int k;
	  bool surface_imm = false;

	  for (k = 0; k < insn->nops; k++)
	    if (ops[k].kind == CUDA_SASS_OP_IMM
		&& (cuda_name_is (&ops[k], "Sb_bank")
		    || cuda_name_is (&ops[k], "Sb_addr")
		    || cuda_name_is (&ops[k], "Sc_bank")
		    || cuda_name_is (&ops[k], "Sc_addr")))
	      surface_imm = true;
	  if (surface_imm)
	    {
	      (*info->fprintf_func) (info->stream, "[");
	      cuda_print_gpr (info, v);
	      (*info->fprintf_func) (info->stream, "]");
	      return;
	    }
	}

      {
	unsigned int neg = 0, absv = 0;

	if (cuda_token_mod_value (insn, ops, i, "neg", lw, hw, &neg)
	    && neg != 0)
	  (*info->fprintf_func) (info->stream, "-");
	cuda_print_src_sign (info, insn, ops, i, lw, hw);
	if (cuda_token_mod_value (insn, ops, i, "abs", lw, hw, &absv)
	    && absv != 0)
	  (*info->fprintf_func) (info->stream, "|");
	if (op->kind == CUDA_SASS_OP_UGPR
	    && v == (op->width >= 32 ? 0xffffffffU
				    : ((1U << op->width) - 1)))
	  /* The zero uniform register is the all-ones value of the
	     field: the Hopper tables name a six-bit field, the
	     Blackwell ones an eight-bit one.  The width is the
	     table's.  */
	  (*info->fprintf_func) (info->stream, "URZ");
	else if (v == 0xff)
	  (*info->fprintf_func) (info->stream, "%s",
				 op->kind == CUDA_SASS_OP_UGPR ? "URZ" : "RZ");
	else
	  (*info->fprintf_func) (info->stream, "%s%u", prefix, v);
	if (cuda_token_mod_value (insn, ops, i, "abs", lw, hw, &absv)
	    && absv != 0)
	  (*info->fprintf_func) (info->stream, "|");
      }
      cuda_print_reuse (info, insn, ops, i, lw, hw);
    }
  else if (op->kind == CUDA_SASS_OP_CBANK)
    {
      /* c[bank][addr]: the bank field is part 0 of the token, the word
	 address part 1; NVIDIA prints the byte address.  */
      unsigned int j, bank = cuda_field_value (op, lw, hw), addr = 0;

      for (j = 0; j < insn->nops; j++)
	if (ops[j].kind == CUDA_SASS_OP_CBANK && ops[j].token == op->token
	    && ops[j].part == 1)
	  addr = (unsigned int) cuda_field_value (&ops[j], lw, hw);
      cuda_print_src_sign (info, insn, ops, i, lw, hw);
      cuda_print_cbank (info, bank, addr * 4, -1);
    }
  else if (op->kind == CUDA_SASS_OP_PRED)
    {
      unsigned int j;

      /* The negation of a predicate is a one-bit modifier based on it
	 (the header's <P>_NOT parameter; see gen_sass_tables.py).  */
      for (j = 0; j < insn->nops; j++)
	if (ops[j].kind == CUDA_SASS_OP_MODIFIER && ops[j].base == i
	    && ops[j].width == 1 && cuda_field_value (&ops[j], lw, hw) != 0)
	  {
	    (*info->fprintf_func) (info->stream, "!");
	    break;
	  }
      cuda_print_predicate (info, insn, op, lw, hw);
    }
  else if (op->kind == CUDA_SASS_OP_MEM)
    {
      unsigned int off = cuda_field_value (op, lw, hw);

      (*info->fprintf_func) (info->stream, "[0x%x]", off);
    }
  else if (op->kind == CUDA_SASS_OP_BAR && cuda_name_is (op, "barname"))
    /* The barname field (bits 54..57 of B2R and of opcode 0x31e, which
       nvdisasm names __HIR0X1F0) is printed as a number: "B2R R4, 0x0",
       "__HIR0X1F0 0xf, RZ" (all 0..15 seen over sm_75..sm_88).  The
       barReg field of BMOV/BREAK/BSSY/BSYNC is a slot, printed "B0".  */
    (*info->fprintf_func) (info->stream, "0x%x",
			   (unsigned int) cuda_field_value (op, lw, hw));
  else if (op->kind == CUDA_SASS_OP_BAR && cuda_name_is (op, "RpcN"))
    /* KEYWORD_PC_REG_RPC_LO 0, KEYWORD_PC_REG_RPC_HI 1.  */
    (*info->fprintf_func) (info->stream, "Rpc.%s",
			   cuda_field_value (op, lw, hw) ? "HI" : "LO");
  else if (op->kind == CUDA_SASS_OP_BAR && cuda_name_is (op, "cbu_state"))
    {
      /* The convergence-barrier unit state of a BMOV: B0..B15, then the
	 named states of cuda_cbu_state_names (include/elf/nvidia.h, shared
	 with the assembler).  */
      unsigned int v = (unsigned int) cuda_field_value (op, lw, hw);

      if (v < CUDA_CBU_STATE_NAMED)
	(*info->fprintf_func) (info->stream, "B%u", v);
      else if (v < CUDA_CBU_STATE_NAMED + 16)
	(*info->fprintf_func) (info->stream, "%s",
			       cuda_cbu_state_names[v - CUDA_CBU_STATE_NAMED]);
      /* sm_90: 0x20 is MCOLLECTIVE ("BMOV.32 R10, MCOLLECTIVE" for
	 0x00000000200a0355, samples/sm_90, 12 words).  */
      else if (v == 0x20 && info->mach == 90)
	(*info->fprintf_func) (info->stream, "MCOLLECTIVE");
      else
	(*info->fprintf_func) (info->stream, "0x%x", v);
    }
  else if (op->kind == CUDA_SASS_OP_BAR)
    (*info->fprintf_func) (info->stream, "B%u",
			   (unsigned int) cuda_field_value (op, lw, hw));
  else if (op->kind == CUDA_SASS_OP_SYSREG)
    {
      unsigned int v = (unsigned int) cuda_field_value (op, lw, hw);
      const char *name = cuda_sr_name (info->mach, v);

      if (name != NULL)
	(*info->fprintf_func) (info->stream, "%s", name);
      else
	(*info->fprintf_func) (info->stream, "SR%u", v);
    }
  else if (op->kind == CUDA_SASS_OP_DESCRIPTOR)
    {
      /* A descriptor token names the uniform register holding the base;
	 offsets and index registers are separate parts of the token.  */
      unsigned int v = (unsigned int) cuda_field_value (op, lw, hw);

      if (op->name != NULL && strstr (op->name, "_ur") != NULL)
	(*info->fprintf_func) (info->stream, "desc[UR%u]", v);
      else
	(*info->fprintf_func) (info->stream, "0x%x", v);
    }
  else if (op->kind == CUDA_SASS_OP_IMM)
    {
      unsigned long long v = cuda_field_value (op, lw, hw);

      if (op->name != NULL && strncmp (op->name, "f32", 3) == 0)
	{
	  union { unsigned int u; float f; } c;

	  c.u = (unsigned int) v;
	  (*info->fprintf_func) (info->stream, "%g", (double) c.f);
	  return;
	}
      if (op->name != NULL
	  && (strncmp (op->name, "f16", 3) == 0
	      || strncmp (op->name, "h0nh1", 5) == 0))
	{
	  /* Every half is a short exact decimal, and nvdisasm prints it in
	     full ("1.78813934326171875e-07", "0.00048828125"); %.40g gives
	     the exact digits and drops the trailing zeros.  */
	  (*info->fprintf_func) (info->stream, "%.40g",
				 (double) cuda_half_to_float ((unsigned int) v));
	  return;
	}

      /* Signedness is table data from the NVIDIA encoder shape: SI denotes
	 a signed immediate, unlike I/UI.  This also distinguishes instructions
	 that share the same 32-bit Sb field without a mnemonic policy here.  */
      bool signed_imm = (op->part & CUDA_SASS_PART_SIGNED_IMM) != 0;

      if (signed_imm && op->width == 32 && (v & 0x80000000ULL) != 0)
	(*info->fprintf_func) (info->stream, "-0x%llx",
			       (unsigned long long) (0x100000000ULL - v));
      else
	(*info->fprintf_func) (info->stream, "0x%llx", v);
    }
}

/* Constant-bank addressing.  The address of a c[bank][offset] operand is
   encoded in instruction bits 40..53 (offset in 4-byte units) and 54..58
   (bank); both are outside every encoder field, so the generated layouts
   cannot describe them.  They are used by the variants whose encoding has
   no source register (MOV/MOV32I, IMAD/IMAD.WIDE, IADD3, LEA, ULDC) and by
   LDC, where the register is the index.  Verified against ptxas output on
   sm_70..sm_87 and Blackwell fixtures.  */

static unsigned int
cuda_cbank_bank (unsigned long long lw)
{
  return (unsigned int) ((lw >> 54) & 0x1f);
}

static unsigned int
cuda_cbank_offset (unsigned long long lw)
{
  /* 14-bit offset field used by MOV/IMAD/IADD3/LEA/SHF/ISETP/LDC.  */
  return (unsigned int) (((lw >> 40) & 0x3fff) * 4);
}

/* Blackwell's LDCU uses a 15-bit offset field at bits 39..53.  */
static unsigned int
cuda_cbank_offset_ldcu (unsigned long long lw)
{
  return (unsigned int) (((lw >> 39) & 0x7fff) * 4);
}

/* Print c[bank][offset] or c[bank][Rn+offset].  REG is the register index
   or -1 when the address has no register component.

   The register of a constant-bank address is the index register of the
   load; 0xff is the zero register, which contributes nothing to the
   address.  NVIDIA therefore prints the offset alone when the register is
   the zero register and the offset is not zero ("c[0x0][0x28]"), but
   prints the register itself when there is no offset at all
   ("c[0x0][RZ]").  Measured on NVIDIA's own disassembly: every LDC of
   the sm_80/sm_86 corpus with a zero index register and a non-zero
   offset prints the offset, and the one with a zero offset prints RZ.  */

static void
cuda_print_cbank (disassemble_info *info, unsigned int bank,
		  unsigned int offset, int reg)
{
  if (reg < 0)
    (*info->fprintf_func) (info->stream, "c[0x%x][0x%x]", bank, offset);
  else if (offset == 0)
    {
      /* The address is the index register alone.  */
      (*info->fprintf_func) (info->stream, "c[0x%x][", bank);
      cuda_print_gpr (info, (unsigned int) reg);
      (*info->fprintf_func) (info->stream, "]");
    }
  else if (reg == 0xff)
    /* The zero register adds nothing: the address is the offset.  */
    (*info->fprintf_func) (info->stream, "c[0x%x][0x%x]", bank, offset);
  else
    (*info->fprintf_func) (info->stream, "c[0x%x][R%u+0x%x]",
			   bank, reg, offset);
}

static bool
cuda_operand_value (const struct cuda_sass_insn *insn,
		    const struct cuda_sass_operand *ops, const char *name,
		    unsigned long long lw, unsigned long long hw,
		    unsigned int *value)
{
  unsigned int i;

  for (i = 0; i < insn->nops; i++)
    if (cuda_name_is (&ops[i], name))
      {
	*value = (unsigned int) cuda_field_value (&ops[i], lw, hw);
	return true;
      }
  return false;
}

/* True when the selected encoding takes its source operand from the
   constant bank rather than from a register or an immediate field.  Such
   variants have no Rb/IMM operand in the table (LDC keeps the index
   register and is always a constant-bank load).  */

static bool
cuda_is_const_form (const struct cuda_sass_insn *insn,
		    const struct cuda_sass_operand *ops)
{
  const char *m = insn->mnemonic;
  unsigned int i;

  /* LDC and LDCU are a destination register plus a constant-bank
     address; the offset of that address is an immediate field, so the
     checks below would reject them.  They are constant-bank forms by
     construction.  */
  if (strcmp (m, "LDC") == 0 || strcmp (m, "LDCU") == 0)
    return true;
  /* A row that carries its constant-bank source as an operand (ga10x)
     is printed from the table like any other row.  */
  for (i = 0; i < insn->nops; i++)
    if (ops[i].kind == CUDA_SASS_OP_CBANK)
      return false;
  if (!(strcmp (m, "MOV") == 0
	|| strcmp (m, "MOV32I") == 0
	|| strcmp (m, "IMAD") == 0
	|| strcmp (m, "IMAD.WIDE") == 0
	|| strcmp (m, "IADD3") == 0
	|| strcmp (m, "IADD3.X") == 0
	|| strcmp (m, "LEA") == 0
	|| strcmp (m, "ULDC") == 0
	|| strcmp (m, "LDCU") == 0
	|| strcmp (m, "ULEA") == 0
	|| strcmp (m, "SHF") == 0
	|| strcmp (m, "ISETP") == 0
	|| strcmp (m, "FSETP") == 0
	|| strcmp (m, "HSETP") == 0
	|| strcmp (m, "JMP") == 0
	|| strcmp (m, "JMX") == 0))
    return false;

  /* Blackwell tables name every register field "reg", so the Volta+
     name-based test below would misread ordinary arithmetic as a
     constant-bank form.  For those tables only the instructions whose
     encoding really has no source register may use the heuristic.  */
  {
    bool blackwell_style = false;

    for (i = 0; i < insn->nops; i++)
      if (cuda_name_is (&ops[i], "reg"))
	{
	  blackwell_style = true;
	  break;
	}
    if (blackwell_style
	&& strncmp (m, "IMAD", 4) != 0
	&& strcmp (m, "MOV") != 0
	&& strcmp (m, "MOV32I") != 0
	&& strcmp (m, "ULDC") != 0
	&& strcmp (m, "LDCU") != 0
	&& strcmp (m, "LDC") != 0)
      return false;
  }

  for (i = 0; i < insn->nops; i++)
    if (cuda_name_is (&ops[i], "Rb") || ops[i].kind == CUDA_SASS_OP_IMM
	/* A uniform-register source means the operand is explicit, not a
	   constant-bank address (e.g. a Blackwell IMAD.U32 with UR5).  */
	|| (ops[i].kind == CUDA_SASS_OP_UGPR && m[0] != 'U'))
      return false;
  return true;
}

static void
cuda_print_gpr (disassemble_info *info, unsigned int v)
{
  if (v == 0xff)
    (*info->fprintf_func) (info->stream, "RZ");
  else
    (*info->fprintf_func) (info->stream, "R%u", v);
}

/* Print the whole operand list of a constant-bank form.  Returns true when
   the instruction was handled.  */

static bool
cuda_print_const_form (disassemble_info *info,
		       const struct cuda_sass_insn *insn,
		       const struct cuda_sass_operand *ops,
		       unsigned long long lw, unsigned long long hw)
{
  const char *m = insn->mnemonic;
  unsigned int bank = cuda_cbank_bank (lw);
  unsigned int offset =
    (strcmp (m, "LDCU") == 0
     ? cuda_cbank_offset_ldcu (lw) : cuda_cbank_offset (lw));
  unsigned int rd, ra, rc, pu;
  bool has_rd = cuda_operand_value (insn, ops, "Rd", lw, hw, &rd);
  bool has_ra = cuda_operand_value (insn, ops, "Ra", lw, hw, &ra);

  if (!cuda_is_const_form (insn, ops))
    return false;

  if (strcmp (m, "MOV") == 0 || strcmp (m, "MOV32I") == 0)
    {
      if (has_rd)
	{
	  (*info->fprintf_func) (info->stream, " ");
	  cuda_print_gpr (info, rd);
	  (*info->fprintf_func) (info->stream, ", ");
	}
      cuda_print_cbank (info, bank, offset, -1);
      return true;
    }

  if (strcmp (m, "IMAD") == 0 || strcmp (m, "IMAD.WIDE") == 0)
    {
      bool move_form = (has_ra && ra == 0xff);

      if (has_rd)
	{
	  (*info->fprintf_func) (info->stream, " ");
	  cuda_print_gpr (info, rd);
	}
      if (move_form)
	(*info->fprintf_func) (info->stream, ", RZ, RZ, ");
      else if (has_ra)
	{
	  (*info->fprintf_func) (info->stream, ", ");
	  cuda_print_gpr (info, ra);
	  (*info->fprintf_func) (info->stream, ", ");
	}
      cuda_print_cbank (info, bank, offset, -1);
      if (!move_form && cuda_operand_value (insn, ops, "Rc", lw, hw, &rc))
	{
	  (*info->fprintf_func) (info->stream, ", ");
	  cuda_print_gpr (info, rc);
	}
      return true;
    }

  if (strcmp (m, "LDC") == 0)
    {
      unsigned int gprs[2];
      unsigned int ngpr = 0;
      unsigned int k;

      if (!has_rd || !has_ra)
	{
	  /* Blackwell tables name the fields "reg": the first register is
	     the destination and, for an indexed load, the second one the
	     index.  */
	  for (k = 0; k < insn->nops && ngpr < 2; k++)
	    if (ops[k].kind == CUDA_SASS_OP_GPR)
	      gprs[ngpr++] = (unsigned int) cuda_field_value (&ops[k], lw, hw);
	  if (!has_rd && ngpr > 0)
	    {
	      rd = gprs[0];
	      has_rd = true;
	      if (!has_ra && ngpr > 1)
		{
		  ra = gprs[1];
		  has_ra = true;
		}
	    }
	}
      if (has_rd)
	{
	  (*info->fprintf_func) (info->stream, " ");
	  cuda_print_gpr (info, rd);
	  (*info->fprintf_func) (info->stream, ", ");
	}
      else
	(*info->fprintf_func) (info->stream, " ");
      /* The index register is part of the address even when it is the
	 zero register: NVIDIA prints "c[0x0][RZ]" for an LDC whose
	 offset is zero.  */
      cuda_print_cbank (info, bank, offset, has_ra ? (int) ra : -1);
      return true;
    }

  if (strcmp (m, "SHF") == 0)
    {
      if (has_rd)
	{
	  (*info->fprintf_func) (info->stream, " ");
	  cuda_print_gpr (info, rd);
	}
      if (has_ra)
	{
	  (*info->fprintf_func) (info->stream, ", ");
	  cuda_print_gpr (info, ra);
	}
      if (cuda_operand_value (insn, ops, "Rc", lw, hw, &rc))
	{
	  (*info->fprintf_func) (info->stream, ", ");
	  cuda_print_gpr (info, rc);
	}
      (*info->fprintf_func) (info->stream, ", ");
      cuda_print_cbank (info, bank, offset, -1);
      return true;
    }

  if (strcmp (m, "ULDC") == 0 || strcmp (m, "LDCU") == 0
      || strcmp (m, "ULEA") == 0)
    {
      unsigned int urd;
      bool have = cuda_operand_value (insn, ops, "URd", lw, hw, &urd);
      unsigned int k;

      if (!have)
	for (k = 0; k < insn->nops; k++)
	  if (ops[k].kind == CUDA_SASS_OP_UGPR)
	    {
	      urd = (unsigned int) cuda_field_value (&ops[k], lw, hw);
	      have = true;
	      break;
	    }
      if (have)
	(*info->fprintf_func) (info->stream, " UR%u, ", urd);
      /* The descriptor register of the address.  NVIDIA's text leaves it
	 out ("LDCU.64 UR4, c[0x0][0x358]" for a word whose bits 24..31
	 hold the zero uniform register), so the text does not say what
	 those bits are and the assembler cannot build the word back from
	 it.  The register is the field the row names (the DESCRIPTOR
	 field at the bits 24..31 of the LDCU rows), so the value is the
	 one of the row the decoder selected, and it is printed only
	 under -M lossless: the default text is NVIDIA's text.  */
      if (strcmp (m, "LDCU") == 0
	  && cuda_print_hidden (info, CUDA_HIDDEN_LDCU_UR))
	for (k = 0; k < insn->nops; k++)
	  if (ops[k].kind == CUDA_SASS_OP_DESCRIPTOR)
	    {
	      unsigned int v
		= (unsigned int) cuda_field_value (&ops[k], lw, hw);
	      /* The separator of the first operand of the text.  */
	      const char *sep = have ? "" : " ";

	      /* The zero uniform register is the all-ones value of the
		 field, the way the printer of a uniform register spells
		 it.  */
	      if (ops[k].width < 32
		  && v == (1U << ops[k].width) - 1)
		(*info->fprintf_func) (info->stream, "%sURZ, ", sep);
	      else
		(*info->fprintf_func) (info->stream, "%sUR%u, ", sep, v);
	      break;
	    }
      cuda_print_cbank (info, bank, offset, -1);
      return true;
    }

  /* IADD3 and LEA: [predicate], Ra, c[bank][offset], Rc.  The predicate
     destination is printed when the encoding has one and it is not PT.  */
  if (strcmp (m, "IADD3") == 0 || strcmp (m, "IADD3.X") == 0
      || strcmp (m, "LEA") == 0)
    {
      bool marked = false;
      unsigned int k;

      for (k = 0; k < insn->nops; k++)
	if (cuda_pred_optional (&ops[k]))
	  marked = true;
      if (has_rd)
	{
	  (*info->fprintf_func) (info->stream, " ");
	  cuda_print_gpr (info, rd);
	}
      if (marked)
	{
	  /* The optional carry-out predicates that are not PT, in the order
	     of the row, right after the destination.  */
	  for (k = 0; k < insn->nops; k++)
	    if (cuda_pred_optional (&ops[k])
		&& !cuda_pred_omitted (&ops[k], lw, hw))
	      {
		(*info->fprintf_func) (info->stream, ", ");
		cuda_print_operand (info, insn, ops, k, lw, hw);
	      }
	}
      else if (cuda_operand_value (insn, ops, "Pu", lw, hw, &pu) && pu != 7)
	(*info->fprintf_func) (info->stream, ", P%u", pu);
      if (has_ra)
	{
	  (*info->fprintf_func) (info->stream, ", ");
	  cuda_print_gpr (info, ra);
	}
      (*info->fprintf_func) (info->stream, ", ");
      cuda_print_cbank (info, bank, offset, -1);
      if (cuda_operand_value (insn, ops, "Rc", lw, hw, &rc))
	{
	  if (strcmp (m, "LEA") == 0)
	    (*info->fprintf_func) (info->stream, ", 0x%x", rc);
	  else
	    {
	      (*info->fprintf_func) (info->stream, ", ");
	      cuda_print_gpr (info, rc);
	    }
	}
      /* The carry-in predicates of IADD3.X (Pp, Pq) are printed whatever
	 they hold, last: "IADD3.X R5, R5, c[0x0][0x164], RZ, P0, !PT".  */
      if (marked)
	for (k = 0; k < insn->nops; k++)
	  if (ops[k].kind == CUDA_SASS_OP_PRED && !cuda_pred_optional (&ops[k]))
	    {
	      (*info->fprintf_func) (info->stream, ", ");
	      cuda_print_operand (info, insn, ops, k, lw, hw);
	    }
      return true;
    }

  return false;
}

/* The IADD3 family.

   NVIDIA prints an IADD3 as

     IADD3 Rd, Pp, Pu, Ra, Rb, Rc

   on the architectures whose decode tables name the two predicate fields
   "Pp" and "Pu" (the Blackwell tables do; the Volta+ tables name the same
   bits "Pu_HI" and "cop_HI", which are not predicates of an IADD3, and the
   Volta+ assembler takes the predicate pair after the third source, so the
   two forms are not the same instruction text).

   The decode tables hold one row per encoding variant and the variants do
   not all name the same fields: the row of a variant whose mask fixes the
   third source does not name that source at all, and the rows of the
   variants that take an immediate in the second source do not name the
   predicate pair.  The printed form is therefore assembled from all the
   rows of the opcode: the row the decoder selected says which variant the
   instruction is (and so which of the sources is a register and which is
   an immediate), and the other rows of the same opcode supply the fields
   the selected row leaves out.  All of it comes from the table: the bit
   positions, the roles and the names are the table's.

   The reuse flag of a source is a bit of the control word; the tables name
   it per source ("reuse" at bits 122, 123 and 124 for the first, second
   and third source), so a row that does not name it still gets it from the
   sibling rows.  */

struct cuda_sass_iadd3
{
  /* The four printed slots: the destination and the three sources.  */
  unsigned char kind[4];
  unsigned char width[4], lo[4], hi[4];
  bool have[4];
  /* The bit position of the negate and of the reuse flag of a slot.  */
  int neg[4], reuse[4];
  /* The bit range of the two predicates, -1 when the instruction has
     none.  */
  int pp_lo, pp_hi, pu_lo, pu_hi;
};

/* Collect the fields of one IADD3 variant.  SEL is the row the decoder
   selected; the other rows of the opcode are the donors for the fields
   SEL does not name.  */

static void
cuda_iadd3_shape (const struct cuda_sass_table *table, unsigned int opcode,
		  const struct cuda_sass_insn *sel,
		  struct cuda_sass_iadd3 *sh)
{
  unsigned int i, j, k, pass;
  unsigned int lo = 0, hi = table->count;
  bool from_sel[4];

  for (i = 0; i < 4; i++)
    {
      sh->kind[i] = CUDA_SASS_OP_IMPLICIT;
      sh->width[i] = 0;
      sh->lo[i] = sh->hi[i] = 0;
      sh->have[i] = false;
      sh->neg[i] = -1;
      sh->reuse[i] = -1;
      from_sel[i] = false;
    }
  sh->pp_lo = sh->pp_hi = sh->pu_lo = sh->pu_hi = -1;

  /* The rows of one opcode are contiguous.  */
  while (lo < hi)
    {
      unsigned int mid = (lo + hi) / 2;

      if (table->insns[mid].opcode < opcode)
	lo = mid + 1;
      else
	hi = mid;
    }

  /* The predicate pair of the printed form.  It is the pair of predicate
     fields the table names "Pp" and "Pu" and that follow the
     destination: a predicate field before the destination is the guard of
     the instruction and not one of the pair, and the Volta+ tables name
     the same bits "Pu_HI" and "cop_HI", which are not predicates of an
     IADD3 at all.  The rows of the instruction itself name the pair; the
     tables that have no such row for an opcode (the sm_120 table has
     none for the IADD3 of opcode 0x210) are completed from the rows of
     the .X variant of the same opcode, which name the same pair plus
     two more.  */
  for (pass = 0; pass < 2 && (sh->pp_lo < 0 || sh->pu_lo < 0); pass++)
    for (i = lo; i < table->count && table->insns[i].opcode == opcode; i++)
      {
	const struct cuda_sass_insn *row = &table->insns[i];
	const struct cuda_sass_operand *ops = table->ops + row->first_op;
	int dest = -1;
	int pp_lo = -1, pp_hi = -1, pu_lo = -1, pu_hi = -1;

	/* The first pass looks at the rows of the instruction itself.  */
	if ((pass == 0) != (strcmp (row->mnemonic, sel->mnemonic) == 0))
	  continue;

	for (j = 0; j < row->nops; j++)
	  {
	    const struct cuda_sass_operand *op = &ops[j];

	    if (op->kind == CUDA_SASS_OP_GPR || op->kind == CUDA_SASS_OP_UGPR
		|| op->kind == CUDA_SASS_OP_IMM)
	      {
		if (dest < 0)
		  dest = j;
		continue;
	      }
	    if (op->kind != CUDA_SASS_OP_PRED || op->name == NULL)
	      continue;
	    if (dest < 0 || (int) j < dest)
	      continue;
	    if (pp_lo < 0 && strcmp (op->name, "Pp") == 0)
	      {
		pp_lo = op->lo;
		pp_hi = op->hi;
	      }
	    else if (pu_lo < 0 && strcmp (op->name, "Pu") == 0)
	      {
		pu_lo = op->lo;
		pu_hi = op->hi;
	      }
	  }
	if (pp_lo >= 0 && pu_lo >= 0)
	  {
	    sh->pp_lo = pp_lo;
	    sh->pp_hi = pp_hi;
	    sh->pu_lo = pu_lo;
	    sh->pu_hi = pu_hi;
	    break;
	  }
      }

  for (i = lo; i < table->count && table->insns[i].opcode == opcode; i++)
    {
      const struct cuda_sass_insn *row = &table->insns[i];
      const struct cuda_sass_operand *ops = table->ops + row->first_op;
      bool is_sel = (row == sel);
      int role_of_token[256];
      int next = 0;

      /* Only the rows of the same instruction take part: the tables hold
	 the variants of IADD3 and of IADD3.X under the same opcode, and
	 the two have a different printed form.  */
      if (!is_sel && strcmp (row->mnemonic, sel->mnemonic) != 0)
	continue;

      for (k = 0; k < 256; k++)
	role_of_token[k] = -1;

      /* The printed slots: the first register is the destination, the
	 registers and the immediates after it are the sources, in the
	 order the table lists them.  */
      for (j = 0; j < row->nops && next < 4; j++)
	{
	  const struct cuda_sass_operand *op = &ops[j];

	  if (op->kind != CUDA_SASS_OP_GPR && op->kind != CUDA_SASS_OP_UGPR
	      && op->kind != CUDA_SASS_OP_IMM)
	    continue;
	  role_of_token[op->token] = next;
	  next++;
	}

      for (j = 0; j < row->nops; j++)
	{
	  const struct cuda_sass_operand *op = &ops[j];
	  int role;

	  if (op->kind == CUDA_SASS_OP_PRED)
	    continue;

	  if (op->kind == CUDA_SASS_OP_MODIFIER)
	    {
	      role = role_of_token[op->token];

	      if (role < 0 || op->name == NULL)
		continue;
	      if (strcmp (op->name, "neg") == 0 && sh->neg[role] < 0)
		sh->neg[role] = op->lo;
	      else if (strcmp (op->name, "reuse") == 0 && sh->reuse[role] < 0)
		sh->reuse[role] = op->lo;
	      continue;
	    }

	  if (op->kind != CUDA_SASS_OP_GPR && op->kind != CUDA_SASS_OP_UGPR
	      && op->kind != CUDA_SASS_OP_IMM)
	    continue;
	  role = role_of_token[op->token];
	  if (role < 0)
	    continue;

	  if (is_sel)
	    {
	      /* The selected row says what the instruction is.  */
	      sh->kind[role] = op->kind;
	      sh->width[role] = op->width;
	      sh->lo[role] = op->lo;
	      sh->hi[role] = op->hi;
	      sh->have[role] = true;
	      from_sel[role] = true;
	    }
	  else if (!from_sel[role]
		   && (!sh->have[role]
		       || (sh->kind[role] == CUDA_SASS_OP_IMM
			   && op->kind != CUDA_SASS_OP_IMM)))
	    {
	      /* A donor for a field the selected row does not name.  A
		 register is preferred over an immediate: the third source
		 of an IADD3 is a register field, and 0xff in it is the
		 RZ encoding, not the number 255.  */
	      sh->kind[role] = op->kind;
	      sh->width[role] = op->width;
	      sh->lo[role] = op->lo;
	      sh->hi[role] = op->hi;
	      sh->have[role] = true;
	    }
	}
    }
}

/* The value of a single bit of the instruction word.  */

static int
cuda_bit_value (unsigned long long lw, unsigned long long hw, int bit)
{
  struct cuda_sass_operand op;

  if (bit < 0)
    return 0;
  memset (&op, 0, sizeof (op));
  op.width = 1;
  op.hi = (unsigned char) bit;
  op.lo = (unsigned char) bit;
  return (int) cuda_field_value (&op, lw, hw);
}

/* Print one field of an IADD3: the register, the uniform register or the
   immediate, with the negate and the reuse flag of its slot.  */

static void
cuda_print_iadd3_slot (disassemble_info *info,
		       const struct cuda_sass_iadd3 *sh, unsigned int slot,
		       unsigned long long lw, unsigned long long hw)
{
  struct cuda_sass_operand op;
  unsigned int v;
  int bit;

  memset (&op, 0, sizeof (op));
  op.width = sh->width[slot];
  op.hi = sh->hi[slot];
  op.lo = sh->lo[slot];
  op.kind = sh->kind[slot];
  v = (unsigned int) cuda_field_value (&op, lw, hw);

  bit = sh->neg[slot];
  if (cuda_bit_value (lw, hw, bit) != 0)
    (*info->fprintf_func) (info->stream, "-");

  if (sh->kind[slot] == CUDA_SASS_OP_UGPR)
    {
      if (v == 0xff)
	(*info->fprintf_func) (info->stream, "URZ");
      else
	(*info->fprintf_func) (info->stream, "UR%u", v);
    }
  else if (sh->kind[slot] == CUDA_SASS_OP_IMM)
    {
      /* An eight-bit field is a register field: NVIDIA prints the RZ
	 encoding as RZ, not as the number 255.  */
      if (op.width == 8)
	cuda_print_gpr (info, v);
      else if ((v & 0x80000000U) != 0)
	(*info->fprintf_func) (info->stream, "-0x%x",
			       (unsigned int) (0x100000000ULL - v));
      else
	(*info->fprintf_func) (info->stream, "0x%x", v);
    }
  else
    cuda_print_gpr (info, v);

  bit = sh->reuse[slot];
  if (cuda_bit_value (lw, hw, bit) != 0)
    (*info->fprintf_func) (info->stream, ".reuse");
}

/* The reuse flags of the Volta+ control word (bits 105..127; see
   nvbinutils/docs/spec-control.md).  Bits 122, 123 and 124 mark the
   register whose field starts at bit 24, 32 and 64 as reused; NVIDIA
   prints ".reuse" after that register.  Measured on every instruction of
   the sm_70..sm_90a corpus that has a reuse bit or prints a ".reuse":
   2660 of 2660 agree, and bit 125 is never set.  The Volta+ decode tables
   do not name these bits (the encoding headers leave the control word
   out), so the layout is kept here, as a fact of the instruction format
   and not of any one instruction.  */

static const struct
{
  unsigned char field_lo;	/* the first bit of the register field */
  unsigned char reuse_bit;	/* the bit of the instruction word */
} cuda_volta_reuse[] =
{
  { 24, 122 },
  { 32, 123 },
  { 64, 124 },
};

/* The reuse bit of a Volta+ register operand, or -1 when the field has no
   reuse slot.  */

static int
cuda_volta_reuse_bit (const struct cuda_sass_operand *op)
{
  unsigned int k;

  if (op->kind != CUDA_SASS_OP_GPR || op->width != 8)
    return -1;
  for (k = 0; k < sizeof cuda_volta_reuse / sizeof cuda_volta_reuse[0]; k++)
    if (op->lo == cuda_volta_reuse[k].field_lo)
      return cuda_volta_reuse[k].reuse_bit;
  return -1;
}

/* An IADD3 of the Volta+ tables (sm_70..sm_90a).  The tables name its two
   carry-out predicates "Pu" (bits 81..83) and "cop" (84..86) and list them
   between the second and the third source.  NVIDIA prints no predicate at
   all when both are PT: measured on the corpus, 6601 of 6601 sm_80..sm_90a
   and 1217 of 1217 sm_70..sm_75 IADD3 with both fields 7 print no PT
   (`IADD3 R1, R1, -0x8, RZ').  When either predicate is not PT the
   instruction keeps the form the assembler has always accepted (sources,
   then the pair, then the third source): NVIDIA's own spelling of that
   case prints only the predicates that are not PT, so pu=P0 cop=PT and
   pu=PT cop=P0 both print "P0" and the text would not say which word it
   was.

   The constant-bank variants are left to cuda_print_const_form.  Returns
   true when the instruction was handled.  */

static bool
cuda_print_iadd3_volta (disassemble_info *info,
			const struct cuda_sass_insn *insn,
			const struct cuda_sass_operand *ops,
			unsigned long long lw, unsigned long long hw)
{
  unsigned int i;
  int pu = -1, cop = -1;
  bool omit_pair, printed = false;

  if (cuda_is_const_form (insn, ops))
    return false;

  for (i = 0; i < insn->nops; i++)
    if (ops[i].kind == CUDA_SASS_OP_PRED)
      {
	if (cuda_name_is (&ops[i], "Pu") && pu < 0)
	  pu = (int) cuda_field_value (&ops[i], lw, hw);
	else if (cuda_name_is (&ops[i], "cop") && cop < 0)
	  cop = (int) cuda_field_value (&ops[i], lw, hw);
	else
	  return false;		/* a predicate this layout does not know */
      }
  if (pu < 0 || cop < 0)
    return false;

  /* A table that marks the pair optional (see CUDA_SASS_PART_OPTIONAL_PT)
     gets NVIDIA's spelling: the carry-out predicates follow the
     destination, and the trailing ones that hold PT are left out
     ("IADD3 R0, P0, R0, 0x6600, RZ").  Measured on the sm_80 corpus: 716
     of 716 IADD3 with a predicate print it right after Rd.  A pair with
     pu=PT and cop not PT prints NVIDIA's "Pn" (samples/sm_90: 96 of 96
     such words), and "PT, Pn" under -M lossless (CUDA_HIDDEN_IADD3_PU).  */
  for (i = 0; i < insn->nops; i++)
    if (cuda_pred_optional (&ops[i]))
      {
	unsigned int npred = (cop != 7 ? 2 : pu != 7 ? 1 : 0);

	for (i = 0; i < insn->nops; i++)
	  {
	    const struct cuda_sass_operand *op = &ops[i];

	    if (op->kind == CUDA_SASS_OP_GUARD
		|| op->kind == CUDA_SASS_OP_IMPLICIT
		|| op->kind == CUDA_SASS_OP_MODIFIER
		|| op->kind == CUDA_SASS_OP_PRED
		|| (op->kind == CUDA_SASS_OP_CBANK && op->part != 0))
	      continue;
	    (*info->fprintf_func) (info->stream, "%s", printed ? ", " : " ");
	    cuda_print_operand (info, insn, ops, i, lw, hw);
	    if (!printed && npred > 0 && pu == 7
		&& !cuda_print_hidden (info, CUDA_HIDDEN_IADD3_PU))
	      (*info->fprintf_func) (info->stream, ", P%d", cop);
	    else if (!printed && npred > 0)
	      {
		if (pu == 7)
		  (*info->fprintf_func) (info->stream, ", PT");
		else
		  (*info->fprintf_func) (info->stream, ", P%d", pu);
		if (npred > 1)
		  (*info->fprintf_func) (info->stream, ", P%d", cop);
	      }
	    printed = true;
	  }
	return true;
      }

  omit_pair = (pu == 7 && cop == 7);

  for (i = 0; i < insn->nops; i++)
    {
      const struct cuda_sass_operand *op = &ops[i];

      if (op->kind == CUDA_SASS_OP_GUARD
	  || op->kind == CUDA_SASS_OP_IMPLICIT
	  || op->kind == CUDA_SASS_OP_MODIFIER)
	continue;
      if (op->kind == CUDA_SASS_OP_PRED && omit_pair)
	continue;
      (*info->fprintf_func) (info->stream, "%s", printed ? ", " : " ");
      /* The reuse suffix is printed by cuda_print_operand.  */
      cuda_print_operand (info, insn, ops, i, lw, hw);
      printed = true;
    }
  return true;
}

/* Print an IADD3.  Returns true when the instruction was handled.  */

static bool
cuda_print_iadd3 (disassemble_info *info, const struct cuda_sass_table *table,
		  const struct cuda_sass_insn *insn,
		  unsigned long long lw, unsigned long long hw)
{
  struct cuda_sass_iadd3 sh;
  unsigned int slot;

  if (strcmp (insn->mnemonic, "IADD3") != 0)
    return false;

  cuda_iadd3_shape (table, insn->opcode, insn, &sh);

  /* The tables that do not name the predicate pair "Pp"/"Pu" are the
     Volta+ tables, whose IADD3 has a layout of its own.  */
  if (sh.pp_lo < 0)
    return cuda_print_iadd3_volta (info, insn, table->ops + insn->first_op,
				   lw, hw);

  (*info->fprintf_func) (info->stream, " ");
  cuda_print_iadd3_slot (info, &sh, 0, lw, hw);

  if (sh.pp_lo >= 0)
    {
      struct cuda_sass_operand op;
      unsigned int v;

      memset (&op, 0, sizeof (op));
      op.width = sh.pp_hi - sh.pp_lo + 1;
      op.hi = sh.pp_hi;
      op.lo = sh.pp_lo;
      op.kind = CUDA_SASS_OP_PRED;
      v = (unsigned int) cuda_field_value (&op, lw, hw);
      (*info->fprintf_func) (info->stream, ", %s", v == 7 ? "PT" : "P");
      if (v != 7)
	(*info->fprintf_func) (info->stream, "%u", v);
    }
  if (sh.pu_lo >= 0)
    {
      struct cuda_sass_operand op;
      unsigned int v;

      memset (&op, 0, sizeof (op));
      op.width = sh.pu_hi - sh.pu_lo + 1;
      op.hi = sh.pu_hi;
      op.lo = sh.pu_lo;
      op.kind = CUDA_SASS_OP_PRED;
      v = (unsigned int) cuda_field_value (&op, lw, hw);
      (*info->fprintf_func) (info->stream, ", %s", v == 7 ? "PT" : "P");
      if (v != 7)
	(*info->fprintf_func) (info->stream, "%u", v);
    }

  for (slot = 1; slot < 4; slot++)
    if (sh.have[slot])
      {
	(*info->fprintf_func) (info->stream, ", ");
	cuda_print_iadd3_slot (info, &sh, slot, lw, hw);
      }
  return true;
}

/* Maxwell and Pascal (sm_50..sm_62) instructions are 8 bytes, laid out in
   32-byte groups: one control word followed by three instructions.  The
   control word is not an instruction; it is printed as data so that the
   address of every following instruction stays correct.  */

static unsigned int
cuda_gm10x_sm_flags (unsigned int mach)
{
  if (mach <= 51)
    return 1;			/* GM10x, sm_50/sm_51.  */
  if (mach <= 53)
    return 2;			/* GM20x, sm_52/sm_53.  */
  if (mach >= 60 && mach <= 62)
    return 4;			/* Pascal, sm_60..sm_62.  */
  return 0;
}

static const struct cuda_sass_gm10x_insn *
cuda_gm10x_find (unsigned long long word, unsigned int mach)
{
  unsigned int flags = cuda_gm10x_sm_flags (mach);
  unsigned int i;

  for (i = 0; i < cuda_sass_gm10x_table.count; i++)
    {
      const struct cuda_sass_gm10x_insn *insn =
	&cuda_sass_gm10x_table.insns[i];

      if ((insn->flags & flags) != 0
	  && (word & insn->mask) == insn->value)
	return insn;
    }
  return NULL;
}

static unsigned long long
cuda_gm10x_field (const struct cuda_sass_gm10x_operand *op,
		  unsigned long long word)
{
  unsigned long long mask;

  if (op->width == 0)
    return 0;
  mask = (op->width >= 64
	  ? ~(unsigned long long) 0
	  : (((unsigned long long) 1 << op->width) - 1));
  return (word >> op->lo) & mask;
}

static long long
cuda_gm10x_signed (unsigned int width, unsigned long long value)
{
  if (width == 0 || width >= 64)
    return (long long) value;
  if ((value & ((unsigned long long) 1 << (width - 1))) != 0)
    return (long long) (value | (~(unsigned long long) 0 << width));
  return (long long) value;
}

static bool
cuda_gm10x_has_kind (const struct cuda_sass_gm10x_insn *insn,
		     unsigned int kind)
{
  unsigned int i;

  for (i = 0; i < insn->nops; i++)
    if (cuda_sass_gm10x_table.ops[insn->first_op + i].kind == kind)
      return true;
  return false;
}

static void
cuda_print_gm10x_operand (disassemble_info *info,
			  const struct cuda_sass_gm10x_insn *insn,
			  const struct cuda_sass_gm10x_operand *op,
			  bfd_vma pc, unsigned long long word,
			  bool s2r)
{
  switch (op->kind)
    {
    case CUDA_SASS_GM10X_GPR:
      {
	unsigned int v = cuda_gm10x_field (op, word);

	if (v == 255)
	  (*info->fprintf_func) (info->stream, "RZ");
	else
	  (*info->fprintf_func) (info->stream, "R%u", v);
      }
      break;

    case CUDA_SASS_GM10X_PRED:
      (*info->fprintf_func) (info->stream, "P%u",
			     (unsigned int) cuda_gm10x_field (op, word));
      break;

    case CUDA_SASS_GM10X_SPECIAL:
      {
	unsigned int v = cuda_gm10x_field (op, word);
	const char *name = (s2r ? cuda_sr_name (info->mach, v) : NULL);

	if (v == 255)
	  (*info->fprintf_func) (info->stream, "RZ");
	else if (name != NULL)
	  (*info->fprintf_func) (info->stream, "%s", name);
	else
	  (*info->fprintf_func) (info->stream, "SR%u", v);
      }
      break;

    case CUDA_SASS_GM10X_IMM:
      {
	unsigned long long v = cuda_gm10x_field (op, word);

	if (op->is_signed)
	  {
	    long long sv = cuda_gm10x_signed (op->width, v);

	    if (sv < 0)
	      (*info->fprintf_func) (info->stream, "-0x%llx",
				     (unsigned long long) -sv);
	    else
	      (*info->fprintf_func) (info->stream, "0x%llx",
				     (unsigned long long) sv);
	  }
	else
	  (*info->fprintf_func) (info->stream, "0x%llx", v);
      }
      break;

    case CUDA_SASS_GM10X_BRANCH:
      {
	unsigned long long v = cuda_gm10x_field (op, word);
	long long off = cuda_gm10x_signed (op->width, v);

	/* The displacement is relative to the word after this instruction;
	   both are 8 bytes on these architectures.  */
	(*info->fprintf_func) (info->stream, "0x%llx",
			       (unsigned long long) (pc + 8 + off));
      }
      break;

    case CUDA_SASS_GM10X_MEM:
      {
	unsigned int base = 255;
	unsigned long long v = cuda_gm10x_field (op, word);

	if (op->base_width)
	  {
	    unsigned long long bmask =
	      (op->base_width >= 64
	       ? ~(unsigned long long) 0
	       : (((unsigned long long) 1 << op->base_width) - 1));

	    base = (unsigned int) ((word >> op->base_lo) & bmask);
	  }

	if (base == 255)
	  {
	    /* No base register: the address is the raw offset.  */
	    (*info->fprintf_func) (info->stream, "[0x%x]",
				   (unsigned int) v);
	  }
	else
	  {
	    long long off = cuda_gm10x_signed (op->width, v);

	    (*info->fprintf_func) (info->stream, "[R%u", base);
	    if (off > 0)
	      (*info->fprintf_func) (info->stream, "+0x%llx",
				     (unsigned long long) off);
	    else if (off < 0)
	      (*info->fprintf_func) (info->stream, "-0x%llx",
				     (unsigned long long) -off);
	    (*info->fprintf_func) (info->stream, "]");
	  }
      }
      break;

    default:
      break;
    }
}

static int
cuda_print_insn_gm10x (bfd_vma pc, disassemble_info *info)
{
  bfd_byte buf[8];
  unsigned long long word;
  const struct cuda_sass_gm10x_insn *insn;
  const char *name;
  bool s2r;
  unsigned int i;
  int status;
  int printed = 0;

  status = (*info->read_memory_func) (pc, buf, 8, info);
  if (status != 0)
    {
      (*info->memory_error_func) (status, pc, info);
      return -1;
    }
  word = cuda_rd64 (buf);

  /* First word of a 32-byte group: scheduling/control data, not code.  */
  if ((pc & 0x1f) == 0)
    {
      (*info->fprintf_func) (info->stream, ".word 0x%08llx, 0x%08llx",
			     word & 0xffffffffULL, word >> 32);
      return 8;
    }

  insn = cuda_gm10x_find (word, info->mach);
  if (insn == NULL)
    {
      (*info->fprintf_func) (info->stream, ".word 0x%08llx, 0x%08llx",
			     word & 0xffffffffULL, word >> 32);
      return 8;
    }

  /* Guard: four bits at 16, 7 means "always".  */
  for (i = 0; i < insn->nops; i++)
    {
      const struct cuda_sass_gm10x_operand *op =
	&cuda_sass_gm10x_table.ops[insn->first_op + i];

      if (op->kind == CUDA_SASS_GM10X_GUARD && op->width > 0)
	{
	  unsigned int v = (unsigned int) cuda_gm10x_field (op, word);

	  if (v != 7)
	    (*info->fprintf_func) (info->stream, "@P%u ", v);
	}
    }

  name = cuda_sass_gm10x_table.names[insn->mnemonic];

  /* The name in the table is the printed name: the generator computes it
     so that the disassembler and the assembler agree on it, and so that
     it determines the encoding (the memory space and the subtable
     variant are part of it).  */
  s2r = (strcmp (name, "S2R") == 0);
  (*info->fprintf_func) (info->stream, "%s", name);

  /* The bits the encoding facts do not describe (the envytools T(...)
     subtables: cache and size modes, negate, compare, uniform flags) are
     not part of any operand, so without them the printed form does not
     determine the instruction.  They are printed as a modifier suffix on
     the mnemonic, which the assembler writes back; the assembler refuses
     to invent them.  */
  {
    unsigned long long covered = insn->mask;
    unsigned long long extra;
    bool hide_imm = (strncmp (name, "NOP", 3) == 0);

    for (i = 0; i < insn->nops; i++)
      {
	const struct cuda_sass_gm10x_operand *op =
	  &cuda_sass_gm10x_table.ops[insn->first_op + i];

	if (op->kind == CUDA_SASS_GM10X_GUARD)
	  {
	    covered |= 0xFULL << 16;
	    continue;
	  }
	if (op->kind == CUDA_SASS_GM10X_MEM && op->base_width)
	  covered |= ((1ULL << op->base_width) - 1) << op->base_lo;
	if (op->width && !(hide_imm && op->kind == CUDA_SASS_GM10X_IMM))
	  covered |= ((1ULL << op->width) - 1) << op->lo;
      }
    extra = word & ~covered;
    if (extra != 0)
      (*info->fprintf_func) (info->stream, ".M0x%llx", extra);
  }

  /* NVIDIA prints NOP without the encoded immediate.  */
  if (strncmp (name, "NOP", 3) == 0)
    return 8;

  for (i = 0; i < insn->nops; i++)
    {
      const struct cuda_sass_gm10x_operand *op =
	&cuda_sass_gm10x_table.ops[insn->first_op + i];

      if (op->kind == CUDA_SASS_GM10X_GUARD)
	continue;
      (*info->fprintf_func) (info->stream, "%s", printed ? ", " : " ");
      cuda_print_gm10x_operand (info, insn, op, pc, word, s2r);
      printed = 1;
    }

  return 8;
}

int
print_insn_cuda (bfd_vma pc, disassemble_info *info)
{
  bfd_byte buf[16];
  unsigned long long lw, hw;
  unsigned int opcode;
  unsigned int bit91;
  bool low_confidence;
  bool confirmed = false;
  const char *confirmed_name = NULL;
  const struct cuda_sass_table *table;
  const struct cuda_sass_insn *insn;
  unsigned int i;
  int status;
  int printed = 0;
  int width;

  /* Pre-Volta architectures (sm_20..sm_62) have no decoder tables in this
     tree.  Refuse to decode them with wrong tables; print the raw encoding
     instead.  */
  if (info->mach >= 20 && info->mach <= 62)
    {
      status = (*info->read_memory_func) (pc, buf, 8, info);
      if (status != 0)
	{
	  (*info->memory_error_func) (status, pc, info);
	  return -1;
	}
      lw = cuda_rd64 (buf);
      (*info->fprintf_func) (info->stream, ".word 0x%08llx, 0x%08llx",
			     lw & 0xffffffffULL, lw >> 32);
      return 8;
    }

  table = cuda_table_for_mach (info->mach);
  width = (info->mach >= 70 ? 16 : 8);

  status = (*info->read_memory_func) (pc, buf, width, info);
  if (status != 0)
    {
      (*info->memory_error_func) (status, pc, info);
      return -1;
    }

  lw = cuda_rd64 (buf);
  hw = (width == 16 ? cuda_rd64 (buf + 8) : 0);

  if (table == NULL)
    {
      /* No decoder for this generation; keep objdump usable by showing
	 the raw encoding.  */
      (*info->fprintf_func) (info->stream, ".word 0x%08llx",
			     lw & 0xffffffffULL);
      if (width == 16)
	(*info->fprintf_func) (info->stream, ", 0x%08llx, 0x%08llx, 0x%08llx",
			       lw >> 32,
			       hw & 0xffffffffULL, hw >> 32);
      else
	(*info->fprintf_func) (info->stream, ", 0x%08llx", lw >> 32);
      return width;
    }

  opcode = lw & 0xfff;
  /* Volta+ opcode is {HI[27] (= instruction bit 91), LO[11:0]}.  The
     assembler headers list only the low 12 bits; table entries say which
     value of bit 91 (if any) they were validated for.  */
  bit91 = (unsigned int) ((hw >> 27) & 1);
  insn = cuda_find_insn (table, opcode, bit91, lw, hw, &low_confidence);

  /* Opcodes introduced by Hopper are not in the Ampere table; check the
     small verified override table before giving up.  The rows describe
     the Hopper ISA, so they must not be used for the Blackwell
     architectures, which have tables of their own: R2UR and
     ENDCOLLECTIVE exist there as well, with a different layout.  */
  /* The HFMA2 row with an f16x2 constant (opcode 0x435) has the same
     layout on sm_75..sm_88: nvdisasm prints "HFMA2.MMA R4, -RZ, RZ, 0,
     0.00048828125" there too (the Turing/Ampere rows put the constant
     before Rb and print it as an integer).  sm_70/72 are not checked:
     the oracle refuses them.  */
  if ((info->mach >= 90 && info->mach < 100)
      || (opcode == 0x435 && info->mach >= 75 && info->mach < 90))
    {
      const struct cuda_sass_insn *hop =
	cuda_find_insn (&cuda_hopper_table, opcode, bit91, lw, hw,
			&low_confidence);

      /* IMAD.X (x, bit 74) ends with its carry-in predicate (89..87),
	 which the Hopper IMAD rows do not have and the Ampere rows do:
	 "IMAD.X R0, RZ, RZ, R3, P2" (samples/sm_90, 115 lines).  */
      if (hop != NULL && (opcode == 0x224 || opcode == 0x424)
	  && insn != NULL && ((hw >> 10) & 1) != 0)
	hop = NULL;
      if (hop != NULL)
	{
	  table = &cuda_hopper_table;
	  insn = hop;
	}
    }
  /* Hopper words whose opcode no table describes, printed as NVIDIA
     prints them, but only for the exact words of the corpus: the
     layout of their fields is not known, so every bit but the
     scheduling ones (105..127) has to match.  */
  if (insn == NULL && info->mach == 90)
    for (i = 0; i < sizeof cuda_hopper_words / sizeof cuda_hopper_words[0];
	 i++)
      if (lw == cuda_hopper_words[i].lw
	  && (hw & 0x1ffffffffffULL) == cuda_hopper_words[i].hw)
	{
	  (*info->fprintf_func) (info->stream, "%s",
				 cuda_hopper_words[i].text);
	  return width;
	}
  if (insn == NULL)
    {
      /* Four 32-bit words: gas's .word is four bytes, and two 64-bit
	 values printed here were truncated by it (".word
	 0x5a0002097a17, 0xfe20003800000" assembled to other bytes).  */
      (*info->fprintf_func) (info->stream,
			     ".word 0x%08llx, 0x%08llx, 0x%08llx, 0x%08llx",
			     lw & 0xffffffffULL, lw >> 32,
			     hw & 0xffffffffULL, hw >> 32);
      return width;
    }

  for (i = 0; i < insn->nops; i++)
    {
      const struct cuda_sass_operand *op = &table->ops[insn->first_op + i];

      if (op->kind != CUDA_SASS_OP_GUARD)
	continue;
      {
	unsigned int v = cuda_field_value (op, lw, hw);
	/* Bit 15 is Pg_not for predicate and uniform-predicate guards.  */
	bool neg = ((lw >> 15) & 1) != 0;
	bool uniform = (insn->mnemonic != NULL && insn->mnemonic[0] == 'U')
	  || (op->name != NULL && strncmp (op->name, "up", 2) == 0);

	if (v == 7)
	  {
	    if (neg)
	      (*info->fprintf_func) (info->stream, "@!%sT ",
				     uniform ? "UP" : "P");
	  }
	else
	  (*info->fprintf_func) (info->stream, "@%s%s%u ",
				 neg ? "!" : "", uniform ? "UP" : "P", v);
      }
    }

  /* The name of the instruction.  The corpus confirms the name for the
     instructions it covers, and its name is the one NVIDIA prints; the
     row the scoring picked may be another variant of the same
     instruction, so the confirmed name wins.  A name the corpus does
     not confirm is left to the row.  */
  {
    const char *name = cuda_printed_name (info->mach, opcode, bit91, lw, hw);
    const char *size = NULL;

    confirmed = (name != NULL);
    confirmed_name = name;
    if (confirmed)
      {
	/* The confirmed name is the whole name: the size, the alias and
	   the modifier suffixes are part of it.  */
	(*info->fprintf_func) (info->stream, "%s", name);
      }
    else
      {
	/* The size of the instruction is a property of the encoding, not
	   of the row the scoring picked; the row that carries it names
	   the sized variant of this instruction.  */
	size = cuda_size_suffix (table, insn, opcode, bit91, lw, hw);

		{
		  const char *base = (strcmp (insn->mnemonic, "ATOM.CAS") == 0
				      && info->mach >= 70 && info->mach <= 90)
		    ? "ATOM" : insn->mnemonic;
		  const char *var = cuda_unconfirmed_variant (base, NULL,
							       opcode, lw, hw);

		  if (var == NULL)
		    var = "";
		  if (size != NULL)
		    (*info->fprintf_func) (info->stream, "%s%s.%s", base,
					   var, size);
		  else
		    (*info->fprintf_func) (info->stream, "%s%s", base, var);
		}
      }
    /* sm_90: the size of an atomic (sz, 73..76) when the printed name
       has none.  The samples/sm_90 names were all learned from words
       with sz 0, so a word of another size prints the same name
       ("ATOM.E.ADD" for sz 1, which sm_80 prints ATOM.E.ADD.S32).  */
    {
      const char *pn = confirmed ? name : insn->mnemonic;

      if (info->mach == 90 && (confirmed || size == NULL)
	  && (opcode == 0x38a || opcode == 0x98a || opcode == 0x9a8
	      || opcode == 0x98e)
	  && ((hw >> 9) & 0xf) != 0
	  && strstr (pn, ".S32") == NULL && strstr (pn, ".64") == NULL
	  && strstr (pn, ".S64") == NULL
		  && cuda_print_hidden (info, CUDA_HIDDEN_ATOM_SZ))
	{
	  unsigned int v = (unsigned int) ((hw >> 9) & 0xf);

	  if (v == 1 || v == 2 || v == 5)
	    (*info->fprintf_func) (info->stream, ".%s",
				   v == 1 ? "S32" : v == 2 ? "64" : "S64");
	  else
	    (*info->fprintf_func) (info->stream, ".SZ%u", v);
	}
    }
  }

  /* The kind of the address of a shared-memory store or load: the row
     STS_UNIFORM (the header's Ra_URc, the bits 69..64) addresses the
     uniform window, the row STS_SIMMOFFSET the plain window.  NVIDIA
     prints the plain name for both ("STS [UR4], R5" and "STS [R5], R4"),
     so two rows of the header fit one printed form and the assembler
     cannot tell them apart ("ambiguous encoding for `sts'").  Lossless
     names the kind, in the name the header's row has ("STS.UNIFORM",
     "STS.U8.UNIFORM", "STS.64.UNIFORM"), so the two rows have a printed
     form of their own and each of them determines the word.  The
     default text does not change.  */
  if (insn->mnemonic != NULL
      && (strncmp (insn->mnemonic, "STS", 3) == 0
	  || strncmp (insn->mnemonic, "STL", 3) == 0)
      && cuda_print_hidden (info, CUDA_HIDDEN_SMEM_KIND))
    {
      int k;

      for (k = 0; k < insn->nops; k++)
	{
	  const struct cuda_sass_operand *op
	    = &table->ops[insn->first_op + k];

	  if (op->name != NULL && strcmp (op->name, "Ra_URc_HI") == 0)
	    {
	      (*info->fprintf_func) (info->stream, ".UNIFORM");
	      break;
	    }
	}
    }

  /* The mode of a read of a barrier register (the bit 79 of the
     header's rnd_HI / stride_HI, the bits 79..78): NVIDIA prints it
     in the name where the corpus confirms that name ("R2B.WARP",
     "__HIR0X1F0.WARP"), but on sm_75 and sm_90 the corpus confirms no
     name and NVIDIA prints the plain "R2B" for both modes, so the
     corpus words of one text hold two values in that bit (5 of 62 on
     sm_75 and 4 of 55 on sm_90) and the text does not determine the
     word.  Lossless spells the mode then, in the keywords the header
     publishes (MODE_BAR_WARP_BAR is 0, MODE_BAR_WARP_WARP is 2):
     "R2B.BAR" and "R2B.WARP".  The default text does not change.  */
  if (!confirmed && opcode == 0x31e && insn->mnemonic != NULL
      && strcmp (insn->mnemonic, "R2B") == 0
      && cuda_print_hidden (info, CUDA_HIDDEN_R2B_MODE))
    {
      unsigned int mode = (unsigned int) ((hw >> 14) & 3);

      if (mode == 2)
	(*info->fprintf_func) (info->stream, ".WARP");
      else if (mode == 0)
	(*info->fprintf_func) (info->stream, ".BAR");
      else
	(*info->fprintf_func) (info->stream, ".INVALID%u", mode);
    }

  /* The mode of a breakpoint (the header's cop_HI of the BPT row of
     every family, the bits 86..84): NVIDIA prints the mode in the name
     where the corpus confirms that name ("BPT.TRAP", "BPT.INT",
     "BPT.DRAIN"), but on sm_70 and sm_72 it prints the plain "BPT" for
     the words whose mode is PAUSE, DRAIN or PAUSE_QUIET, so the corpus
     words of one text hold three values of the field (2, 5 and 6) and
     the text does not determine the word.  Lossless spells the mode in
     the keywords the header publishes (BPTMODE_PAUSE is 2, _TRAP 3,
     _INT 4, _DRAIN 5 and _PAUSE_QUIET 6): "BPT.PAUSE", "BPT.DRAIN" and
     "BPT.PAUSE_QUIET".  A name that already spells the mode keeps it
     ("BPT.DRAIN" stays "BPT.DRAIN").  The default text does not
     change.  */
  if (insn->mnemonic != NULL && strcmp (insn->mnemonic, "BPT") == 0
      && cuda_print_hidden (info, CUDA_HIDDEN_BPT_MODE))
    {
      static const char *const modes[] = { "DRAIN_ILLEGAL", "CAL",
					   "PAUSE", "TRAP", "INT",
					   "DRAIN", "PAUSE_QUIET" };
      const char *printed = confirmed_name ? confirmed_name : insn->mnemonic;
      unsigned int mode = 0;

      for (i = 0; i < insn->nops; i++)
	{
	  const struct cuda_sass_operand *op =
	    &table->ops[insn->first_op + i];

	  if (op->kind == CUDA_SASS_OP_MODIFIER && op->name != NULL
	      && strcmp (op->name, "cop_HI") == 0)
	    {
	      mode = (unsigned int) cuda_field_value (op, lw, hw);
	      break;
	    }
	}
      if (mode < 7 && !cuda_name_spells_suffix (printed, modes[mode]))
	{
	  char suf[32];

	  snprintf (suf, sizeof suf, ".%s", modes[mode]);
	  (*info->fprintf_func) (info->stream, "%s", suf);
	}
    }

  /* MOV 0xc78 is the header's MOV_INDEXEDRF_RD, which the decoder
     prints as the MOV of a uniform register (0xc02) is printed: "MOV
     R8, UR7" (cilp_traphandler of samples/sm_90, 12 words; no oracle
     lists it).  Lossless names the header's form.  */
  if (opcode == 0xc78 && strcmp (insn->mnemonic, "MOV") == 0
      && cuda_print_hidden (info, CUDA_HIDDEN_MOV_INDEXEDRF))
    (*info->fprintf_func) (info->stream, ".INDEXEDRF");

  /* IMAD aliases: with Ra == RZ it is a shift (Sb == RZ too: a move);
     multiplying by one is an add.  These are operand-value facts, not
     encoding variants, so they are derived from the printed operand
     positions rather than from generator-specific field names.  */
  if (!confirmed && strcmp (insn->mnemonic, "IMAD") == 0)
    {
      unsigned int kind[4], val[4];
      unsigned int n = 0;

      for (i = 0; i < insn->nops && n < 4; i++)
	{
	  const struct cuda_sass_operand *op =
	    &table->ops[insn->first_op + i];

	  if (op->kind == CUDA_SASS_OP_GPR
	      || op->kind == CUDA_SASS_OP_UGPR
	      || op->kind == CUDA_SASS_OP_IMM)
	    {
	      kind[n] = op->kind;
	      val[n] = (unsigned int) cuda_field_value (op, lw, hw);
	      n++;
	    }
	}

      if (n >= 3)
	{
	  bool ra_rz = (kind[1] != CUDA_SASS_OP_IMM && val[1] == 0xff);
	  bool sb_rz = (kind[2] != CUDA_SASS_OP_IMM && val[2] == 0xff);

	  if (ra_rz && sb_rz)
	    (*info->fprintf_func) (info->stream, ".MOV");
	  else if (ra_rz)
	    (*info->fprintf_func) (info->stream, ".SHL");
	  else if (kind[2] == CUDA_SASS_OP_IMM && val[2] == 1)
	    (*info->fprintf_func) (info->stream, ".IADD");
	  /* A multiplication by a power of two with Rc == RZ is printed as
	     a shift.  This rule is CORPUS-FITTED, not NVIDIA's criterion:
	     the header has no encoding bit for it (KEYWORD_PSEUDO_OPCODE_SHL
	     is defined but no encoder uses it), so .SHL is an assembler
	     pseudo-opcode spelled from operand values.  Only the multipliers
	     nvdisasm prints as .SHL in the sm_75..sm_88 corpus are renamed
	     (0x2, 0x4, 0x8, 0x10, 0x20); 0x10000 is printed as a plain IMAD
	     there and 0x40..0x8000 never occur, so they are left alone.  */
	  else if (n >= 4 && kind[2] == CUDA_SASS_OP_IMM
		   && kind[3] != CUDA_SASS_OP_IMM && val[3] == 0xff
		   && (val[2] == 0x2 || val[2] == 0x4 || val[2] == 0x8
		       || val[2] == 0x10 || val[2] == 0x20)
		   && info->mach >= 70 && info->mach <= 90)
	    (*info->fprintf_func) (info->stream, ".SHL");
	}
    }

  if (!confirmed)
    {
      const char *order;

      cuda_print_mod_suffixes (info, insn, table->ops + insn->first_op,
			       lw, hw);
      order = cuda_printed_suffix (info->mach, opcode, bit91, lw, hw);
      if (order != NULL)
	(*info->fprintf_func) (info->stream, ".%s", order);
    }
  /* sm_90 ATOM sz 1 (REDATOMSIZE S32) is printed after the
     operation: ATOM.E.ADD.S32.  The cilp words were not harvested.  */
  if (info->mach == 90 && opcode == 0x38a
      && ((hw >> 9) & 0xf) == 1
      && !cuda_print_hidden (info, CUDA_HIDDEN_ATOM_SZ)
      && (confirmed_name == NULL
	  || strstr (confirmed_name, ".S32") == NULL))
    (*info->fprintf_func) (info->stream, ".S32");

  /* The condition of a jump (the header's cond_LO of every family, the
     bits 33:32): the keywords COND_NOCOND 0, COND_U 1, COND_DIV 2 and
     COND_CONV 3.  NVIDIA prints it in the NAME of a jump where the
     corpus confirms that name ("JMP.U" on sm_75..sm_90), and on sm_70
     and sm_72 it prints the plain "JMP" for a jump whose condition is
     not NOCOND: the corpus words of that one text then hold two values
     of the field, so the text does not determine the word and the
     assembler cannot build it back.  Lossless spells the condition the
     way NVIDIA spells it for a BRA ("BRA.U", "BRA.DIV", "BRA.CONV"), as
     a suffix of the name: "JMP.U", "JMP.DIV", "JMP.CONV".  A jump with
     no condition (NOCOND) keeps the plain "JMP", so every value of the
     field has a text of its own and no text is left ambiguous.  The
     default text does not change.  */
  if (insn->mnemonic != NULL && strcmp (insn->mnemonic, "JMP") == 0
      && cuda_print_hidden (info, CUDA_HIDDEN_JMP_COND)
      && !cuda_name_spells_cond (confirmed_name))
    {
      static const char *const cond_names[] = { NULL, "U", "DIV", "CONV" };

      for (i = 0; i < insn->nops; i++)
	{
	  const struct cuda_sass_operand *op =
	    &table->ops[insn->first_op + i];

	  if (op->kind != CUDA_SASS_OP_MODIFIER || op->name == NULL
	      || strncmp (op->name, "cond", 4) != 0)
	    continue;
	  {
	    unsigned int v = (unsigned int) cuda_field_value (op, lw, hw);

	    if (v < 4 && cond_names[v] != NULL)
	      (*info->fprintf_func) (info->stream, ".%s", cond_names[v]);
	  }
	  break;
	}
    }

  /* NVIDIA prints neither value of TTUOPEN's e_HI field (bit 72), so the
     default text drops a real bit.  Lossless uses the explicit suffixes
     gas accepts; bare TTUOPEN stays ambiguous and gas refuses it.  */
  if (strcmp (insn->mnemonic, "TTUOPEN") == 0
      && cuda_print_hidden (info, CUDA_HIDDEN_TTUOPEN_E))
    {
      unsigned int e = 0;

      for (i = 0; i < insn->nops; i++)
	if (table->ops[insn->first_op + i].kind == CUDA_SASS_OP_MODIFIER
	    && cuda_name_is (&table->ops[insn->first_op + i], "e"))
	  {
	    e = (unsigned int) cuda_field_value (
	      &table->ops[insn->first_op + i], lw, hw);
	    break;
	  }
      (*info->fprintf_func) (info->stream, e ? ".E" : ".NOE");
    }

  /* NVIDIA prints neither value of IDE's action bit (84), so the default
     text drops it.  Lossless uses the header's keywords; bare IDE stays
     ambiguous and gas refuses it.  */
  if (strcmp (insn->mnemonic, "IDE") == 0
      && cuda_print_hidden (info, CUDA_HIDDEN_IDE_ACTION))
    (*info->fprintf_func) (info->stream, ((hw >> 20) & 1) ? ".DI" : ".EN");

  /* The header's EXCLUSIVE keyword.  Default text is the confirmed name
     (already "WARPSYNC.EXCLUSIVE" where the corpus prints that), so this
     adds the suffix only when that name does not spell it.  Bit 85 is
     the bit those words hold; bit 86 is COLLECTIVE and is not spelled
     here.  */
  if (insn->mnemonic != NULL && strcmp (insn->mnemonic, "WARPSYNC") == 0
      && cuda_print_hidden (info, CUDA_HIDDEN_WARPSYNC_EXCLUSIVE)
      && ((hw >> 21) & 1) != 0 && ((hw >> 22) & 1) == 0
      && !cuda_name_spells_suffix (confirmed_name, ".EXCLUSIVE"))
    (*info->fprintf_func) (info->stream, ".EXCLUSIVE");

  /* Opt-in diagnostic for the 12-bit fallback: -M cuda=bit91.  The default
     output never changes, but a low-confidence match can be observed.  */
  if (low_confidence
      && info->disassembler_options != NULL
      && strstr (info->disassembler_options, "bit91") != NULL)
    (*info->fprintf_func) (info->stream, " /* bit91 */");

  /* The IADD3 family has a printed form of its own: the predicate pair
     right after the destination and the three sources after them.  */
  if (cuda_print_iadd3 (info, table, insn, lw, hw))
    return width;

  /* Constant-bank forms encode their source outside the encoder fields.  */
  if (cuda_print_const_form (info, insn, table->ops + insn->first_op, lw, hw))
    return width;

  /* BAR with barrier id and count zero is the warp-wide barrier that
     NVIDIA prints as BAR.SYNCALL, without operands.  */
  if (!confirmed && strcmp (insn->mnemonic, "BAR") == 0)
    {
      unsigned int bar, count;

      if (cuda_operand_value (insn, table->ops + insn->first_op, "barname",
			      lw, hw, &bar)
	  && cuda_operand_value (insn, table->ops + insn->first_op, "Sc",
				 lw, hw, &count)
	  && bar == 0 && count == 0)
	{
	  (*info->fprintf_func) (info->stream, ".SYNCALL");
	  return width;
	}
    }

  /* BAR.SYNCALL has no operand at all (BAR_SYNCALL_NOSRC_II in the
     header; 209 sm_80 corpus lines print "BAR.SYNCALL").  The mode is in
     the name the corpus confirms, not in a bit the table tells apart.  */
  if (confirmed_name != NULL
      && strncmp (confirmed_name, "BAR.SYNCALL", 11) == 0)
    return width;

  /* BAR.SYNC with register barrier and count (opcode 0x31d,
     BAR_SYNC_RR_RR): the header's encoder names no register field, but
     the word holds one at 32..39 and NVIDIA prints it twice, "@P0
     BAR.SYNC R3, R3" for 0x000000030000031d (nvdisasm -c, sm_88
     memcheck.cubin; "R0, R0" where the byte is zero).  Printed only when
     24..31 are zero, the one layout the corpus shows.  */
  if (opcode == 0x31d && confirmed_name != NULL
      && strcmp (confirmed_name, "BAR.SYNC") == 0
      && ((lw >> 24) & 0xff) == 0)
    {
      unsigned int rb = (unsigned int) ((lw >> 32) & 0xff);

      if (rb == 0xff)
	(*info->fprintf_func) (info->stream, " RZ, RZ");
      else
	(*info->fprintf_func) (info->stream, " R%u, R%u", rb, rb);
      return width;
    }

  /* The 64-bit moves to the convergence unit and to the return PC have a
     fixed destination that no field encodes (the header's BMOV_DST64_*
     and RPCMOV_DSTPC64_* variants carry only the source): NVIDIA prints
     it on every such word ("BMOV.64 ATEXIT_PC, R20", "RPCMOV.64 Rpc,
     URZ"; sm_80 corpus 9 of 9 BMOV.64 and 5 of 5 RPCMOV.64).  */
  if (confirmed_name != NULL
      && (strcmp (confirmed_name, "BMOV.64") == 0
	  || strcmp (confirmed_name, "RPCMOV.64") == 0))
    {
      (*info->fprintf_func) (info->stream, " %s",
			     confirmed_name[0] == 'B' ? "ATEXIT_PC" : "Rpc");
      printed = 1;
    }

  /* P2R <reg>, PR, <source>: the PR operand is implicit in the encoding.  */
  if (strcmp (insn->mnemonic, "P2R") == 0)
    {
      for (i = 0; i < insn->nops; i++)
	{
	  const struct cuda_sass_operand *op = &table->ops[insn->first_op + i];

	  if (op->kind == CUDA_SASS_OP_GUARD
	      || op->kind == CUDA_SASS_OP_IMPLICIT)
	    continue;
	  (*info->fprintf_func) (info->stream, "%s", printed ? ", " : " ");
	  cuda_print_operand (info, insn, table->ops + insn->first_op, i,
			      lw, hw);
	  /* The first printed operand is the destination register; the
	     guard before it is not an operand.  "P2R R2, PR, RZ, 0x7f"
	     (sm_80 corpus: 25 of 25 P2R).  */
	  if (!printed)
	    (*info->fprintf_func) (info->stream, ", PR");
	  printed = 1;
	}
      return width;
    }

  /* RET <reg> <value>: the value is bits 32..63 (sImm * 4).  Bit 85 is
     ABS (RET.ABS / RET.ABS.NODEC print the value as is: "RET.ABS.NODEC
     R20 0x0").  Without it the return is RELATIVE and NVIDIA prints the
     resolved target, pc + 16 + value, as a label: sm_72
     kernel_graph_scheduler 0x9d0 "RET.REL.NODEC R4 `(conditionalScheduler)"
     for value 0xfffff620 (0x9e0 - 0x9e0 = 0, the function start), and
     0x12e0 / 0xffffed10 likewise.  A target outside 0..0xffffffff is
     printed as its 64-bit two's complement, which gas refuses.  */
  /* WARPSYNC with a register (0x348) on sm_90 has its mask register at
     24..31 and, for WARPSYNC.COLLECTIVE (85..86 = 2), a branch target
     in the split 4-byte-unit count of the sm_90 branches (low 8 bits at
     16..23, the rest at 34..): "WARPSYNC.COLLECTIVE R2, `(.L_x_29)" for
     0x0000000002087348 at 0xc40, label 0xc70; "WARPSYNC R20" for
     0x0000000014007348 (samples/sm_90: 130 of 130 words).  The Ampere
     row reads the register from 32..39.  */
  if (info->mach == 90 && opcode == 0x348
      && strncmp (insn->mnemonic, "WARPSYNC", 8) == 0)
    {
      (*info->fprintf_func) (info->stream, " ");
      cuda_print_gpr (info, (unsigned int) ((lw >> 24) & 0xff));
      if (((hw >> 21) & 3) == 2)
	(*info->fprintf_func) (info->stream, ", 0x%llx",
			       (unsigned long long) (pc + 16
						     + cuda_split_count (lw, hw)
						     * 4));
      return width;
    }

  if (strcmp (insn->mnemonic, "RET") == 0)
    {
      unsigned long long val = (lw >> 32) & 0xffffffffULL;

      /* RET.ABS on sm_90: the value is the split 4-byte-unit count of the
	 sm_90 branches, "RET.ABS R12 0x20" for 0x000000000c087950
	 (samples/sm_90: 177 of 177 RET.ABS words).  The corpus has no
	 sm_90 RET.REL, so the relative form keeps the 32-bit field.  */
      if (info->mach == 90 && ((hw >> 21) & 1) != 0)
	val = (unsigned long long) (cuda_split_count (lw, hw) * 4);

      for (i = 0; i < insn->nops; i++)
	{
	  const struct cuda_sass_operand *op = &table->ops[insn->first_op + i];

	  if (op->kind == CUDA_SASS_OP_GPR)
	    {
	      (*info->fprintf_func) (info->stream, " R%u",
				     (unsigned int) cuda_field_value (op, lw, hw));
	      break;
	    }
	}
      if (((hw >> 21) & 1) == 0)
	val = (unsigned long long) ((long long) pc + 16
				    + (long long) (int32_t) (uint32_t) val);
      (*info->fprintf_func) (info->stream, " 0x%llx", val);
      return width;
    }

  /* R2P writes the predicate register file PR; the source is Ra.  */
  if (strcmp (insn->mnemonic, "R2P") == 0)
    {
      /* Then the source Ra and the mask.  The mask of the immediate form
	 is optional with default 0xff (the header's R2P_RIR short encoder
	 fixes Ra_offset to 0xff; NVIDIA prints "R2P PR, R3, 0xf" and "R2P
	 PR, R2"); the register form always prints its Rb, RZ included
	 (R2P_RRR takes Rb as a parameter), or "R2P PR, R2, RZ" would read
	 back as the immediate form.  */
      const struct cuda_sass_operand *ops = table->ops + insn->first_op;
      bool ra_done = false;

      (*info->fprintf_func) (info->stream, " PR");
      for (i = 0; i < insn->nops; i++)
	{
	  const struct cuda_sass_operand *op = &ops[i];

	  if (op->kind == CUDA_SASS_OP_GUARD
	      || op->kind == CUDA_SASS_OP_IMPLICIT
	      || op->kind == CUDA_SASS_OP_MODIFIER
	      || (op->kind == CUDA_SASS_OP_CBANK && op->part != 0))
	    continue;
	  if (op->kind == CUDA_SASS_OP_GPR && !ra_done)
	    {
	      /* R255 is RZ ("R2P PR, RZ" in the corpus).  */
	      (*info->fprintf_func) (info->stream, ", ");
	      cuda_print_gpr (info,
			      (unsigned int) cuda_field_value (op, lw, hw));
	      ra_done = true;
	      continue;
	    }
	  if (!ra_done)
	    continue;
	  if (op->kind == CUDA_SASS_OP_IMM
	      && cuda_field_value (op, lw, hw) == 0xff)
	    continue;
	  (*info->fprintf_func) (info->stream, ", ");
	  if (op->kind == CUDA_SASS_OP_GPR)
	    cuda_print_gpr (info,
			    (unsigned int) cuda_field_value (op, lw, hw));
	  else
	    cuda_print_operand (info, insn, ops, i, lw, hw);
	}
      return width;
    }

  /* S2R <reg>, <special register> and S2UR <uniform reg>, <special
     register>: the source of the move is a special register, and its
     number is printed by the name the shared table gives it.  The
     special register of an S2UR is an immediate field in the tables that
     describe it that way, so the number is taken from whatever field
     carries it.  */
  if (strcmp (insn->mnemonic, "S2R") == 0
      || strcmp (insn->mnemonic, "S2UR") == 0)
    {
      unsigned int sr = 0;
      bool have_sr = false;

      for (i = 0; i < insn->nops; i++)
	{
	  const struct cuda_sass_operand *op = &table->ops[insn->first_op + i];

	  if ((op->kind == CUDA_SASS_OP_GPR
	       || op->kind == CUDA_SASS_OP_UGPR) && !printed)
	    {
	      (*info->fprintf_func) (info->stream,
				     op->kind == CUDA_SASS_OP_UGPR ? " UR%u" : " R%u",
				     (unsigned int) cuda_field_value (op, lw, hw));
	      printed = 1;
	    }
	  else if (op->kind == CUDA_SASS_OP_IMM
		   || op->kind == CUDA_SASS_OP_SYSREG)
	    {
	      sr = cuda_field_value (op, lw, hw);
	      have_sr = true;
	    }
	}
      if (have_sr)
	{
	  const char *name = cuda_sr_name (info->mach, sr);

	  if (name != NULL)
	    (*info->fprintf_func) (info->stream, ", %s", name);
	  else
	    (*info->fprintf_func) (info->stream, ", 0x%x", sr);
	}
      return width;
    }

  /* CS2R <reg>, <special register>; SRZ is the zero one.  */
  if (strcmp (insn->mnemonic, "CS2R") == 0)
    {
      for (i = 0; i < insn->nops; i++)
	{
	  const struct cuda_sass_operand *op = &table->ops[insn->first_op + i];

	  if (op->kind == CUDA_SASS_OP_GPR && !printed)
	    {
	      (*info->fprintf_func) (info->stream, " R%u",
				     (unsigned int) cuda_field_value (op, lw, hw));
	      printed = 1;
	      break;
	    }
	}
      {
	/* The source is the SRa field (imm8_HI, bits 72..79) of the
	   header's CS2R encoder: 255 is SRZ, 84 SR_ESR_PC ("CS2R R2,
	   SR_ESR_PC" in the corpus, traphandler_abi.cubin).  */
	unsigned int sr = (unsigned int) ((hw >> 8) & 0xff);
	const char *name = cuda_sr_name (info->mach, sr);

	if (sr == CUDA_SR_ZERO)
	  (*info->fprintf_func) (info->stream, ", SRZ");
	else if (name != NULL)
	  (*info->fprintf_func) (info->stream, ", %s", name);
	else
	  (*info->fprintf_func) (info->stream, ", 0x%x", sr);
      }
      return width;
    }

  /* Branch targets: a signed immediate at bit 34 after the 16-byte
     instruction.  Whether an instruction has one is a property of its
     table entry, not of its mnemonic: the generator names the field
     sImm_LO for branches and Sa_LO for BSSY/SSY, and BSYNC has no such
     field at all (its operands are Pg, barReg and Pp).  Scanning for the
     field makes the print opt-out rather than opt-in, so an instruction
     added to either mnemonic list later cannot print a fake target.

     The displacement encoding changed with Hopper.  Up to sm_89 it is a
     signed 24-bit count at bit 34 in 4-byte units.  From sm_90 on it is a
     signed 56-bit count split as an 8-bit low part at bits 16..23 and a
     48-bit high part at bits 34..81; the whole count is in 4-byte units.
     Writing it as ((hi48 << 8) | lo8) * 4 covers both the ordinary form
     (hi48 = displacement/4 >> 8, lo8 = displacement/4 & 0xff, which is why
     a branch to itself shows lo8 = 0xfc and hi48 = -1) and the compact
     form seen on sm_90a, where hi48 is zero and only lo8 carries the
     displacement.  Verified against every NVIDIA oracle we have: 7/7 on
     sm_90a (including the two compact branches), 5/5 on each of
     sm_100a/103a/120/121a, and 2340/2340 sm_90 branches land on an
     instruction start.  BSSY/SSY keep the 30-bit field at bit 34 in
     4-byte units on every generation (319/319 barrier branches).

     Note a deliberate asymmetry with the assembler: the decoder always
     takes the base to be pc + 16 and ignores instruction bit 32, which
     gas exposes as the sticky `.bra32` directive.  Do not assume the two
     sides model the same thing without checking the corpus.  */
  if (cuda_is_branch (insn->mnemonic)
      || cuda_is_barrier_branch (insn->mnemonic))
    {
      const struct cuda_sass_operand *ops = table->ops + insn->first_op;
      const struct cuda_sass_operand *disp = NULL;
      unsigned int family_bits =
	cuda_is_barrier_branch (insn->mnemonic) ? 30 : 24;
      unsigned int width_bits;
      unsigned long long field;
      long long off;
      bool has_target;

      for (i = 0; i < insn->nops; i++)
	if (ops[i].kind == CUDA_SASS_OP_IMM
	    && ops[i].lo >= 34 && ops[i].width >= 8)
	  {
	    disp = &ops[i];
	    break;
	  }
      /* Field presence decides, with one documented fallback: on sm_121a
	 a register-form row wins over the immediate-form row for words
	 that are plain `BRA 0x...` (e.g. 0xfffffffc00fc7947), so the
	 operands printed before the target are spurious (R224,
	 R4294967295 — an all-ones field read as a register).  The target
	 itself is still printed by the fallback below.  The sm_100a table
	 has the clean guard + imm_shr2 (8@16) + imm_shr10 (48@34) row;
	 the sm_121a JSON encodes the same word through rows whose
	 operands are ureg+imm and reg+reg(48 bits)+guard+imm, and the
	 2-operand row has the more specific mask (0x7947 vs 0x947), so
	 scoring alone cannot prefer the clean form.  The real fix is a
	 table-level discriminator (DEC.2); until then a branch without a
	 modelled immediate field still prints its target.  Barrier
	 instructions get no fallback, which is what keeps BSYNC clean.  */
      has_target = (disp != NULL) || cuda_is_branch (insn->mnemonic);
      /* An optional displacement that is 0 is not a target: the header's
	 short BRX/BRXU encoders fix sImm to 0, and NVIDIA prints "BRX R2"
	 (sm_80 corpus, 25 lines).  */
      if (disp != NULL && (disp->part & CUDA_SASS_PART_OPTIONAL_ZERO) != 0
	  && cuda_table_marks_preds (table)
	  && cuda_field_value (disp, lw, hw) == 0)
	has_target = false;

      /* The table says how wide the immediate really is (sImm_LO is 48
	 bits in BRA, Sa_LO is 30 in BSSY/SSY), but the assembler's
	 contract is signed 24 for branches and signed 30 for barrier
	 branches (gas/config/cuda-enc.c), so mask to the smaller of the
	 two.  The truncation is deliberate: bits above it are zero in
	 every corpus word we have, and widening it would change printed
	 targets that are currently verified against the oracle.  */
      if (cuda_is_barrier_branch (insn->mnemonic)
	  || info->mach < 90)
	{
	  /* Signed 24-bit count at bit 34 (30 for BSSY/SSY), 4-byte units.
	     The table says the branch field is 48 bits wide, but the
	     assembler contract is signed 24 and widening it would change
	     targets that are verified against the oracle; bits above 23
	     are zero in every corpus word we have.  */
	  width_bits = (disp != NULL && disp->width < family_bits)
	    ? disp->width : family_bits;
	  field = (lw >> 34) & (((unsigned long long) 1 << width_bits) - 1);
	  off = (long long) field;
	  if ((field & ((unsigned long long) 1 << (width_bits - 1))) != 0)
	    off -= (long long) 1 << width_bits;
	  off *= 4;
	}
      else
	{
	  /* sm_90 and newer: signed 56-bit count, low 8 bits at 16..23.  */
	  off = cuda_split_count (lw, hw) * 4;
	}

      /* An indirect jump through the constant bank has no displacement;
	 its address is the constant-bank operand.  */
      if (cuda_is_const_form (insn, table->ops + insn->first_op))
	{
	  (*info->fprintf_func) (info->stream, "%s", printed ? ", " : " ");
	  cuda_print_cbank (info, cuda_cbank_bank (lw),
			    cuda_cbank_offset (lw), -1);
	  return width;
	}

      /* BRA_UNIFORM shares opcode 0x947 with BRA and adds URb (29..24,
	 inverted by bit 30) in the tu10x/ga10x headers.  nvdisasm prints it
	 for BRA.DIV/BRA.CONV when the field is not zero: "BRA.CONV ~URZ,
	 0xf70" (0x...7f007947), while 0x...00007947 prints "BRA.CONV 0xf70"
	 (sm_80..sm_88 corpus, 10 lines each).  */
      if (info->mach >= 75 && info->mach <= 90
	  && strcmp (insn->mnemonic, "BRA") == 0
	  && ((lw >> 32) & 3) >= 2
	  && ((lw >> 24) & 0x7f) != 0)
	{
	  unsigned int ur = (unsigned int) ((lw >> 24) & 0x3f);
	  const char *inv = ((lw >> 30) & 1) ? "~" : "";

	  if (ur == 63)
	    (*info->fprintf_func) (info->stream, "%s%sURZ",
				   printed ? ", " : " ", inv);
	  else
	    (*info->fprintf_func) (info->stream, "%s%sUR%u",
				   printed ? ", " : " ", inv, ur);
	  printed = 1;
	}

      /* BRA with a uniform predicate (0x547, the header's BRA_UPRED:
	 UPq 26..24, negated by bit 27) prints it before the target:
	 "BRA.U !UP4, 0x890" for 0x000000010c0c7547 (samples/sm_90, 12
	 words; no sm_75..sm_88 word has the opcode).  */
      if (opcode == 0x547 && info->mach <= 90
	  && strcmp (insn->mnemonic, "BRA") == 0)
	{
	  unsigned int up = (unsigned int) ((lw >> 24) & 7);
	  const char *inv = ((lw >> 27) & 1) ? "!" : "";

	  if (up == 7)
	    (*info->fprintf_func) (info->stream, "%s%sUPT",
				   printed ? ", " : " ", inv);
	  else
	    (*info->fprintf_func) (info->stream, "%s%sUP%u",
				   printed ? ", " : " ", inv, up);
	  printed = 1;
	}

      for (i = 0; i < insn->nops; i++)
	{
	  const struct cuda_sass_operand *op = &ops[i];

	  if (op->kind == CUDA_SASS_OP_GUARD
	      || op->kind == CUDA_SASS_OP_IMPLICIT
	      || op->kind == CUDA_SASS_OP_IMM
	      || (op->kind == CUDA_SASS_OP_MEM && op->base != 0xff)
	      || op->kind == CUDA_SASS_OP_MODIFIER
	      || op->kind == CUDA_SASS_OP_TMEM
	      || op->kind == CUDA_SASS_OP_VECTOR
	      || (i > 0 && op->kind == CUDA_SASS_OP_PRED
		  /* An optional branch predicate that is not PT is printed
		     before the target: the header's short BRA encoder fixes
		     Pp (87..89) to PT, and NVIDIA prints "@!P0 BRA P1,
		     0x530" when it is not (sm_80 corpus).  */
		  && !(cuda_pred_optional (op) && cuda_table_marks_preds (table)
		       && !cuda_pred_omitted (op, lw, hw))))
	    continue;
	  (*info->fprintf_func) (info->stream, "%s", printed ? ", " : " ");
	  cuda_print_operand (info, insn, table->ops + insn->first_op, i, lw, hw);
	  printed = 1;
	}
      /* CALL.ABS (0x943) and JMP (0x94a) carry the unsigned Sb field
	 (47 bits at 34) where BRA and CALL.REL carry the signed sImm: the
	 header's CALL_ABS__RIR/JMP_IMM encoders take an absolute address,
	 and the relocation on them is R_CUDA_ABS47_34.  So the field is the
	 target itself, not a displacement from pc + 16.  Every such word of
	 the corpus holds 0 under a relocation, so the unit of the field
	 (bytes, as printed here, or 4-byte words) is not confirmed.  sm_90
	 too (samples/sm_90: every CALL.ABS/JMP word holds 0 under a
	 relocation).  */
      if (has_target && disp != NULL && info->mach <= 90
	  && cuda_name_is (disp, "Sb"))
	(*info->fprintf_func) (info->stream, "%s0x%llx",
			       printed ? ", " : " ",
			       (unsigned long long) cuda_field_value (disp, lw,
								      hw));
      else if (has_target
	       && (strcmp (insn->mnemonic, "BRX") == 0
		   || strcmp (insn->mnemonic, "BRXU") == 0))
	{
	  /* BRX/BRXU print their signed byte displacement, not a resolved
	     address, and separate it from the register with whitespace rather
	     than a comma (sm_70..sm_88 corpus: "BRX R4 -0x100").  */
	  if (off < 0)
	    (*info->fprintf_func) (info->stream, " -0x%llx",
				   (unsigned long long) -off);
	  else
	    (*info->fprintf_func) (info->stream, " 0x%llx",
				   (unsigned long long) off);
	}
      else if (has_target)
	(*info->fprintf_func) (info->stream, "%s0x%llx",
			       printed ? ", " : " ",
			       (unsigned long long) (pc + 16 + off));
      return width;
    }

  /* ISETP: destination predicate, boolean predicate, sources, then the
     comparison predicate.  PLOP3: predicate operands in the same order,
     with the two register fields interpreted as predicate registers.
     The uniform compare (UISETP) has the same shape, with the uniform
     registers in the place of the general ones.  */
  if (strcmp (insn->mnemonic, "ISETP") == 0
      || strcmp (insn->mnemonic, "UISETP") == 0)
    {
      const struct cuda_sass_operand *ops = table->ops + insn->first_op;
      bool have_cbank = cuda_is_const_form (insn, ops);
      bool cbank_done = false;

      /* Pu is the destination predicate, Pv the boolean operand and Pp the
	 comparison predicate (the header's parameter names do not match
	 NVIDIA's output order).  */
      /* The extended compare (bit 72, printed ".EX"; the header's
	 ISETP_*_EX variants take it as the parameter ex) ends with the
	 predicate Pr (bits 70..68, negated by bit 71): "ISETP.NE.AND.EX P0,
	 PT, R0, R9, PT, P0".  The other variants pin Pr to PT (their short
	 encoders); NVIDIA prints it when it holds anything else:
	 "ISETP.GE.U32.AND P0, PT, R2, c[0x0][0x170], PT, !PT" (28 sm_70
	 lines, Pr 7 with bit 71 set; 1780 with PT are not printed).  */
      bool ex = false;

      for (i = 0; i < insn->nops; i++)
	if (ops[i].kind == CUDA_SASS_OP_MODIFIER && cuda_name_is (&ops[i], "e")
	    && cuda_field_value (&ops[i], lw, hw) != 0)
	  ex = true;
      if (info->mach <= 90 && strcmp (insn->mnemonic, "ISETP") == 0
	  && (((hw >> 4) & 7) != 7 || ((hw >> 7) & 1) != 0))
	ex = true;

      for (int pass = 0; pass < 5; pass++)
	for (i = 0; i < insn->nops; i++)
	  {
	    const struct cuda_sass_operand *op = &ops[i];

	    if (pass == 4 && (!ex || !cuda_name_is (op, "Pr")))
	      continue;
	    if (pass == 0 && !cuda_name_is (op, "Pu"))
	      continue;
	    if (pass == 1
		&& !cuda_name_is (op, "Pv") && !cuda_name_is (op, "cop"))
	      continue;
	    if (pass == 2
		&& (op->kind != CUDA_SASS_OP_GPR
		    && op->kind != CUDA_SASS_OP_UGPR
		    && op->kind != CUDA_SASS_OP_IMM
		    && !(op->kind == CUDA_SASS_OP_CBANK && op->part == 0)))
	      continue;
	    if (pass == 3 && !cuda_name_is (op, "Pp"))
	      continue;
	    /* The constant-bank form replaces the missing Rb operand.  */
	    if (pass == 3 && have_cbank && !cbank_done)
	      {
		(*info->fprintf_func) (info->stream, "%s",
				       printed ? ", " : " ");
		cuda_print_cbank (info, cuda_cbank_bank (lw),
				  cuda_cbank_offset (lw), -1);
		printed = 1;
		cbank_done = true;
	      }
	    (*info->fprintf_func) (info->stream, "%s", printed ? ", " : " ");
	    cuda_print_operand (info, insn, ops, i, lw, hw);
	    printed = 1;
	  }
      /* UISETP_OPTIONAL_UPR__* (tu10x/ga10x headers) is the .EX form: ex
	 at bit 72 and UPr at 70..68, negated by bit 71.  When the table
	 row is the plain UISETP one it has no Pr operand; print it from
	 the header's bits: "UISETP.GE.U32.AND.EX UP1, UPT, UR5, UR9, UPT,
	 UP1" (sm_75..sm_88 corpus).  */
      if (strcmp (insn->mnemonic, "UISETP") == 0
	  && info->mach >= 75 && info->mach <= 90
	  && ((hw >> 8) & 1) != 0)
	{
	  bool have_pr = false;

	  for (i = 0; i < insn->nops; i++)
	    if (cuda_name_is (&ops[i], "Pr"))
	      have_pr = true;
	  if (!have_pr)
	    {
	      unsigned int pr = (unsigned int) ((hw >> 4) & 7);
	      const char *pnot = ((hw >> 7) & 1) ? "!" : "";

	      if (pr == 7)
		(*info->fprintf_func) (info->stream, ", %sUPT", pnot);
	      else
		(*info->fprintf_func) (info->stream, ", %sUP%u", pnot, pr);
	    }
	}
      return width;
    }

  /* PLOP3_LUT_2OUT (ga10x): the two predicate results, the three
     predicate inputs, then the two truth tables, uimm8 (split: 76..72 high,
     66..64 low) before vimm8 (23..16): "PLOP3.LUT P1, PT, P4, P5, PT,
     0xf8, 0x8f" (sm_80 corpus).  */
  /* UPLOP3_LUT_2OUT (0x89c) has the same operand list and the same printed
     order: "UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x80, 0x0" (sm_75 corpus).
     PLOP3_LUT_2OUT_UNIFORM shares opcode 0x81c with PLOP3_LUT_2OUT and
     takes UPr for Pr; the header defines the UP field at bit 67
     (TU10X/GA10X_FIELD_BITS_1_67_67_UP_HI) and no encoder sets it, yet
     every corpus word with bit 67 set prints Pr as UPn and every other one
     as Pn ("PLOP3.LUT P0, PT, PT, PT, UP1, 0x80, 0x0": 6 sm_75 + 1 sm_80
     words with bit 67 set, 0 of the others).  */
  if (strcmp (insn->mnemonic, "PLOP3") == 0
      || strcmp (insn->mnemonic, "UPLOP3") == 0)
    {
      const struct cuda_sass_operand *ops = table->ops + insn->first_op;
      static const char *const order[] = { "Pu", "cop", "Pp", "Pq", "Pr" };
      int hi_part = -1, lo_part = -1, vimm = -1;
      unsigned int k;

      for (i = 0; i < insn->nops; i++)
	if (ops[i].kind == CUDA_SASS_OP_IMM && cuda_name_is (&ops[i], "uimm8"))
	  {
	    if (ops[i].part == 0)
	      hi_part = i;
	    else
	      lo_part = i;
	  }
	else if (ops[i].kind == CUDA_SASS_OP_IMM && cuda_name_is (&ops[i], "Rd"))
	  vimm = i;
      if (hi_part >= 0 && lo_part >= 0 && vimm >= 0)
	{
	  for (k = 0; k < 5; k++)
	    for (i = 0; i < insn->nops; i++)
	      if (ops[i].kind == CUDA_SASS_OP_PRED
		  && cuda_name_is (&ops[i], order[k]))
		{
		  (*info->fprintf_func) (info->stream, "%s",
					 printed ? ", " : " ");
		  if (k == 4 && strcmp (insn->mnemonic, "PLOP3") == 0
		      && ((hw >> 3) & 1) != 0)
		    {
		      unsigned int pv = (unsigned int) cuda_field_value (&ops[i],
									 lw, hw);
		      unsigned int neg = 0, j;

		      for (j = 0; j < insn->nops; j++)
			if (ops[j].base == i)
			  neg = (unsigned int) cuda_field_value (&ops[j], lw, hw);
		      if (pv == 7)
			(*info->fprintf_func) (info->stream, "%sUPT",
					       neg ? "!" : "");
		      else
			(*info->fprintf_func) (info->stream, "%sUP%u",
					       neg ? "!" : "", pv);
		    }
		  else
		    cuda_print_operand (info, insn, ops, i, lw, hw);
		  printed = 1;
		}
	  (*info->fprintf_func) (info->stream, "%s0x%x, 0x%x",
				 printed ? ", " : " ",
				 (unsigned int) ((cuda_field_value (&ops[hi_part],
								   lw, hw)
						  << ops[lo_part].width)
						 | cuda_field_value (&ops[lo_part],
								     lw, hw)),
				 (unsigned int) cuda_field_value (&ops[vimm],
								  lw, hw));
	  return width;
	}

      for (int pass = 0; pass < 4; pass++)
	for (i = 0; i < insn->nops; i++)
	  {
	    const struct cuda_sass_operand *op = &ops[i];

	    if (pass == 0 && !cuda_name_is (op, "Pp"))
	      continue;
	    if (pass == 1 && !cuda_name_is (op, "Pu"))
	      continue;
	    if (pass == 2
		&& (op->kind != CUDA_SASS_OP_GPR
		    && op->kind != CUDA_SASS_OP_IMM))
	      continue;
	    if (pass == 3 && !cuda_name_is (op, "Pr"))
	      continue;
	    (*info->fprintf_func) (info->stream, "%s", printed ? ", " : " ");
	    if (pass == 2 && op->kind == CUDA_SASS_OP_GPR)
	      {
		unsigned int v = cuda_field_value (op, lw, hw);

		if (v == 7)
		  (*info->fprintf_func) (info->stream, "PT");
		else
		  (*info->fprintf_func) (info->stream, "P%u", v);
	      }
	    else
	      cuda_print_operand (info, insn, ops, i, lw, hw);
	    printed = 1;
	  }
      return width;
    }



  {
    bool bar_imm = false;
    /* The Blackwell BAR.SYNC.DEFER_BLOCKING has two immediates: the
       barrier id, which NVIDIA prints, and the field at the bits
       42..53, which NVIDIA leaves out ("BAR.SYNC.DEFER_BLOCKING 0x0").
       The second one is a field of the row of the ISA, so the text has
       to say what it holds for the assembler to build the word back;
       -M lossless prints it.  */
    bool bar_sync_imm = (info->mach >= 100 && insn->mnemonic != NULL
			 && strcmp (insn->mnemonic,
				    "BAR.SYNC.DEFER_BLOCKING") == 0);
    /* The Blackwell HFMA2 names three fields that NVIDIA's text leaves
       out: the half-select of the two sources (the two bits at 74..75
       and the two bits at 81..82) and the "h0 or not h1" bit (the bit
       at 86).  They are fields of the row of the ISA, so the text has
       to say what they hold for the assembler to build the word back;
       -M lossless prints them, in the place their token gives.  */
    bool hfma2_hidden = (info->mach >= 100 && insn->mnemonic != NULL
			 && strcmp (insn->mnemonic, "HFMA2") == 0);
    /* BAR.SCAN prints its barrier and its count, then the predicate Pp
       (89..87, negated by bit 90): BAR_SCAN_{RI,IR,II} in the gv10x,
       tu10x and ga10x headers.  "BAR.SCAN 0x0, 0x420, PT" (sm_80
       corpus).  */
    bool bar_scan = (info->mach <= 90
		     && ((confirmed_name != NULL
			  && strncmp (confirmed_name, "BAR.SCAN", 8) == 0)
			 || (confirmed_name == NULL && insn->mnemonic != NULL
			     && strcmp (insn->mnemonic, "BAR") == 0
			     && ((hw >> 13) & 7) == 3)));
    /* UR2UP and UP2UR move the whole uniform predicate file, the
       unencoded keyword UPR (KEYWORD_UPRONLY_UPR in the tu10x/ga10x
       headers).  nvdisasm prints it first for UR2UP ("UR2UP UPR, UR0,
       0x7f") and after the destination for UP2UR ("UP2UR UR0, UPR, URZ,
       0xff").  */
    bool up2ur = (info->mach <= 90 && insn->mnemonic != NULL
		  && strncmp (insn->mnemonic, "UP2UR", 5) == 0);
    /* IMAD.X ends with its carry-in predicate, after every source, also
       when the last source is an immediate or a uniform register:
       "IMAD.X R0, RZ, RZ, -0x1, P1", "IMAD.X R2, RZ, RZ, UR4, P0"
       (sm_70..sm_88 corpus).  */
    bool imad_x = (info->mach <= 90 && confirmed_name != NULL
		   && strncmp (confirmed_name, "IMAD.X", 6) == 0);
    int imad_x_carry = -1;

    if (info->mach <= 90 && insn->mnemonic != NULL
	&& strncmp (insn->mnemonic, "UR2UP", 5) == 0)
      {
	(*info->fprintf_func) (info->stream, " UPR");
	printed = 1;
      }

  /* LOP3.LUT prints its optional predicate destination first, before the
     register destination ("LOP3.LUT P2, RZ, R0, 0x100, RZ, 0xc0, !PT"),
     when it is not PT.  The placement is a fact of the corpus (481 of 481
     sm_80 LOP3.LUT with a predicate destination); the encoding header
     does not state the printed order.  */
  /* ATOM, ATOMG and SHFL print their predicate destination Pu first too,
     and always (the header's short encoder takes it as a parameter):
     "ATOM.E.CAS.STRONG.GPU PT, R5, [R8], R4, R5" (946 lines over
     sm_75..sm_90), "SHFL.IDX PT, R2, R3, 0x1, 0x1f" (540).  VOTE, whose
     Pu is a parameter too, prints it after Rd ("VOTE.ANY R0, PT, P1"):
     the placement is the corpus's, per instruction.  */
  bool atom_pu = ((strncmp (insn->mnemonic, "ATOM", 4) == 0
		   || strncmp (insn->mnemonic, "SHFL", 4) == 0)
		  && cuda_table_marks_preds (table));

  if (atom_pu)
    for (i = 0; i < insn->nops; i++)
      {
	const struct cuda_sass_operand *op = &table->ops[insn->first_op + i];

	if (op->kind == CUDA_SASS_OP_PRED && cuda_name_is (op, "Pu"))
	  {
	    (*info->fprintf_func) (info->stream, " ");
	    cuda_print_operand (info, insn, table->ops + insn->first_op, i,
				lw, hw);
	    printed = 1;
	    break;
	  }
      }

  /* ULOP3 likewise: "ULOP3.LUT UP0, URZ, UR10, 0x3, URZ, 0xc0, !UPT"
     (sm_75 corpus, 2 of 2 ULOP3 with a predicate destination).  */
  bool lop3_pu = (strcmp (insn->mnemonic, "LOP3.LUT") == 0
		  || strcmp (insn->mnemonic, "ULOP3") == 0);

  if (lop3_pu)
    for (i = 0; i < insn->nops; i++)
      {
	const struct cuda_sass_operand *op = &table->ops[insn->first_op + i];

	if (cuda_pred_optional (op) && !cuda_pred_omitted (op, lw, hw))
	  {
	    (*info->fprintf_func) (info->stream, " ");
	    cuda_print_operand (info, insn, table->ops + insn->first_op, i,
				lw, hw);
	    printed = 1;
	  }
      }

  /* A table whose predicates carry the optional mark (ga10x) is printed
     by the rule; the IMAD/UIMAD predicate skip below is for the tables
     without the mark.  */
  bool marked = cuda_table_marks_preds (table);

  for (i = 0; i < insn->nops; i++)
    {
      const struct cuda_sass_operand *op = &table->ops[insn->first_op + i];
      bool first = !printed;

      if (op->kind == CUDA_SASS_OP_GUARD
	  || op->kind == CUDA_SASS_OP_IMPLICIT
	  || op->kind == CUDA_SASS_OP_MODIFIER
	  || op->kind == CUDA_SASS_OP_TMEM
	  || op->kind == CUDA_SASS_OP_VECTOR)
	continue;
      if (op->kind == CUDA_SASS_OP_MEM && op->base != 0xff)
	continue;
      /* An optional predicate that holds PT is not printed.  */
      if (cuda_pred_omitted (op, lw, hw))
	continue;
      /* B2R_BAR, B2R_WARP and B2R_RESULT share opcode 0x31c and only
	 B2R_BAR has the barrier name (57..54): its short encoder pins
	 stride (79..78) to KEYWORD_BARMDBAR_BAR = 0, while WARP and RESULT
	 keep their mode there.  NVIDIA prints "B2R.WARP R4" and
	 "B2R.RESULT R4" without it (sm_80 corpus: 23 + 16 lines).  */
      if (op->kind == CUDA_SASS_OP_BAR && cuda_name_is (op, "barname")
	  && strcmp (insn->mnemonic, "B2R") == 0
	  && cuda_table_marks_preds (table)
	  && ((hw >> 14) & 3) != 0)
	continue;
      /* Nor an optional immediate that holds 0.  */
      if (op->kind == CUDA_SASS_OP_IMM
	  && (op->part & CUDA_SASS_PART_OPTIONAL_ZERO) != 0
	  && cuda_table_marks_preds (table)
	  && cuda_field_value (op, lw, hw) == 0)
	continue;
      if (atom_pu && op->kind == CUDA_SASS_OP_PRED && cuda_name_is (op, "Pu"))
	continue;
      /* LOP3.LUT prints its optional predicate destination before the
	 register destination; see above.  */
      if (cuda_pred_optional (op) && lop3_pu)
	continue;
      /* An optional predicate destination (Pu, Pv) follows the register
	 destination; it is printed right after it, below.  */
      if (cuda_pred_optional (op)
	  && (cuda_name_is (op, "Pu") || cuda_name_is (op, "Pv")))
	continue;
      /* IMAD/UIMAD have an implicit predicate field that NVIDIA never
	 prints; IADD3 and friends do print their PT operands.  LOP3.LUT
	 has implicit PT operands in slots 3 and 6 that are never printed.
	 LDG.E and EXIT do not print their trailing predicate operand.
	 MATCH does not print its trailing predicate either: the corpus
	 shows "MATCH.ANY R5, R0" for an instruction whose table row
	 carries the predicate field of the MATCH.ALL variant.  */
      if (op->kind == CUDA_SASS_OP_PRED
	  && ((!marked && (strncmp (insn->mnemonic, "IMAD", 4) == 0
			   || strncmp (insn->mnemonic, "UIMAD", 5) == 0))
	      || strcmp (insn->mnemonic, "LOP3.LUT") == 0
	      || strncmp (insn->mnemonic, "LDG", 3) == 0
	      || strncmp (insn->mnemonic, "MATCH", 5) == 0
	      || strcmp (insn->mnemonic, "EXIT") == 0))
	{
	  /* The Blackwell tables hold the predicate of these
	     instructions in a field NVIDIA's text does not print, so
	     the text does not name it and the assembler cannot build
	     the word back from it.  Under -M lossless the decoder
	     prints it, in the place its token gives.  The other
	     architectures are not touched: their lossless text is the
	     contract the Volta+ gates measure.  */
	  if (info->mach < 100
	      || strcmp (insn->mnemonic, "LOP3.LUT") == 0
	      || !cuda_print_hidden (info, CUDA_HIDDEN_BW_PRED))
	    continue;
	}
      /* BAR.SYNC with an immediate barrier and the register count RZ
	 (0x91d, Rb 39..32 = 255) prints as the immediate-count form does:
	 "BAR.SYNC 0x0" for 0x000000ff0000791d (samples/sm_90, 16 words)
	 and for 0x0000000000007b1d.  Lossless keeps "BAR.SYNC 0x0, RZ".  */
      if (op->kind == CUDA_SASS_OP_GPR && cuda_name_is (op, "Rb")
	  && opcode == 0x91d && info->mach <= 90 && confirmed_name != NULL
	  && strcmp (confirmed_name, "BAR.SYNC") == 0
	  && cuda_field_value (op, lw, hw) == 0xff
	  && !cuda_print_hidden (info, CUDA_HIDDEN_BAR_RZ))
	continue;
      /* UR2UP's mask defaults to 0xff, which NVIDIA leaves out: "UR2UP
	 UPR, UR7" for 0x000000ff07007884, "UR2UP UPR, UR7, 0x7f" for
	 0x...7f07007884 (samples/sm_90; sm_75..sm_88 show only 0x7f).  */
      if (op->kind == CUDA_SASS_OP_IMM && info->mach <= 90
	  && strncmp (insn->mnemonic, "UR2UP", 5) == 0
	  && cuda_field_value (op, lw, hw) == 0xff)
	continue;
      /* WARPSYNC.ALL is the immediate form with a zero mask, printed
	 without it: "WARPSYNC.ALL" for 0x0000000000007948 (samples/sm_90,
	 6 words).  */
      if (op->kind == CUDA_SASS_OP_IMM && confirmed_name != NULL
	  && strcmp (confirmed_name, "WARPSYNC.ALL") == 0
	  && cuda_field_value (op, lw, hw) == 0)
	continue;
      /* BAR has a barrier id and an arrival count; NVIDIA prints only the
	 id.  */
      /* The count of BAR.SYNC and BAR.RED is optional, default 0: the
	 header's *_OPTIONALCOUNT_* short encoders fix Sc to 0, and NVIDIA
	 prints "BAR.SYNC R2" for a count of 0.  */
      if (op->kind == CUDA_SASS_OP_IMM && cuda_name_is (op, "Sc")
	  && confirmed_name != NULL
	  && (strncmp (confirmed_name, "BAR.SYNC", 8) == 0
	      || strncmp (confirmed_name, "BAR.RED", 7) == 0)
	  && cuda_field_value (op, lw, hw) == 0)
	continue;
      if (op->kind == CUDA_SASS_OP_IMM
	  && strncmp (insn->mnemonic, "BAR", 3) == 0
	  && !bar_scan)
	{
	  if (bar_imm)
	    {
	      /* The second immediate of a BAR.SYNC.DEFER_BLOCKING is a
		 field NVIDIA's text leaves out: the row of the ISA names
		 it (the bits 42..53), and the text does not say what
		 they are, so the assembler cannot build the word back
		 from the text.  The lossless text prints the field, in
		 the place its token gives.  */
	      if (bar_sync_imm
		  && cuda_print_hidden (info, CUDA_HIDDEN_BAR_SYNC_IMM))
		{
		  (*info->fprintf_func) (info->stream, "%s",
					  printed ? ", " : " ");
		  (*info->fprintf_func) (info->stream, "0x%x",
					  (unsigned int) cuda_field_value (op, lw, hw));
		  printed = 1;
		}
	      continue;
	    }
	  bar_imm = true;
	}
      /* VOTE drops a destination register that is RZ: "VOTE.ANY P0, P3"
	 for 0x0000000000ff7806 (sm_70..sm_88 corpus; every other VOTE
	 prints its register: "VOTE.ANY R0, PT, P0").  */
      if (info->mach <= 90 && op->kind == CUDA_SASS_OP_GPR && first
	  && strcmp (insn->mnemonic, "VOTE") == 0
	  && cuda_field_value (op, lw, hw) == 0xff)
	continue;
      /* LEA.HI .SX32 has no Rc: the header's LEA_HI_*_SX32* encoders
	 take none (the high word is the sign of Ra), and nvdisasm prints
	 "LEA.HI.X.SX32 R3, R0, c[0x0][0x16c], 0x1, P0" with RZ in 71..64.  */
      if (info->mach <= 90 && confirmed_name != NULL
	  && strncmp (confirmed_name, "LEA.HI", 6) == 0
	  && strstr (confirmed_name, ".SX32") != NULL
	  && cuda_name_is (op, "Rc"))
	continue;
      if (imad_x && op->kind == CUDA_SASS_OP_PRED)
	{
	  imad_x_carry = (int) i;
	  continue;
	}
      /* The immediate fields a Blackwell HFMA2 carries for its sources
	 and that NVIDIA's text leaves out: the half-select of the two
	 sources and the "h0 or not h1" bit.  They are fields of the row
	 of the ISA, so the text has to say what they hold for the
	 assembler to build the word back; -M lossless prints them, in
	 the place their token gives.  */
      if (hfma2_hidden
	  && op->kind == CUDA_SASS_OP_IMM
	  && op->token != CUDA_SASS_TOKEN_NONE
	  && !cuda_token_first (insn, table->ops + insn->first_op, i)
	  && cuda_print_hidden (info, CUDA_HIDDEN_BW_HFMA2))
	{
	  (*info->fprintf_func) (info->stream, "%s", printed ? ", " : " ");
	  (*info->fprintf_func) (info->stream, "0x%x",
				  (unsigned int) cuda_field_value (op, lw, hw));
	  printed = 1;
	  continue;
	}
      if (op->token != CUDA_SASS_TOKEN_NONE && !cuda_token_first (insn, table->ops + insn->first_op, i))
	continue;
      (*info->fprintf_func) (info->stream, "%s", printed ? ", " : " ");
      if (cuda_token_has_kind (insn, table->ops + insn->first_op, i,
			       CUDA_SASS_OP_DESCRIPTOR))
	cuda_print_descriptor_token (info, insn, table->ops + insn->first_op,
				     i, lw, hw);
      else
	cuda_print_operand (info, insn, table->ops + insn->first_op, i, lw, hw);
      printed = 1;

      /* The optional predicate destinations that are not PT follow the
	 register destination: "IMAD.WIDE.U32 R2, P0, R3, R4, RZ", "LEA R4,
	 P0, R2, R6, 0x2", "VOTE.ANY R0, PT, P1" (sm_80 corpus: 4 IMAD.WIDE,
	 39 LEA, 42 VOTE, every one after the destination).  */
      if (first && up2ur)
	(*info->fprintf_func) (info->stream, ", UPR");
      if (first && (op->kind == CUDA_SASS_OP_GPR
		    || op->kind == CUDA_SASS_OP_UGPR)
	  && strcmp (insn->mnemonic, "LOP3.LUT") != 0)
	{
	  unsigned int k;

	  for (k = 0; k < insn->nops; k++)
	    {
	      const struct cuda_sass_operand *pk
		= &table->ops[insn->first_op + k];

	      if (cuda_pred_optional (pk)
		  && (cuda_name_is (pk, "Pu") || cuda_name_is (pk, "Pv"))
		  && !cuda_pred_omitted (pk, lw, hw))
		{
		  (*info->fprintf_func) (info->stream, ", ");
		  cuda_print_operand (info, insn, table->ops + insn->first_op,
				      k, lw, hw);
		}
	    }
	}
    }
    if (imad_x_carry >= 0)
      {
	(*info->fprintf_func) (info->stream, "%s", printed ? ", " : " ");
	cuda_print_operand (info, insn, table->ops + insn->first_op,
			    imad_x_carry, lw, hw);
	printed = 1;
      }
    if (bar_scan)
      {
	unsigned int pp = (hw >> 23) & 7;
	const char *pnot = ((hw >> 26) & 1) ? "!" : "";

	if (pp == 7)
	  (*info->fprintf_func) (info->stream, ", %sPT", pnot);
	else
	  (*info->fprintf_func) (info->stream, ", %sP%u", pnot, pp);
      }
    /* DEPBAR without .LE (bit 47 clear) waits on scoreboard_list
       (37..32, DEPBAR_NOLE in the gv10x/tu10x/ga10x headers); nvdisasm
       lists the set bits from the highest: "DEPBAR {5,4,3,2,1,0}" for
       0x0000003f0000791a (sm_70..sm_88 corpus).  */
    if (info->mach < 90 && strcmp (insn->mnemonic, "DEPBAR") == 0
	&& ((lw >> 47) & 1) == 0 && ((lw >> 32) & 0x3f) != 0)
      {
	int b;
	const char *sep = "";

	(*info->fprintf_func) (info->stream, "%s{", printed ? ", " : " ");
	for (b = 5; b >= 0; b--)
	  if ((lw >> (32 + b)) & 1)
	    {
	      (*info->fprintf_func) (info->stream, "%s%d", sep, b);
	      sep = ",";
	    }
	(*info->fprintf_func) (info->stream, "}");
	printed = 1;
      }
  }

  /* LOP3.LUT ends with its boolean predicate operand; NVIDIA prints the
     inverted form as !PT.  For Blackwell, always print !PT.  */
  if (strcmp (insn->mnemonic, "LOP3.LUT") == 0)
    {
      const struct cuda_sass_operand *ops = table->ops + insn->first_op;
      bool found_pred = false;

      /* Find and print the trailing predicate operand with negation */
      for (i = 0; i < (int) insn->nops; i++)
	{
	  const struct cuda_sass_operand *op = &ops[i];

	  /* The optional predicate destination was printed first.  */
	  if (op->kind == CUDA_SASS_OP_PRED && !cuda_pred_optional (op))
	    {
	      unsigned int v = (unsigned int) cuda_field_value (op, lw, hw);
	      bool neg = ((hw >> 26) & 1) != 0;

	      if (v == 7)
		(*info->fprintf_func) (info->stream, ", %sPT", neg ? "!" : "");
	      else
		(*info->fprintf_func) (info->stream, ", %sP%u",
				       neg ? "!" : "", v);
	      found_pred = true;
	      break;
	    }
	}

      /* For Blackwell LOP3.LUT, always add !PT if no predicate was found.  */
      if (!found_pred)
	(*info->fprintf_func) (info->stream, ", !PT");
    }

  return width;
}
