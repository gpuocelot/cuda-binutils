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

#include "cuda-sass.h"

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
  if (mach >= 80 && mach <= 99)
    return &cuda_sass_ga10x_table;
  return NULL;
}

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

/* Find the best encoding for one instruction.

   Several encodings may share the low-12 opcode.  Each carries the bits it
   fixes (FMASK/FVAL) and the opcode extension bit 91 it applies to.  We pick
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
  unsigned int best_score = 0;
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
      unsigned int score;

      if (insn->bit91 != CUDA_SASS_BIT91_ANY && insn->bit91 != bit91)
	continue;
      if ((lw & insn->fmask_lo) != insn->fval_lo
	  || (hw & insn->fmask_hi) != insn->fval_hi)
	continue;

      if (insn->bit91 == bit91)
	have_exact_bit91 = true;

      /* Fixed bits decide between layout variants; an exact bit-91 entry
	 only breaks ties between equally specific encodings.  */
      score = 2 * (cuda_popcount64 (insn->fmask_lo)
		   + cuda_popcount64 (insn->fmask_hi));
      if (insn->bit91 == bit91)
	score += 1;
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

static void
cuda_print_operand (disassemble_info *info,
		    const struct cuda_sass_insn *insn,
		    const struct cuda_sass_operand *ops,
		    unsigned int i,
		    unsigned long long lw, unsigned long long hw)
{
  const struct cuda_sass_operand *op = &ops[i];

  if (op->kind == CUDA_SASS_OP_GPR || op->kind == CUDA_SASS_OP_UGPR)
    {
      unsigned int v = cuda_field_value (op, lw, hw);
      const char *prefix = op->kind == CUDA_SASS_OP_UGPR ? "UR" : "R";

      if (i + 1 < insn->nops
	  && ops[i + 1].kind == CUDA_SASS_OP_MEM
	  && ops[i + 1].base == i)
	{
	  unsigned int off = cuda_field_value (&ops[i + 1], lw, hw);
	  (*info->fprintf_func) (info->stream, "[%s%u+0x%x]",
				 prefix, v, off);
	  return;
	}

      if (v == 0xff)
	(*info->fprintf_func) (info->stream, "RZ");
      else
	(*info->fprintf_func) (info->stream, "%s%u", prefix, v);
    }
  else if (op->kind == CUDA_SASS_OP_IMM || op->kind == CUDA_SASS_OP_BAR)
    (*info->fprintf_func) (info->stream, "0x%llx",
			   cuda_field_value (op, lw, hw));
}

int
print_insn_cuda (bfd_vma pc, disassemble_info *info)
{
  bfd_byte buf[16];
  unsigned long long lw, hw;
  unsigned int opcode;
  unsigned int bit91;
  bool low_confidence;
  const struct cuda_sass_table *table;
  const struct cuda_sass_insn *insn;
  unsigned int i;
  int status;
  int printed = 0;
  int width;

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
  if (insn == NULL)
    {
      (*info->fprintf_func) (info->stream, ".word 0x%08llx, 0x%08llx",
			     lw, hw);
      return width;
    }

  for (i = 0; i < insn->nops; i++)
    {
      const struct cuda_sass_operand *op = &table->ops[insn->first_op + i];

      if (op->kind != CUDA_SASS_OP_GUARD)
	continue;
      {
	unsigned int v = cuda_field_value (op, lw, hw);
	if (v != 7)
	  (*info->fprintf_func) (info->stream, "@P%u ", v);
      }
    }

  (*info->fprintf_func) (info->stream, "%s", insn->mnemonic);

  /* Opt-in diagnostic for the 12-bit fallback: -M cuda=bit91.  The default
     output never changes, but a low-confidence match can be observed.  */
  if (low_confidence
      && info->disassembler_options != NULL
      && strstr (info->disassembler_options, "bit91") != NULL)
    (*info->fprintf_func) (info->stream, " /* bit91 */");

  for (i = 0; i < insn->nops; i++)
    {
      const struct cuda_sass_operand *op = &table->ops[insn->first_op + i];

      if (op->kind == CUDA_SASS_OP_GUARD
	  || op->kind == CUDA_SASS_OP_IMPLICIT
	  || op->kind == CUDA_SASS_OP_PRED)
	continue;
      if (op->kind == CUDA_SASS_OP_MEM && op->base != 0xff)
	continue;
      (*info->fprintf_func) (info->stream, "%s", printed ? ", " : " ");
      cuda_print_operand (info, insn, table->ops + insn->first_op, i, lw, hw);
      printed = 1;
    }

  return width;
}
