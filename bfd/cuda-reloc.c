/* NVIDIA CUDA (cubin) relocation application for BFD.
   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of BFD, the Binary File Descriptor library.

   This program is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 3 of the License, or
   (at your option) any later version.

   This program is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with this program; if not, write to the Free Software
   Foundation, Inc., 51 Franklin Street - Fifth Floor, Boston,
   MA 02110-1301, USA.  */

#ifdef CUDA_RELOC_STANDALONE
#include "cuda-reloc.h"
#else
#include "sysdep.h"
#include "bfd.h"
#include "libbfd.h"
#include "elf-bfd.h"
#include "cuda-reloc.h"
#endif

#include <string.h>

#include "elf/nvidia.h"

/* How the relocation value is computed before the bit actions are
   applied.  */
enum cuda_reloc_kind
{
  K_NONE,	/* no relocation */
  K_ADDR,	/* absolute address: S + A */
  K_GADDR,	/* generic address: S + A */
  K_HDRIDX,	/* driver-assigned header index */
  K_BINDLESS,	/* driver-assigned bindless offset */
  K_CBANK,	/* (bank << 16) | ((S + A) & 0xffff) */
  K_FDESC,	/* function descriptor address: S + A */
  K_PCREL,	/* S + A - P */
  K_INSTR,	/* whole-instruction replacement, passed to tools */
  K_SPECIAL	/* driver-specific, not statically applicable */
};

struct cuda_action
{
  uint8_t src_start;
  uint8_t num_bits;
  uint16_t dst_start;
};

struct cuda_reloc_op
{
  enum cuda_reloc_kind kind;
  struct cuda_action action[2];
};

/* The table is the CUDA driver's own relocation action table, indexed by
   R_CUDA_* type.  Geometry: field bits [dst_start, dst_start+num_bits)
   of the instruction receive bits [src_start, src_start+num_bits) of the
   value.  A zero-width second action means "absent".  */
static const struct cuda_reloc_op cuda_reloc_ops[] =
{
  { K_SPECIAL, { {  0,   0,   0 }, {  0,   0,   0 } } }, /* 0 NONE */
  { K_ADDR,    { {  0,  32,   0 }, {  0,   0,   0 } } }, /* 1 */
  { K_ADDR,    { {  0,  64,   0 }, {  0,   0,   0 } } }, /* 2 */
  { K_GADDR,   { {  0,  32,   0 }, {  0,   0,   0 } } }, /* 3 */
  { K_GADDR,   { {  0,  64,   0 }, {  0,   0,   0 } } }, /* 4 */
  { K_ADDR,    { {  0,  32,  26 }, {  0,   0,   0 } } }, /* 5 */
  { K_HDRIDX,  { {  0,  20,   0 }, {  0,   0,   0 } } }, /* 6 */
  { K_HDRIDX,  { {  0,  12,  20 }, {  0,   0,   0 } } }, /* 7 */
  { K_SPECIAL, { {  0,   0,   0 }, {  0,   0,   0 } } }, /* 8 */
  { K_SPECIAL, { {  0,   0,   0 }, {  0,   0,   0 } } }, /* 9 */
  { K_ADDR,    { {  0,  32,  26 }, {  0,   0,   0 } } }, /* 10 */
  { K_ADDR,    { { 32,  32,  26 }, {  0,   0,   0 } } }, /* 11 */
  { K_ADDR,    { {  0,  32,  23 }, {  0,   0,   0 } } }, /* 12 */
  { K_ADDR,    { {  0,  32,  23 }, {  0,   0,   0 } } }, /* 13 */
  { K_ADDR,    { { 32,  32,  23 }, {  0,   0,   0 } } }, /* 14 */
  { K_ADDR,    { {  0,  24,  26 }, {  0,   0,   0 } } }, /* 15 */
  { K_ADDR,    { {  0,  24,  23 }, {  0,   0,   0 } } }, /* 16 */
  { K_ADDR,    { {  0,  16,  26 }, {  0,   0,   0 } } }, /* 17 */
  { K_ADDR,    { {  0,  16,  23 }, {  0,   0,   0 } } }, /* 18 */
  { K_SPECIAL, { {  0,   0,   0 }, {  0,   0,   0 } } }, /* 19 */
  { K_SPECIAL, { {  0,   0,   0 }, {  0,   0,   0 } } }, /* 20 */
  { K_SPECIAL, { {  0,   0,   0 }, {  0,   0,   0 } } }, /* 21 */
  { K_BINDLESS,{ {  2,  13,  32 }, {  0,   0,   0 } } }, /* 22 */
  { K_BINDLESS,{ {  2,  13,  47 }, {  0,   0,   0 } } }, /* 23 */
  { K_CBANK,   { {  2,  18,  28 }, { 20,   1,  26 } } }, /* 24 */
  { K_CBANK,   { {  2,  14,  23 }, { 16,   5,  37 } } }, /* 25 */
  { K_SPECIAL, { {  0,   0,   0 }, {  0,   0,   0 } } }, /* 26 */
  { K_ADDR,    { {  0,   6,  31 }, {  0,   0,   0 } } }, /* 27 */
  { K_ADDR,    { {  0,   2,  47 }, {  0,   0,   0 } } }, /* 28 */
  { K_BINDLESS,{ {  2,  13,  41 }, {  0,   0,   0 } } }, /* 29 */
  { K_BINDLESS,{ {  2,  13,  45 }, {  0,   0,   0 } } }, /* 30 */
  { K_FDESC,   { {  0,  32,  23 }, {  0,   0,   0 } } }, /* 31 */
  { K_FDESC,   { {  0,  32,  23 }, {  0,   0,   0 } } }, /* 32 */
  { K_FDESC,   { { 32,  32,  23 }, {  0,   0,   0 } } }, /* 33 */
  { K_FDESC,   { {  0,  32,   0 }, {  0,   0,   0 } } }, /* 34 */
  { K_FDESC,   { {  0,  64,   0 }, {  0,   0,   0 } } }, /* 35 */
  { K_CBANK,   { {  0,  21,  26 }, {  0,   0,   0 } } }, /* 36 */
  { K_SPECIAL, { {  0,   0,   0 }, {  0,   0,   0 } } }, /* 37 */
  { K_CBANK,   { {  2,  14,  26 }, { 16,   5,  40 } } }, /* 38 */
  { K_CBANK,   { {  0,  21,  23 }, {  0,   0,   0 } } }, /* 39 */
  { K_PCREL,   { {  0,  24,  26 }, {  0,   0,   0 } } }, /* 40 */
  { K_PCREL,   { {  0,  24,  23 }, {  0,   0,   0 } } }, /* 41 */
  { K_ADDR,    { {  0,  32,  20 }, {  0,   0,   0 } } }, /* 42 */
  { K_ADDR,    { {  0,  32,  20 }, {  0,   0,   0 } } }, /* 43 */
  { K_ADDR,    { { 32,  32,  20 }, {  0,   0,   0 } } }, /* 44 */
  { K_ADDR,    { {  0,  24,  20 }, {  0,   0,   0 } } }, /* 45 */
  { K_ADDR,    { {  0,  16,  20 }, {  0,   0,   0 } } }, /* 46 */
  { K_FDESC,   { {  0,  32,  20 }, {  0,   0,   0 } } }, /* 47 */
  { K_FDESC,   { {  0,  32,  20 }, {  0,   0,   0 } } }, /* 48 */
  { K_FDESC,   { { 32,  32,  20 }, {  0,   0,   0 } } }, /* 49 */
  { K_CBANK,   { {  2,  19,  20 }, {  0,   0,   0 } } }, /* 50 */
  { K_BINDLESS,{ {  2,  13,  36 }, {  0,   0,   0 } } }, /* 51 */
  { K_HDRIDX,  { {  0,  20,   0 }, {  0,   0,   0 } } }, /* 52 */
  { K_INSTR,   { {  0,  64,   0 }, {  0,   0,   0 } } }, /* 53 */
  { K_CBANK,   { {  0,  21,  20 }, {  0,   0,   0 } } }, /* 54 */
  { K_ADDR,    { {  0,  32,  32 }, {  0,   0,   0 } } }, /* 55 */
  { K_ADDR,    { {  0,  32,  32 }, {  0,   0,   0 } } }, /* 56 */
  { K_ADDR,    { { 32,  32,  32 }, {  0,   0,   0 } } }, /* 57 */
  { K_ADDR,    { {  2,  47,  34 }, {  0,   0,   0 } } }, /* 58 */
  { K_ADDR,    { {  0,  16,  32 }, {  0,   0,   0 } } }, /* 59 */
  { K_ADDR,    { {  0,  24,  32 }, {  0,   0,   0 } } }, /* 60 */
  { K_FDESC,   { {  0,  32,  32 }, {  0,   0,   0 } } }, /* 61 */
  { K_FDESC,   { {  0,  32,  32 }, {  0,   0,   0 } } }, /* 62 */
  { K_FDESC,   { { 32,  32,  32 }, {  0,   0,   0 } } }, /* 63 */
  { K_CBANK,   { {  2,  19,  40 }, {  0,   0,   0 } } }, /* 64 */
  { K_BINDLESS,{ {  2,  14,  40 }, {  0,   0,   0 } } }, /* 65 */
  { K_CBANK,   { {  0,  21,  38 }, {  0,   0,   0 } } }, /* 66 */
  { K_INSTR,   { {  0, 128,   0 }, {  0,   0,   0 } } }, /* 67 */
  { K_SPECIAL, { {  0,   0,   0 }, {  0,   0,   0 } } }, /* 68 */
  { K_SPECIAL, { {  0,   0,   0 }, {  0,   0,   0 } } }, /* 69 */
  { K_ADDR,    { {  0,  32,  32 }, {  0,   0,   0 } } }, /* 70 */
  { K_SPECIAL, { { 32,  32,  32 }, {  0,   0,   0 } } }, /* 71 */
  { K_SPECIAL, { {  0,   0,   0 }, {  0,   0,   0 } } }, /* 72 */
  { K_SPECIAL, { {  0,   0,   0 }, {  0,   0,   0 } } }, /* 73 */
  { K_ADDR,    { {  0,  24,  40 }, {  0,   0,   0 } } }, /* 74 */
  { K_ADDR,    { {  2,   8,  16 }, { 10,  45,  34 } } }, /* 75 */
  { K_ADDR,    { {  0,   8,   0 }, {  0,   0,   0 } } }, /* 76 */
  { K_ADDR,    { {  8,   8,   0 }, {  0,   0,   0 } } }, /* 77 */
  { K_ADDR,    { { 16,   8,   0 }, {  0,   0,   0 } } }, /* 78 */
  { K_ADDR,    { { 24,   8,   0 }, {  0,   0,   0 } } }, /* 79 */
  { K_ADDR,    { { 32,   8,   0 }, {  0,   0,   0 } } }, /* 80 */
  { K_ADDR,    { { 40,   8,   0 }, {  0,   0,   0 } } }, /* 81 */
  { K_ADDR,    { { 48,   8,   0 }, {  0,   0,   0 } } }, /* 82 */
  { K_ADDR,    { { 56,   8,   0 }, {  0,   0,   0 } } }, /* 83 */
  { K_GADDR,   { {  0,   8,   0 }, {  0,   0,   0 } } }, /* 84 */
  { K_GADDR,   { {  8,   8,   0 }, {  0,   0,   0 } } }, /* 85 */
  { K_GADDR,   { { 16,   8,   0 }, {  0,   0,   0 } } }, /* 86 */
  { K_GADDR,   { { 24,   8,   0 }, {  0,   0,   0 } } }, /* 87 */
  { K_GADDR,   { { 32,   8,   0 }, {  0,   0,   0 } } }, /* 88 */
  { K_GADDR,   { { 40,   8,   0 }, {  0,   0,   0 } } }, /* 89 */
  { K_GADDR,   { { 48,   8,   0 }, {  0,   0,   0 } } }, /* 90 */
  { K_GADDR,   { { 56,   8,   0 }, {  0,   0,   0 } } }, /* 91 */
  { K_FDESC,   { {  0,   8,   0 }, {  0,   0,   0 } } }, /* 92 */
  { K_FDESC,   { {  8,   8,   0 }, {  0,   0,   0 } } }, /* 93 */
  { K_FDESC,   { { 16,   8,   0 }, {  0,   0,   0 } } }, /* 94 */
  { K_FDESC,   { { 24,   8,   0 }, {  0,   0,   0 } } }, /* 95 */
  { K_FDESC,   { { 32,   8,   0 }, {  0,   0,   0 } } }, /* 96 */
  { K_FDESC,   { { 40,   8,   0 }, {  0,   0,   0 } } }, /* 97 */
  { K_FDESC,   { { 48,   8,   0 }, {  0,   0,   0 } } }, /* 98 */
  { K_FDESC,   { { 56,   8,   0 }, {  0,   0,   0 } } }, /* 99 */
  { K_ADDR,    { {  0,  20,  44 }, {  0,   0,   0 } } }, /* 100 */
  { K_HDRIDX,  { {  0,  12,   0 }, {  0,   0,   0 } } }  /* 101 */
};

#define CUDA_RELOC_OPS_COUNT \
  (sizeof (cuda_reloc_ops) / sizeof (cuda_reloc_ops[0]))

/* Write the low NBITS bits of VALUE at instruction bit DST.  */
static void
cuda_write_bits (unsigned char *contents, uint64_t offset,
		 unsigned int dst, unsigned int nbits, uint64_t value)
{
  unsigned int i;

  for (i = 0; i < nbits; i++)
    {
      unsigned int bit = dst + i;
      unsigned char mask = (unsigned char) (1u << (bit % 8));

      if ((value >> i) & 1)
	contents[offset + bit / 8] |= mask;
      else
	contents[offset + bit / 8] &= (unsigned char) ~mask;
    }
}

static uint64_t
cuda_mask (unsigned int nbits)
{
  if (nbits >= 64)
    return ~(uint64_t) 0;
  return ((uint64_t) 1 << nbits) - 1;
}

/* Check that the field occupies bytes that exist in CONTENTS.  */
static int
cuda_check_field (size_t size, uint64_t offset, unsigned int dst,
		  unsigned int nbits, const char **errmsg)
{
  uint64_t need;

  if (nbits == 0)
    return 1;
  if (dst + (unsigned int) nbits > 128)
    {
      if (errmsg)
	*errmsg = "instruction field extends beyond 128 bits";
      return 0;
    }
  need = ((uint64_t) dst + nbits + 7) / 8;
  if (offset > size || need > size - offset)
    {
      if (errmsg)
	*errmsg = "relocation field extends past the end of the section";
      return 0;
    }
  return 1;
}

int
cuda_reloc_type_supported (unsigned int type)
{
  if (type >= CUDA_RELOC_OPS_COUNT)
    return 0;
  if (type == R_CUDA_NONE)
    return 1;
  if (type == R_CUDA_YIELD_OPCODE9_0
      || type == R_CUDA_YIELD_CLEAR_PRED4_87
      || type == R_CUDA_UNUSED_CLEAR32
      || type == R_CUDA_UNUSED_CLEAR64)
    return 1;
  if (type == R_CUDA_32_HI)
    return 1;
  switch (cuda_reloc_ops[type].kind)
    {
    case K_ADDR:
    case K_GADDR:
    case K_CBANK:
    case K_FDESC:
    case K_PCREL:
      return 1;
    default:
      return 0;
    }
}

const char *
cuda_reloc_unsupported_reason (unsigned int type)
{
  if (type >= CUDA_RELOC_OPS_COUNT)
    return "unknown relocation type";
  switch (type)
    {
    case R_CUDA_TEX_HEADER_INDEX:
    case R_CUDA_SAMP_HEADER_INDEX:
    case R_CUDA_SURF_HEADER_INDEX:
    case R_CUDA_SAMP_HEADER_INDEX_0:
      return "header index is assigned by the CUDA driver at load time";
    case R_CUDA_TEX_SLOT:
    case R_CUDA_SAMP_SLOT:
    case R_CUDA_SURF_SLOT:
    case R_CUDA_TEX_SLOT9_49:
      return "texture/sampler/surface slot is assigned by the driver";
    case R_CUDA_SURF_HW_DESC:
    case R_CUDA_SURF_HW_SW_DESC:
      return "surface descriptor is built by the driver";
    case R_CUDA_QUERY_DESC21_37:
      return "query descriptor is built by the driver";
    case R_CUDA_TEX_BINDLESSOFF13_32:
    case R_CUDA_TEX_BINDLESSOFF13_47:
    case R_CUDA_TEX_BINDLESSOFF13_41:
    case R_CUDA_TEX_BINDLESSOFF13_45:
    case R_CUDA_BINDLESSOFF13_36:
    case R_CUDA_BINDLESSOFF14_40:
      return "bindless offset is allocated by the driver";
    case R_CUDA_INSTRUCTION64:
    case R_CUDA_INSTRUCTION128:
      return "whole-instruction replacement is passed through to tools";
    default:
      break;
    }
  switch (cuda_reloc_ops[type].kind)
    {
    case K_HDRIDX:
      return "header index is assigned by the CUDA driver at load time";
    case K_BINDLESS:
      return "bindless offset is allocated by the driver";
    case K_INSTR:
      return "whole-instruction replacement is passed through to tools";
    case K_SPECIAL:
      return "relocation is driver-specific";
    default:
      return NULL;
    }
}

int
cuda_apply_reloc_at (unsigned char *contents, size_t size,
		     unsigned int elfclass, unsigned int type,
		     uint64_t offset, const cuda_reloc_value *value,
		     const char **errmsg)
{
  const struct cuda_reloc_op *op;
  uint64_t val;
  unsigned int i;

  if (errmsg)
    *errmsg = NULL;
  if (value == NULL)
    {
      if (errmsg)
	*errmsg = "no relocation value";
      return 0;
    }
  if (elfclass != 32 && elfclass != 64)
    {
      if (errmsg)
	*errmsg = "unsupported ELF class";
      return 0;
    }
  if (type >= CUDA_RELOC_OPS_COUNT)
    {
      if (errmsg)
	*errmsg = "unknown relocation type";
      return 0;
    }
  if (offset > size)
    {
      if (errmsg)
	*errmsg = "relocation offset is past the end of the section";
      return 0;
    }

  op = &cuda_reloc_ops[type];

  /* Special cases that are computable without driver state.  */
  switch (type)
    {
    case R_CUDA_NONE:
      return 1;

    case R_CUDA_YIELD_OPCODE9_0:
      /* The symbol is null; only the addend is used.  */
      if (!cuda_check_field (size, offset, 0, 9, errmsg))
	return 0;
      cuda_write_bits (contents, offset, 0, 9,
		       (uint64_t) value->addend & 0x1ff);
      return 1;

    case R_CUDA_YIELD_CLEAR_PRED4_87:
      if (!cuda_check_field (size, offset, 87, 4, errmsg))
	return 0;
      cuda_write_bits (contents, offset, 87, 4, 0);
      return 1;

    case R_CUDA_UNUSED_CLEAR32:
      if (!value->deleted)
	return 1;
      if (!cuda_check_field (size, offset, 0, 32, errmsg))
	return 0;
      cuda_write_bits (contents, offset, 0, 32, 0);
      return 1;

    case R_CUDA_UNUSED_CLEAR64:
      if (!value->deleted)
	return 1;
      if (!cuda_check_field (size, offset, 0, 64, errmsg))
	return 0;
      cuda_write_bits (contents, offset, 0, 64, 0);
      return 1;

    case R_CUDA_32_HI:
      /* The driver describes this one with the SPECIAL symbol kind but
	 still gives it an action taking the high half of the value.  */
      val = value->sym + (uint64_t) value->addend;
      break;

    default:
      switch (op->kind)
	{
	case K_ADDR:
	case K_GADDR:
	case K_FDESC:
	  val = value->sym + (uint64_t) value->addend;
	  break;

	case K_CBANK:
	  /* The actions address a packed value: a 16-bit offset in the
	     low half and the constant bank number above it.  */
	  val = (((uint64_t) value->bank & 0x1f) << 16)
		| ((value->sym + (uint64_t) value->addend) & 0xffff);
	  break;

	case K_PCREL:
	  val = value->sym + (uint64_t) value->addend - value->place;
	  break;

	default:
	  if (errmsg)
	    *errmsg = cuda_reloc_unsupported_reason (type);
	  return 0;
	}
      break;
    }

  for (i = 0; i < 2; i++)
    {
      const struct cuda_action *act = &op->action[i];
      uint64_t part;

      if (act->num_bits == 0)
	continue;
      if ((unsigned int) act->src_start + act->num_bits > 64)
	{
	  if (errmsg)
	    *errmsg = "relocation source field exceeds 64 bits";
	  return 0;
	}
      if (!cuda_check_field (size, offset, act->dst_start, act->num_bits,
			     errmsg))
	return 0;
      part = (val >> act->src_start) & cuda_mask (act->num_bits);
      cuda_write_bits (contents, offset, act->dst_start, act->num_bits, part);
    }
  return 1;
}

/* Read the implicit addend of a SHT_REL relocation.  */

static uint64_t
cuda_read_bits (const unsigned char *contents, uint64_t offset,
		unsigned int dst, unsigned int nbits)
{
  uint64_t v = 0;
  unsigned int i;

  for (i = 0; i < nbits; i++)
    {
      unsigned int bit = dst + i;

      if ((contents[offset + bit / 8] & (1u << (bit % 8))) != 0)
	v |= (uint64_t) 1 << i;
    }
  return v;
}

int
cuda_reloc_read_addend_at (const unsigned char *contents, size_t size,
			   unsigned int type, uint64_t offset,
			   int64_t *addend, const char **errmsg)
{
  const struct cuda_reloc_op *op;
  uint64_t v = 0;
  unsigned int covered = 0;
  unsigned int i;

  if (errmsg)
    *errmsg = NULL;
  if (addend == NULL || contents == NULL)
    {
      if (errmsg)
	*errmsg = "missing addend output or section contents";
      return 0;
    }
  if (type == R_CUDA_NONE)
    {
      *addend = 0;
      return 1;
    }
  if (type >= CUDA_RELOC_OPS_COUNT
      || !cuda_reloc_type_supported (type))
    {
      if (errmsg)
	*errmsg = "relocation type cannot carry an implicit addend";
      return 0;
    }

  op = &cuda_reloc_ops[type];
  switch (op->kind)
    {
    case K_CBANK:
    case K_HDRIDX:
    case K_BINDLESS:
    case K_INSTR:
    case K_SPECIAL:
      if (errmsg)
	*errmsg = "relocation type has no readable implicit addend";
      return 0;
    default:
      break;
    }

  for (i = 0; i < 2; i++)
    {
      const struct cuda_action *act = &op->action[i];
      uint64_t part;

      if (act->num_bits == 0)
	continue;
      if (!cuda_check_field (size, offset, act->dst_start, act->num_bits,
			     errmsg))
	return 0;
      part = cuda_read_bits (contents, offset, act->dst_start,
			     act->num_bits);
      v |= part << act->src_start;
      if (act->src_start + act->num_bits > covered)
	covered = act->src_start + act->num_bits;
    }

  if (covered > 0 && covered < 64 && ((v >> (covered - 1)) & 1) != 0)
    v |= ~cuda_mask (covered);

  *addend = (int64_t) v;
  return 1;
}

/* -------------------- SHT_CUDA_RELOCINFO -------------------- */

/* The section starts with a 16-byte header (the first word is 75, the
   number of R_CUDA types known to the producer) followed by 8-byte
   records.  */

#define CUDA_RELOCINFO_HEADER_SIZE 16

unsigned int
cuda_relocinfo_count (const unsigned char *data, size_t size)
{
  if (data == NULL || size < CUDA_RELOCINFO_HEADER_SIZE)
    return 0;
  return (unsigned int) ((size - CUDA_RELOCINFO_HEADER_SIZE) / 8);
}

int
cuda_relocinfo_get (const unsigned char *data, size_t size,
		    unsigned int idx, cuda_relocinfo_record *out)
{
  const unsigned char *p;

  if (out == NULL || idx >= cuda_relocinfo_count (data, size))
    return 0;
  p = data + CUDA_RELOCINFO_HEADER_SIZE + (size_t) idx * 8;
  out->kind = (uint16_t) (p[0] | (p[1] << 8));
  out->src_start = p[2];
  out->num_bits = p[3];
  out->dst_start = (uint16_t) (p[4] | (p[5] << 8));
  return 1;
}

/* Whether a record is one of the generic actions the template is known
   to contain.  Kinds 0..2 carry the byte-extraction families; kind 9 is
   the newer function-descriptor family.  */
static int
cuda_relocinfo_record_ok (const cuda_relocinfo_record *rec)
{
  int byte_aligned = (rec->src_start % 8) == 0 && rec->src_start <= 56;

  if (rec->num_bits == 0 || rec->num_bits > 64)
    return 0;
  if ((unsigned int) rec->src_start + rec->num_bits > 64)
    return 0;
  if ((unsigned int) rec->dst_start + rec->num_bits > 128)
    return 0;
  if (rec->kind <= 2)
    {
      if (byte_aligned && rec->num_bits == 8 && rec->dst_start == 0)
	return 1;
      if (rec->kind == 0 && rec->src_start == 0 && rec->num_bits == 20
	  && rec->dst_start == 44)
	return 1;
      return 0;
    }
  if (rec->kind == 9)
    {
      if (rec->src_start == 0 && rec->num_bits == 32 && rec->dst_start == 0)
	return 1;
      if (rec->src_start == 0 && rec->num_bits == 64 && rec->dst_start == 0)
	return 1;
      if (byte_aligned && rec->num_bits == 8 && rec->dst_start == 0)
	return 1;
    }
  return 0;
}

int
cuda_relocinfo_validate (const unsigned char *data, size_t size,
			 cuda_relocinfo_stats *stats, const char **errmsg)
{
  unsigned int count, i;
  cuda_relocinfo_stats local;

  if (errmsg)
    *errmsg = NULL;
  if (data == NULL || size < CUDA_RELOCINFO_HEADER_SIZE
      || (size - CUDA_RELOCINFO_HEADER_SIZE) % 8 != 0)
    {
      if (errmsg)
	*errmsg = "bad SHT_CUDA_RELOCINFO size";
      return 0;
    }
  if ((data[0] | (data[1] << 8) | (data[2] << 16)) == 0
      || data[4] != 0 || data[5] != 0 || data[6] != 0 || data[7] != 0)
    {
      if (errmsg)
	*errmsg = "bad SHT_CUDA_RELOCINFO header";
      return 0;
    }

  memset (&local, 0, sizeof local);
  count = cuda_relocinfo_count (data, size);
  for (i = 0; i < count; i++)
    {
      cuda_relocinfo_record rec;
      unsigned int reserved;

      if (!cuda_relocinfo_get (data, size, i, &rec))
	{
	  if (errmsg)
	    *errmsg = "truncated SHT_CUDA_RELOCINFO record";
	  return 0;
	}
      reserved = (unsigned int) (data[CUDA_RELOCINFO_HEADER_SIZE + i * 8 + 6]
				 | (data[CUDA_RELOCINFO_HEADER_SIZE + i * 8 + 7] << 8));
      if (reserved != 0)
	{
	  if (errmsg)
	    *errmsg = "nonzero reserved field in SHT_CUDA_RELOCINFO";
	  return 0;
	}
      if (!cuda_relocinfo_record_ok (&rec))
	{
	  if (errmsg)
	    *errmsg = "unknown SHT_CUDA_RELOCINFO action";
	  return 0;
	}
      if (rec.kind < 16)
	local.kinds[rec.kind]++;
      if (CUDA_RELOCINFO_HEADER_SIZE + (size_t) i * 8 >= 216)
	local.extended++;
      local.records++;
    }

  if (stats)
    *stats = local;
  return 1;
}

#ifdef __BFD_H_SEEN__

bool
cuda_apply_reloc (bfd *abfd, asection *sec, bfd_byte *contents,
		  const Elf_Internal_Rela *rel,
		  const Elf_Internal_Sym *symtab ATTRIBUTE_UNUSED,
		  const char *strtab ATTRIBUTE_UNUSED,
		  bfd_vma sym_value, bfd_signed_vma addend,
		  char **errmsg)
{
  cuda_reloc_value value;
  uint64_t offset;
  unsigned int type;
  int bits;
  const char *msg = NULL;

  if (rel == NULL || contents == NULL)
    {
      if (errmsg)
	*errmsg = "missing relocation or section contents";
      return false;
    }

  bits = bfd_get_arch_size (abfd);
  /* A cubin is always little-endian; r_info is already host-order.  */
  if (bits == 64)
    type = (unsigned int) (rel->r_info & 0xffffffff);
  else
    type = (unsigned int) ((rel->r_info >> 8) & 0xff);

  offset = rel->r_offset;
  value.sym = sym_value;
  value.addend = (int64_t) addend;
  value.place = (sec != NULL ? sec->vma : 0) + rel->r_offset;
  value.bank = 0;
  value.deleted = 0;

  if (!cuda_apply_reloc_at (contents, sec != NULL ? (size_t) sec->size : 0,
			    bits == 64 ? 64 : 32, type, offset, &value, &msg))
    {
      if (errmsg)
	*errmsg = (char *) msg;
      return false;
    }
  return true;
}

/* Set by the ld emulation when --apply-cuda-relocs is requested.  Kept
   here because this file is compiled once, while the ELF backend source
   is included by both the 32- and 64-bit target objects.  */

static bool cuda_apply_relocs_requested = false;

void
bfd_cuda_set_apply_relocs (bool value)
{
  cuda_apply_relocs_requested = value;
}

bool
bfd_cuda_get_apply_relocs (void)
{
  return cuda_apply_relocs_requested;
}

#endif /* __BFD_H_SEEN__ */
