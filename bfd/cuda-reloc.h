/* NVIDIA CUDA (cubin) relocation support for BFD.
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

#ifndef CUDA_RELOC_H
#define CUDA_RELOC_H

#include <stddef.h>
#include <stdint.h>

/* The engine below is deliberately free of BFD and host-endianness
   dependencies: a cubin instruction is a little-endian bit string and a
   relocation patches a bit range of it.  Bit 0 is the least significant
   bit of the first byte, exactly as stored in a cubin regardless of the
   host byte order.

   Every operation mirrors the action table that the CUDA driver itself
   uses (KNOWN_RELOC_INFO in the driver sources): a relocation is a list
   of up to two { source bit, width, destination bit } actions applied to
   a value derived from the symbol and the addend.  Types whose value is
   allocated by the driver at load time (texture/surface slot numbers,
   header indices, bindless offsets, query descriptors, instruction
   replacement) cannot be applied statically and are reported as
   unsupported rather than guessed.  */

/* Value of the symbol plus relocation context.  */
typedef struct cuda_reloc_value
{
  /* S: symbol value.  */
  uint64_t sym;
  /* A: explicit addend (zero for SHT_REL; the caller must extract the
     in-place addend before calling).  */
  int64_t addend;
  /* P: address of the relocated field, used by PC-relative types.
     For a relocatable section this is normally section VMA + r_offset.  */
  uint64_t place;
  /* Constant bank number for CBANK relocations (0 when unknown).  */
  uint32_t bank;
  /* Nonzero when the symbol has been deleted; UNUSED_CLEAR32/64 clear
     their field in that case and are a no-op otherwise.  */
  unsigned int deleted;
} cuda_reloc_value;

/* Apply one relocation to CONTENTS (SIZE bytes).  ELFCLASS is 32 or 64
   and selects the r_info layout only when the caller decodes it; the
   field geometry itself is class independent.  OFFSET is the byte
   offset of the field within CONTENTS.

   Returns 1 when the relocation was applied or intentionally had no
   effect, 0 on error or when the type cannot be applied statically.
   On failure *ERRMSG (when non-NULL) is set to a string literal.  */
extern int cuda_apply_reloc_at (unsigned char *contents, size_t size,
				unsigned int elfclass, unsigned int type,
				uint64_t offset,
				const cuda_reloc_value *value,
				const char **errmsg);

/* Read the implicit addend of a SHT_REL relocation from the instruction
   field(s) it occupies.  The field holds bits [src_start, src_start+nbits)
   of S+A; the function reconstructs them in value order and sign-extends
   from the highest covered source bit.  Returns 0 for types whose addend
   cannot be recovered (driver-assigned fields, instruction replacement,
   constant-bank forms).  */
extern int cuda_reloc_read_addend_at (const unsigned char *contents,
				      size_t size, unsigned int type,
				      uint64_t offset, int64_t *addend,
				      const char **errmsg);

/* Whether CUDA_APPLY_RELOC_AT can handle TYPE.  */
extern int cuda_reloc_type_supported (unsigned int type);

/* Reason why TYPE is not supported, or NULL when it is.  */
extern const char *cuda_reloc_unsupported_reason (unsigned int type);

/* One record of a SHT_CUDA_RELOCINFO (.nv.rel.action) section.  */
typedef struct cuda_relocinfo_record
{
  uint16_t kind;
  uint8_t src_start;
  uint8_t num_bits;
  uint16_t dst_start;
} cuda_relocinfo_record;

typedef struct cuda_relocinfo_stats
{
  unsigned int records;
  unsigned int kinds[16];
  unsigned int extended;	/* records beyond the 216-byte base payload */
} cuda_relocinfo_stats;

/* Number of records in a SHT_CUDA_RELOCINFO payload, or 0 when the
   payload is too short or truncated.  */
extern unsigned int cuda_relocinfo_count (const unsigned char *data,
					  size_t size);

/* Decode record IDX (0-based).  Returns 1 on success, 0 when IDX is out
   of range.  */
extern int cuda_relocinfo_get (const unsigned char *data, size_t size,
			       unsigned int idx, cuda_relocinfo_record *out);

/* Validate a SHT_CUDA_RELOCINFO payload against the layout and the
   action families used by the engine.  Returns 1 when valid, 0
   otherwise; on failure *ERRMSG explains.  STATS may be NULL.  */
extern int cuda_relocinfo_validate (const unsigned char *data, size_t size,
				    cuda_relocinfo_stats *stats,
				    const char **errmsg);

#ifdef __BFD_H_SEEN__
#include "elf-bfd.h"

/* BFD-facing wrapper used by elfNN-nvidia.c.  ELFCLASS is taken from
   ABFD, the relocation type from REL->r_info and P from SEC->vma +
   REL->r_offset.  SYMTAB/STRTAB are accepted for future diagnostics and
   may be NULL; SYM_VALUE and ADDEND are the already-resolved S and A.
   The constant-bank number is assumed to be zero here; callers that
   know it should use cuda_apply_reloc_at directly.  */
extern bool cuda_apply_reloc (bfd *abfd, asection *sec,
			      bfd_byte *contents,
			      const Elf_Internal_Rela *rel,
			      const Elf_Internal_Sym *symtab,
			      const char *strtab,
			      bfd_vma sym_value,
			      bfd_signed_vma addend,
			      char **errmsg);
#endif

/* The ld emulation asks the backend to apply relocations eagerly instead
   of preserving them for the loader (diagnostics only).  */
extern void bfd_cuda_set_apply_relocs (bool value);
extern bool bfd_cuda_get_apply_relocs (void);

#endif /* CUDA_RELOC_H */
