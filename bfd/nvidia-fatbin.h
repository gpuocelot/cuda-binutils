/* NVIDIA fatbin container support for BFD.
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

#ifndef BFD_NVIDIA_FATBIN_H
#define BFD_NVIDIA_FATBIN_H

#include "bfd.h"

/* Values of the kind field of a fatbin entry.  CUDA 13.x adds kind 8 for
   NVVM IR (LTO).  Its payload uses a proprietary container that is
   neither LZ4, zstd nor deflate, so the entry is listable but its
   contents are not decodable here; see fatbin_get_section_contents.  */
#define NVIDIA_FATBIN_KIND_PTX	1
#define NVIDIA_FATBIN_KIND_ELF	2
#define NVIDIA_FATBIN_KIND_NVVM	8

/* True for the kinds whose payload format is understood well enough to
   name the section and, for PTX and ELF, to decode the contents.  */
#define NVIDIA_FATBIN_KIND_KNOWN(K) \
  ((K) == NVIDIA_FATBIN_KIND_PTX || (K) == NVIDIA_FATBIN_KIND_ELF)

/* Compression bits in the entry flags.  */
#define NVIDIA_FATBIN_DEFLATE	0x1000
#define NVIDIA_FATBIN_LZ4	0x2000
#define NVIDIA_FATBIN_ZSTD	0x8000
#define NVIDIA_FATBIN_COMP_MASK	(NVIDIA_FATBIN_DEFLATE \
				 | NVIDIA_FATBIN_LZ4 \
				 | NVIDIA_FATBIN_ZSTD)

/* Description of one image inside a fatbin container.  All sizes are
   bytes; PAYLOAD_OFFSET is an offset in the container file and points at
   the stored (possibly compressed) bytes.  SIZE is the logical size of
   the section contents, i.e. the size after decompression.  */

struct nvidia_fatbin_entry
{
  unsigned int kind;
  unsigned int sm;
  unsigned int elf_bits;	/* 32 or 64 for kind ELF, else 0.  */
  unsigned int compression;	/* Zero or one NVIDIA_FATBIN_ flag.  */
  unsigned long long flags;
  bfd_size_type payload_offset;
  bfd_size_type payload_size;	/* Stored size, including padding.  */
  bfd_size_type compressed_size;	/* Bytes of compressed data, or 0.  */
  bfd_size_type uncompressed_size;
  bfd_size_type size;
};

/* Fill OUT from SEC, which must belong to an nvidia-fatbin BFD.
   Returns false if SEC is not a fatbin image section.  */

extern bool bfd_nvidia_fatbin_entry_info (asection *sec,
					  struct nvidia_fatbin_entry *out);

#endif /* BFD_NVIDIA_FATBIN_H */
