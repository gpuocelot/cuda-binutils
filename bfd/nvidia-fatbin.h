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
   NVVM IR (LTO): a zstd stream passed through a byte-oriented cipher and
   wrapping a TLV envelope around LLVM bitcode.  cuda-nvvm.c undoes both
   layers, so the section contents are plain bitcode.  */
#define NVIDIA_FATBIN_KIND_PTX	1
#define NVIDIA_FATBIN_KIND_ELF	2
#define NVIDIA_FATBIN_KIND_NVVM	8

/* True for the kinds whose payload format is understood well enough to
   decode the contents.  */
#define NVIDIA_FATBIN_KIND_KNOWN(K) \
  ((K) == NVIDIA_FATBIN_KIND_PTX || (K) == NVIDIA_FATBIN_KIND_ELF \
   || (K) == NVIDIA_FATBIN_KIND_NVVM)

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

/* One image to store in a container being written.  DATA and SIZE are
   the bytes to store: PTX text for a kind 1 image, an ELF cubin for a
   kind 2 image, an LLVM module for a kind 8 image.  SM is the target
   architecture.  SEED is the cipher seed of a kind 8 image; it is
   recorded in the entry header and must be supplied by the caller.
   NAME is only used in diagnostics and may be NULL.  */

struct bfd_nvidia_fatbin_image
{
  unsigned int kind;
  unsigned int sm;
  unsigned int seed;
  const bfd_byte *data;
  bfd_size_type size;
  const char *name;

  /* Filled in by bfd_nvidia_fatbin_write; the caller only has to set
     the fields above.  PAYLOAD_SLOT points at the storage for the
     payload the writer produced, which the writer releases again.  */
  bfd_byte **payload_slot;
  bfd_size_type payload_size;
  bfd_size_type compressed_size;
  bfd_size_type uncompressed_size;
  unsigned int ptx_version;
  unsigned long long flags;
};

/* Normalise PTX the way NVIDIA's packer does: keep the .version
   directive, strip comments outside strings, drop leading whitespace
   and collapse runs of blanks, and terminate the text with a NUL.  A
   file without a .version is refused.

   The normalised text is written to *OUT, which the caller frees with
   bfd_free, and its length to *OUT_SIZE.  VERSION receives the
   .version value packed as major << 16 | minor.  Returns false when the
   text has no .version or when the allocation fails.  */

extern bool bfd_nvidia_fatbin_normalise_ptx (const char *text,
					    bfd_size_type text_size,
					    bfd_byte **out,
					    bfd_size_type *out_size,
					    unsigned int *version);

/* Build a container holding IMAGES.

   A kind 1 image is normalised as NVIDIA's packer does.  A kind 8 image
   is stored as it is when ENCODING is false, and wrapped in the TLV
   envelope, compressed with zstd and obfuscated when it is true.

   The container is written to *OUT, which the caller frees with
   bfd_free, and its length to *OUT_SIZE.  Returns false on failure
   with a diagnostic issued.  */

extern bool bfd_nvidia_fatbin_write (bfd *abfd,
				      struct bfd_nvidia_fatbin_image *images,
				      unsigned int nimages, bool is_64,
				      bool encoding, bfd_byte **out,
				      bfd_size_type *out_size);

#endif /* BFD_NVIDIA_FATBIN_H */
