/* NVVM IR (LTO) payload support for the NVIDIA fatbin target.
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
   Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston,
   MA 02110-1301, USA.  */

#ifndef BFD_CUDA_NVVM_H
#define BFD_CUDA_NVVM_H

#include "bfd.h"

/* A fatbin entry of kind 8 carries NVVM IR: the intermediate
   representation nvcc feeds to the LTO pipeline.  The stored payload is
   a zstd stream that has been passed through a byte-oriented stream
   cipher, and the decompressed stream is a small TLV envelope around
   ordinary LLVM bitcode.  The layout is documented in
   nvbinutils/docs/spec-nvvm-container.md and was established by
   disassembling CUDA 13.5 fatbinary and diffing against the encoder.  */

/* Size of the TLV envelope that wraps a module: a fixed template of a
   24-byte header, a record table and the seed field.  The module follows
   it, so the size of a decompressed kind 8 stream is this plus the
   module.  */

#define BFD_CUDA_NVVM_ENVELOPE_SIZE 0x2c

/* Decode the STORED_SIZE bytes at STORED, the payload of a kind 8 entry,
   into LLVM bitcode.  EXPECTED_SIZE is the entry's uncompressed size and
   is used to bound the decompression; pass 0 when it is unknown.

   SEED is the cipher seed taken from the fatbin entry header (offset
   0x30); it differs between compiles, so it is a parameter and not a
   constant.

   On success *BITCODE_OUT points at storage allocated with bfd_alloc
   from ABFD and *BITCODE_SIZE_OUT holds its length.  On failure a
   diagnostic has been issued, *BITCODE_OUT is NULL, and false is
   returned.  */

extern bool bfd_cuda_nvvm_decode (bfd *abfd, const bfd_byte *stored,
				  bfd_size_type stored_size,
				  bfd_size_type expected_size,
				  unsigned int seed,
				  bfd_byte **bitcode_out,
				  bfd_size_type *bitcode_size_out);

/* Invert the post-zstd stream cipher.  IN and OUT may be the same
   buffer.  SEED is read from the container (the fatbin entry header at
   +0x30, or the envelope at +0x28 for a bare .ltoir) and CL is derived
   from it; see bfd_cuda_nvvm_cl_from_seed.  Exposed so the test suite can
   check the transform against known vectors.  */

extern void bfd_cuda_nvvm_deobfuscate (const bfd_byte *in,
				       bfd_size_type size,
				       unsigned int seed, unsigned int cl,
				       bfd_byte *out);

/* Apply the stream cipher, the forward transform.  IN and OUT may be the
   same buffer; the length is preserved.  */

extern void bfd_cuda_nvvm_obfuscate (const bfd_byte *in,
				     bfd_size_type size,
				     unsigned int seed, unsigned int cl,
				     bfd_byte *out);

/* Build the stored payload of a kind 8 entry from a module.

   The stored bytes are the module wrapped in the TLV envelope,
   compressed with zstd at ZSTD_LEVEL and then passed through the stream
   cipher:  stored = cipher ( zstd ( envelope ( module ) ) ).

   SEED is the cipher seed; it is per container and must be supplied by
   the caller, which records it in the entry header.  NVIDIA's packer
   uses level 5 for its default compression mode.

   On success *OUT points at storage allocated with bfd_alloc from ABFD
   and *OUT_SIZE holds its length.  When PLAIN_SIZE is not NULL it
   receives the length of the compressed stream before obfuscation.
   Returns false on failure with a diagnostic issued.  */

extern bool bfd_cuda_nvvm_encode (bfd *abfd, const bfd_byte *bitcode,
				  bfd_size_type bitcode_size, unsigned int seed,
				  int zstd_level, bfd_byte **out,
				  bfd_size_type *out_size,
				  bfd_size_type *plain_size);

/* Compress SRC into DST with zstd at LEVEL, and the worst-case size a
   compressed buffer needs.  Both return (bfd_size_type) -1 or 0 when
   zstd is not available; the library is looked up at run time so that
   binutils does not have to be built against it.  */

extern bfd_size_type bfd_cuda_nvvm_zstd_compress (const bfd_byte *src,
						   bfd_size_type src_size,
						   bfd_byte *dst,
						   bfd_size_type dst_size,
						   int level);

extern bfd_size_type bfd_cuda_nvvm_zstd_compress_bound (bfd_size_type src_size);

/* Decompress SRC into DST with zstd.  Returns the number of bytes
   written, or (bfd_size_type) -1 on failure; the caller must have
   made room for the worst case.  */

extern bfd_size_type bfd_cuda_nvvm_zstd_decompress (const bfd_byte *src,
					       bfd_size_type src_size,
					       bfd_byte *dst, bfd_size_type dst_size);

/* The cipher's `cl` register starts at the complement of the seed's low
   byte (fatbinary 0x21186: `cl = ~seed & 0xff`).  Verified on two
   independent containers: 0xC3F28492 -> 0x6D, 0x638B6728 -> 0xD7.  */

extern unsigned int bfd_cuda_nvvm_cl_from_seed (unsigned int seed);

/* Locate the LLVM bitcode module inside IMAGE, which is either the
   decoded IR or a payload stored uncompressed.  Returns a pointer into
   IMAGE and stores the module length in *BC_SIZE, or returns NULL when
   no plausible module is present.  */

extern const bfd_byte *bfd_cuda_nvvm_find_bitcode (const bfd_byte *image,
						   bfd_size_type size,
						   bfd_size_type *bc_size);

/* Test vectors for bfd_cuda_nvvm_deobfuscate and the round-trip test
   suite.  These are NOT defaults: the seed is per-container and must be
   read from the entry header, so the decode path never uses them.  */

#define BFD_CUDA_NVVM_SEED_F   0xC3F28492u
#define BFD_CUDA_NVVM_SEED_INTR 0x638B6728u

#endif /* BFD_CUDA_NVVM_H */
