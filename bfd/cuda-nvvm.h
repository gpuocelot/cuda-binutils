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

/* Decode the STORED_SIZE bytes at STORED, the payload of a kind 8 entry,
   into LLVM bitcode.  EXPECTED_SIZE is the entry's uncompressed size and
   is used to bound the decompression; pass 0 when it is unknown.

   On success *BITCODE_OUT points at storage allocated with bfd_alloc
   from ABFD and *BITCODE_SIZE_OUT holds its length.  On failure a
   diagnostic has been issued, *BITCODE_OUT is NULL, and false is
   returned.  */

extern bool bfd_cuda_nvvm_decode (bfd *abfd, const bfd_byte *stored,
				  bfd_size_type stored_size,
				  bfd_size_type expected_size,
				  bfd_byte **bitcode_out,
				  bfd_size_type *bitcode_size_out);

/* Invert the post-zstd stream cipher.  IN and OUT may be the same
   buffer.  SEED and CL are the initial state; for NVVM IR produced by
   nvcc they are BFD_CUDA_NVVM_SEED and BFD_CUDA_NVVM_CL.  Exposed so the
   test suite can check the transform against known vectors.  */

extern void bfd_cuda_nvvm_deobfuscate (const bfd_byte *in,
				       bfd_size_type size,
				       unsigned int seed, unsigned int cl,
				       bfd_byte *out);

/* Locate the LLVM bitcode module inside IMAGE, which is either the
   decoded IR or a payload stored uncompressed.  Returns a pointer into
   IMAGE and stores the module length in *BC_SIZE, or returns NULL when
   no plausible module is present.  */

extern const bfd_byte *bfd_cuda_nvvm_find_bitcode (const bfd_byte *image,
						   bfd_size_type size,
						   bfd_size_type *bc_size);

/* Default cipher state for LLVM bitcode carried in a kind 8 entry.  */

#define BFD_CUDA_NVVM_SEED	0xC3F28492u
#define BFD_CUDA_NVVM_CL	0x6Du

#endif /* BFD_CUDA_NVVM_H */
