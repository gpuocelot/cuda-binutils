/* BFD support for NVIDIA CUDA (cubin) architectures.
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

#include "sysdep.h"
#include "bfd.h"
#include "libbfd.h"

/* A CUDA object carries the SASS SM version in the low byte of
   e_flags; the same number is used as the BFD machine number.
   Device addresses are 64 bits wide in the modern ABI and .text
   sections are 16-byte aligned.  */

#define CUDA_NEXT(N)	&bfd_cuda_sm_##N##_arch

static const bfd_arch_info_type bfd_cuda_sm_121_arch =
{
  64, 64, 8, bfd_arch_cuda, bfd_mach_cuda_sm_121, "cuda", "sm_121", 4,
  false, bfd_default_compatible, bfd_default_scan, bfd_arch_default_fill,
  NULL, 0
};

#define CUDA_ARCH(N, NEXT) \
static const bfd_arch_info_type bfd_cuda_sm_##N##_arch =			\
{										\
  64, 64, 8, bfd_arch_cuda, bfd_mach_cuda_sm_##N, "cuda", "sm_" #N, 4,	\
  false, bfd_default_compatible, bfd_default_scan, bfd_arch_default_fill,	\
  NEXT, 0								\
};

CUDA_ARCH (120, CUDA_NEXT (121))
CUDA_ARCH (110, CUDA_NEXT (120))
CUDA_ARCH (103, CUDA_NEXT (110))
CUDA_ARCH (101, CUDA_NEXT (103))
CUDA_ARCH (100, CUDA_NEXT (101))
CUDA_ARCH (90, CUDA_NEXT (100))
CUDA_ARCH (89, CUDA_NEXT (90))
CUDA_ARCH (88, CUDA_NEXT (89))
CUDA_ARCH (87, CUDA_NEXT (88))
CUDA_ARCH (86, CUDA_NEXT (87))
CUDA_ARCH (80, CUDA_NEXT (86))
CUDA_ARCH (75, CUDA_NEXT (80))
CUDA_ARCH (72, CUDA_NEXT (75))
CUDA_ARCH (70, CUDA_NEXT (72))
CUDA_ARCH (62, CUDA_NEXT (70))
CUDA_ARCH (61, CUDA_NEXT (62))
CUDA_ARCH (60, CUDA_NEXT (61))
CUDA_ARCH (53, CUDA_NEXT (60))
CUDA_ARCH (52, CUDA_NEXT (53))
CUDA_ARCH (50, CUDA_NEXT (52))
CUDA_ARCH (37, CUDA_NEXT (50))
CUDA_ARCH (35, CUDA_NEXT (37))
CUDA_ARCH (32, CUDA_NEXT (35))
CUDA_ARCH (30, CUDA_NEXT (32))
CUDA_ARCH (20, CUDA_NEXT (30))

const bfd_arch_info_type bfd_cuda_arch =
{
  64,				/* Bits per word.  */
  64,				/* Bits per address.  */
  8,				/* Bits per byte.  */
  bfd_arch_cuda,		/* Architecture.  */
  bfd_mach_cuda_unknown,	/* Machine.  */
  "cuda",			/* Architecture name.  */
  "cuda",			/* Machine name.  */
  4,				/* Section align power.  */
  true,				/* The default ?  */
  bfd_default_compatible,	/* Architecture comparison fn.  */
  bfd_default_scan,		/* String to architecture convert fn.  */
  bfd_arch_default_fill,	/* Default fill.  */
  &bfd_cuda_sm_20_arch,		/* Next in list.  */
  0 /* Maximum offset of a reloc from the start of an insn.  */
};
