/* tc-cuda.h -- Header file for the NVIDIA CUDA SASS assembler.
   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of GAS, the GNU Assembler.

   GAS is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 3, or (at your option)
   any later version.

   GAS is distributed in the hope that it will be useful, but WITHOUT
   ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
   or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public
   License for more details.

   You should have received a copy of the GNU General Public License
   along with GAS; see the file COPYING.  If not, write to the Free
   Software Foundation, 51 Franklin Street - Fifth Floor, Boston, MA
   02110-1301, USA.  */

#define TC_CUDA

#define LISTING_HEADER "CUDA SASS GAS "

/* The target BFD architecture.  */
#define TARGET_ARCH bfd_arch_cuda
#define TARGET_MACH 0

extern const char *cuda_target_format (void);
#define TARGET_FORMAT cuda_target_format ()

/* Cubins are little-endian for every supported SM generation.  */
#ifndef TARGET_BYTES_BIG_ENDIAN
#define TARGET_BYTES_BIG_ENDIAN 0
#endif

/* SASS text uses // comments.  */
#define DOUBLESLASH_LINE_COMMENTS 1

/* No special .word handling.  */
#define WORKING_DOT_WORD

/* Mark functions as CUDA entry points in st_other.  */
extern void cuda_frob_symbol (symbolS *, int *);
#define obj_frob_symbol(sym, punt) cuda_frob_symbol ((sym), &(punt))

extern void cuda_elf_final_processing (void);
#define elf_tc_final_processing cuda_elf_final_processing

/* Values passed to md_apply_fix do not include the symbol value.  */
#define MD_APPLY_SYM_VALUE(FIX) 0
