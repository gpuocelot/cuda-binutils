/* Output stage for the CUDA device linker.

   The LTO engine (ld/lto-engine.c) produces one PTX file; this header
   describes what that PTX is turned into.

   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of the GNU Binutils.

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

#ifndef LTO_OUTPUT_H
#define LTO_OUTPUT_H

#include <stdbool.h>
#include <stddef.h>

#include "bfd.h"

/* What the device image becomes.  */

enum lto_output_kind
{
  /* A fatbin kind=1 container holding the PTX, for the driver to JIT.
     Produced by our own writer; needs no external assembler.  */
  LTO_OUTPUT_PTX = 0,
  /* The PTX assembled by ptxas into a cubin, which is then linked like
     any other device object.  Needs ptxas on PATH.  */
  LTO_OUTPUT_CUBIN
};

/* Build the device image from the PTX in PTX_PATH and write it to
   OUT_PATH.

   SM is the target architecture number for a container image, ARCH the
   -arch= spelling for ptxas ("sm_90"), and PTXAS the program to run for
   the cubin path (NULL means search PATH).

   Returns true on success.  On failure it returns false and sets *ERR to
   a malloc'd message naming what failed.  */

extern bool lto_output_build (bfd *abfd, enum lto_output_kind kind,
			       const char *ptx_path, unsigned int sm,
			       const char *arch, const char *ptxas,
			       const char *out_path, char **err);

extern const char *lto_output_kind_name (enum lto_output_kind);

#endif /* LTO_OUTPUT_H */
