/* cuda-enc-blackwell.c -- SASS encoder for Blackwell (sm_100..sm_121).

   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of GAS, the GNU Assembler.

   GAS is free software; you can redistribute it and/or modify it under
   the terms of the GNU General Public License as published by the Free
   Software Foundation; either version 3, or (at your option) any later
   version.  */

#include "as.h"
#include "cuda-enc-arch.h"

#include <stdio.h>

bool
cuda_encode_insn_blackwell (const struct cuda_insn_request *req,
			    struct cuda_encode_result *res, const char **err)
{
  static char msg[128];

  res->len = 0;
  res->nrelocs = 0;
  snprintf (msg, sizeof (msg),
	    "the Blackwell encoder for sm_%u is not implemented yet",
	    req->mach);
  *err = msg;
  return false;
}
