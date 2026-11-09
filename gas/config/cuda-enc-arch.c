/* cuda-enc-arch.c -- pick the SASS encoder for the requested architecture.

   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of GAS, the GNU Assembler.

   GAS is free software; you can redistribute it and/or modify it under
   the terms of the GNU General Public License as published by the Free
   Software Foundation; either version 3, or (at your option) any later
   version.  */

#include "as.h"
#include "cuda-enc-arch.h"

#include <stdio.h>

/* The architectures that have an encoder.  Anything else fails with a
   message that names what is supported: a silent fallback to another
   generation's tables would encode an instruction of the wrong shape.  */
bool
cuda_encode_insn_arch (const struct cuda_insn_request *req,
			struct cuda_encode_result *res, const char **err)
{
  static char msg[256];

  switch (req->mach)
    {
    case 50: case 51: case 52: case 53:
    case 60: case 61: case 62:
      return cuda_encode_insn_gm10x (req, res, err);

    case 100: case 101:
    case 103: case 110:
    case 120: case 121:
      return cuda_encode_insn_blackwell (req, res, err);

    case 70: case 71: case 72: case 73: case 74:
    case 75:
    case 80: case 81: case 82: case 83: case 84: case 85:
    case 86: case 87: case 88: case 89:
    case 90:
      return cuda_encode_insn (req, res, err);

    default:
      break;
    }

  snprintf (msg, sizeof (msg),
	    "no SASS encoder for sm_%u: this architecture is unsupported; "
	    "this assembler encodes sm_50..sm_53, "
	    "sm_60..sm_62, sm_70..sm_75, sm_80..sm_90, sm_100, sm_101, "
	    "sm_103, sm_110, sm_120 and sm_121", req->mach);
  *err = msg;
  return false;
}
