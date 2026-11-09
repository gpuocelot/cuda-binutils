/* Output stage for the CUDA device linker: turn the PTX an LTO engine
   produced into a device image and put it in the link.

   The engine (ld/lto-engine.c) writes one PTX file.  This file decides
   what that PTX becomes:

     LTO_OUTPUT_PTX      a fatbin kind=1 container holding the PTX, for
			 the driver to JIT.  No external assembler is
			 needed and the container is produced by our own
			 writer (bfd/nvidia-fatbin-write.c).
     LTO_OUTPUT_CUBIN    the PTX is assembled with ptxas into a cubin,
			 which is then linked like any other device
			 object.  ptxas is an external program, so this
			 path needs it on PATH.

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

#include "sysdep.h"
#include "libiberty.h"
#include "safe-ctype.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "bfd.h"
#include "nvidia-fatbin.h"

#include "lto-output.h"

/* ------------------------------------------------------------------ */
/* Reading a file                                                     */
/* ------------------------------------------------------------------ */

/* Read the whole of PATH into a malloc'd buffer.  Returns NULL and sets
   *ERR when the file cannot be read.  */

static char *
lto_read_file (const char *path, size_t *size_out, char **err)
{
  FILE *f = fopen (path, "rb");
  char *buf = NULL;
  size_t cap = 0, len = 0;

  if (f == NULL)
    {
      *err = xasprintf ("cannot read `%s': %s", path, xstrerror (errno));
      return NULL;
    }

  for (;;)
    {
      size_t got;

      if (len + 4096 > cap)
	{
	  char *grown;

	  cap = cap ? cap * 2 : 8192;
	  grown = xrealloc (buf, cap);
	  if (grown == NULL)
	    {
	      free (buf);
	      fclose (f);
	      *err = xasprintf ("out of memory reading `%s'", path);
	      return NULL;
	    }
	  buf = grown;
	}
      got = fread (buf + len, 1, cap - len, f);
      len += got;
      if (got == 0)
	break;
    }
  if (ferror (f))
    {
      *err = xasprintf ("cannot read `%s': %s", path, xstrerror (errno));
      free (buf);
      fclose (f);
      return NULL;
    }
  fclose (f);
  if (buf == NULL)
    buf = xmalloc (1);
  *size_out = len;
  return buf;
}

/* ------------------------------------------------------------------ */
/* The fatbin (JIT) path                                              */
/* ------------------------------------------------------------------ */

/* Build a fatbin container holding PTX as a kind 1 image and write it
   to OUT_PATH.  The container is produced by our own writer, so the
   result is the same kind of image NVIDIA's packer produces.  */

static bool
lto_write_fatbin (bfd *abfd, const char *ptx, size_t ptx_size, unsigned int sm,
		  const char *out_path, char **err)
{
  struct bfd_nvidia_fatbin_image image;
  bfd_byte *out = NULL;
  bfd_size_type out_size = 0;
  bfd_byte *payload = NULL;
  FILE *f;
  bool ok;

  memset (&image, 0, sizeof image);
  image.kind = 1;
  image.sm = sm;
  image.data = (const bfd_byte *) ptx;
  image.size = ptx_size;
  image.name = "lto";
  /* The writer fills this in with the payload it produced.  */
  image.payload_slot = &payload;

  if (!bfd_nvidia_fatbin_write (abfd, &image, 1, true, false, &out,
				&out_size))
    {
      *err = xasprintf ("cannot build the device image container");
      return false;
    }

  f = fopen (out_path, "wb");
  if (f == NULL)
    {
      *err = xasprintf ("cannot write `%s': %s", out_path,
			xstrerror (errno));
      free (out);
      return false;
    }
  ok = fwrite (out, 1, out_size, f) == out_size;
  if (fclose (f) != 0)
    ok = false;
  free (out);
  if (!ok)
    {
      *err = xasprintf ("cannot write `%s': %s", out_path,
			xstrerror (errno));
      return false;
    }
  return true;
}

/* ------------------------------------------------------------------ */
/* The ptxas (cubin) path                                             */
/* ------------------------------------------------------------------ */

/* Assemble PTX with ptxas into a cubin at OUT_PATH.  PTXAS is the
   program to run; when it is NULL the name is searched on PATH.
   ARCH is the -arch= value, e.g. "sm_90".  */

static bool
lto_run_ptxas (const char *ptxas, const char *ptx_path, const char *arch,
	       const char *out_path, char **err)
{
  char *argv[8];
  char *ptxas_copy;
  char *msg;
  int status = 0;
  int pexerr = 0;

  ptxas_copy = (char *) (ptxas != NULL ? ptxas : "ptxas");
  argv[0] = ptxas_copy;
  argv[1] = (char *) "-arch=";
  argv[2] = (char *) arch;
  argv[3] = (char *) "-o";
  argv[4] = (char *) out_path;
  argv[5] = (char *) ptx_path;
  argv[6] = NULL;

  msg = pex_one (PEX_LAST, argv[0], argv, "ld", NULL, NULL, &status,
		 &pexerr);
  if (msg != NULL || pexerr != 0)
    {
      *err = xasprintf ("cannot run `%s': %s", argv[0],
			msg != NULL ? msg : xstrerror (pexerr));
      return false;
    }
  if (!WIFEXITED (status) || WEXITSTATUS (status) != 0)
    {
      *err = xasprintf ("`%s' failed with exit status %d", argv[0],
			WIFEXITED (status) ? WEXITSTATUS (status) : -1);
      return false;
    }
  return true;
}

/* ------------------------------------------------------------------ */
/* Public interface                                                   */
/* ------------------------------------------------------------------ */

bool
lto_output_build (bfd *abfd, enum lto_output_kind kind,
		  const char *ptx_path, unsigned int sm, const char *arch,
		  const char *ptxas, const char *out_path, char **err)
{
  char *ptx;
  size_t ptx_size = 0;
  bool ok;

  *err = NULL;

  ptx = lto_read_file (ptx_path, &ptx_size, err);
  if (ptx == NULL)
    return false;

  switch (kind)
    {
    case LTO_OUTPUT_PTX:
      ok = lto_write_fatbin (abfd, ptx, ptx_size, sm, out_path, err);
      break;

    case LTO_OUTPUT_CUBIN:
      {
	char *tmp = make_temp_file ("ltoptx");
	bool wrote;

	if (tmp == NULL)
	  {
	    *err = xstrdup ("cannot create a temporary file");
	    ok = false;
	    break;
	  }
	/* ptxas wants a file with a .ptx suffix.  */
	{
	  char *ptxfile = xasprintf ("%s.ptx", tmp);
	  FILE *f = fopen (ptxfile, "wb");

	  wrote = f != NULL && fwrite (ptx, 1, ptx_size, f) == ptx_size;
	  if (f != NULL)
	    fclose (f);
	  if (!wrote)
	    {
	      *err = xasprintf ("cannot write the PTX for ptxas");
	      free (ptxfile);
	      unlink (tmp);
	      free (tmp);
	      ok = false;
	      break;
	    }
	  ok = lto_run_ptxas (ptxas, ptxfile, arch, out_path, err);
	  unlink (ptxfile);
	  free (ptxfile);
	}
	unlink (tmp);
	free (tmp);
	break;
      }

    default:
      *err = xstrdup ("unknown LTO output kind");
      ok = false;
      break;
    }

  free (ptx);
  return ok;
}

const char *
lto_output_kind_name (enum lto_output_kind kind)
{
  switch (kind)
    {
    case LTO_OUTPUT_PTX:
      return "ptx";
    case LTO_OUTPUT_CUBIN:
      return "cubin";
    default:
      return "unknown";
    }
}
