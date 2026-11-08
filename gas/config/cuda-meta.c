/* cuda-meta.c -- CUDA cubin metadata (.nv.info) builder for GAS.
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

/* The builder is deliberately independent of the rest of gas so that it
   can be unit-tested and reused by the linker.  It only emits facts from
   the cubin metadata specification (see nvbinutils/docs/spec-nvinfo-link.md
   in the source distribution of this port).

   NOT WIRED INTO THE ASSEMBLER YET.  gas/config/tc-cuda.c does not call
   any cuda_meta_* function and does not define the metadata pseudo-ops, so
   an assembled object carries no .nv.info section and is not loadable by
   the CUDA driver on its own.  This file is therefore listed in
   TARGET_EXTRA_FILES (distributed) and deliberately not built, so that no
   unused object is linked into as-new.  Wiring it is the open item
   "GAS.7 integration"; the unit test is nvbinutils/tests/gas_meta.py.  */

#include "cuda-meta.h"
#include "elf/nvidia.h"

#include <ctype.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* EIATTR identifiers used here.  */
#define EIATTR_MAX_THREADS		5
#define EIATTR_PARAM_CBANK		10
#define EIATTR_FRAME_SIZE		17
#define EIATTR_MIN_STACK_SIZE		18
#define EIATTR_KPARAM_INFO		23
#define EIATTR_CBANK_PARAM_SIZE		25
#define EIATTR_REGCOUNT			47

/* Formats.  */
#define EIFMT_NVAL	1
#define EIFMT_BVAL	2
#define EIFMT_HVAL	3
#define EIFMT_SVAL	4

struct buffer
{
  unsigned char *data;
  size_t len;
  size_t cap;
};

static struct cuda_meta_func *functions;
static size_t nfunctions;
static size_t functions_cap;
static char *current_function;
static char errbuf[160];

const char *
cuda_meta_last_error (void)
{
  return errbuf;
}

static bool
grow (struct buffer *b, size_t extra)
{
  size_t need = b->len + extra;
  size_t cap;
  unsigned char *p;

  if (need <= b->cap)
    return true;
  cap = b->cap ? b->cap : 128;
  while (cap < need)
    {
      if (cap > ((size_t) -1) / 2)
	{
	  snprintf (errbuf, sizeof errbuf, "metadata buffer overflow");
	  return false;
	}
      cap *= 2;
    }
  p = realloc (b->data, cap);
  if (p == NULL)
    {
      snprintf (errbuf, sizeof errbuf, "out of memory");
      return false;
    }
  b->data = p;
  b->cap = cap;
  return true;
}

static bool
put_u8 (struct buffer *b, unsigned int v)
{
  if (!grow (b, 1))
    return false;
  b->data[b->len++] = (unsigned char) v;
  return true;
}

static bool
put_u16 (struct buffer *b, unsigned int v)
{
  if (!grow (b, 2))
    return false;
  b->data[b->len++] = (unsigned char) (v & 0xff);
  b->data[b->len++] = (unsigned char) ((v >> 8) & 0xff);
  return true;
}


static bool
put_hval (struct buffer *b, unsigned int attr, unsigned int value)
{
  return put_u8 (b, EIFMT_HVAL) && put_u8 (b, attr)
	 && put_u16 (b, value);
}

static bool
put_sval (struct buffer *b, unsigned int attr, const unsigned char *data,
	  size_t len)
{
  size_t pad;

  if (len > 0xffff)
    {
      snprintf (errbuf, sizeof errbuf,
		"EIATTR %u payload is too large (%lu bytes)",
		attr, (unsigned long) len);
      return false;
    }
  if (!put_u8 (b, EIFMT_SVAL) || !put_u8 (b, attr)
      || !put_u16 (b, (unsigned int) len))
    return false;
  if (len != 0)
    {
      if (!grow (b, len))
	return false;
      memcpy (b->data + b->len, data, len);
      b->len += len;
    }
  /* SVAL payloads are 4-byte aligned.  */
  pad = (4 - (b->len & 3)) & 3;
  while (pad-- != 0)
    if (!put_u8 (b, 0))
      return false;
  return true;
}

static void
free_function (struct cuda_meta_func *f)
{
  unsigned int i;

  free (f->name);
  for (i = 0; i < f->nparams; i++)
    free (f->params[i].name);
  free (f->params);
  memset (f, 0, sizeof *f);
}

void
cuda_meta_destroy (void)
{
  size_t i;

  for (i = 0; i < nfunctions; i++)
    free_function (&functions[i]);
  free (functions);
  functions = NULL;
  nfunctions = 0;
  functions_cap = 0;
  free (current_function);
  current_function = NULL;
}

void
cuda_meta_init (void)
{
  cuda_meta_destroy ();
  errbuf[0] = '\0';
}

struct cuda_meta_func *
cuda_meta_lookup (const char *name)
{
  size_t i;

  if (name == NULL)
    return NULL;
  for (i = 0; i < nfunctions; i++)
    if (strcmp (functions[i].name, name) == 0)
      return &functions[i];
  return NULL;
}

struct cuda_meta_func *
cuda_meta_ensure (const char *name)
{
  struct cuda_meta_func *f;
  size_t cap;

  f = cuda_meta_lookup (name);
  if (f != NULL)
    return f;
  if (nfunctions == functions_cap)
    {
      cap = functions_cap ? functions_cap * 2 : 8;
      f = realloc (functions, cap * sizeof *functions);
      if (f == NULL)
	{
	  snprintf (errbuf, sizeof errbuf, "out of memory");
	  return NULL;
	}
      functions = f;
      functions_cap = cap;
    }
  f = &functions[nfunctions];
  memset (f, 0, sizeof *f);
  f->name = strdup (name);
  if (f->name == NULL)
    {
      snprintf (errbuf, sizeof errbuf, "out of memory");
      return NULL;
    }
  nfunctions++;
  return f;
}

void
cuda_meta_set_current (const char *name)
{
  free (current_function);
  current_function = name != NULL ? strdup (name) : NULL;
}

static struct cuda_meta_func *
current (void)
{
  struct cuda_meta_func *f;

  if (current_function == NULL)
    {
      snprintf (errbuf, sizeof errbuf, "no current function");
      return NULL;
    }
  f = cuda_meta_ensure (current_function);
  if (f == NULL)
    snprintf (errbuf, sizeof errbuf, "cannot create function `%s'",
	      current_function);
  return f;
}

void
cuda_meta_set_regcount (const char *func, unsigned int n)
{
  struct cuda_meta_func *f = cuda_meta_ensure (func);

  if (f != NULL)
    f->regcount = n;
}

void
cuda_meta_set_maxntid (const char *func, unsigned int x, unsigned int y,
		       unsigned int z)
{
  struct cuda_meta_func *f = cuda_meta_ensure (func);

  if (f != NULL)
    {
      f->has_maxntid = true;
      f->maxntid[0] = x;
      f->maxntid[1] = y;
      f->maxntid[2] = z;
    }
}

void
cuda_meta_set_frame_size (const char *func, unsigned int n)
{
  struct cuda_meta_func *f = cuda_meta_ensure (func);

  if (f != NULL)
    {
      f->has_frame_size = true;
      f->frame_size = n;
    }
}

void
cuda_meta_set_min_stack (const char *func, int n)
{
  struct cuda_meta_func *f = cuda_meta_ensure (func);

  if (f != NULL)
    {
      f->has_min_stack = true;
      f->min_stack = n;
    }
}

void
cuda_meta_set_cbank_size (const char *func, unsigned int n)
{
  struct cuda_meta_func *f = cuda_meta_ensure (func);

  if (f != NULL)
    {
      f->has_cbank_size = true;
      f->cbank_size = n;
    }
}

void
cuda_meta_set_indices (const char *func, unsigned int text_section_index,
		       unsigned int func_symbol_index,
		       unsigned int cbank_symbol_index)
{
  struct cuda_meta_func *f = cuda_meta_ensure (func);

  if (f != NULL)
    {
      f->text_section_index = text_section_index;
      f->func_symbol_index = func_symbol_index;
      f->cbank_symbol_index = cbank_symbol_index;
    }
}

unsigned int
cuda_meta_text_sh_info (const char *func)
{
  struct cuda_meta_func *f = cuda_meta_lookup (func);

  if (f == NULL)
    return 0;
  return ((f->regcount & 0xff) << 24) | (f->func_symbol_index & 0xffffff);
}

void
cuda_meta_add_param (const char *func, const char *name, unsigned int size,
		     unsigned int align_log2, unsigned int space,
		     unsigned int cbank, unsigned int offset)
{
  struct cuda_meta_func *f = cuda_meta_ensure (func);
  struct cuda_meta_param *p;
  unsigned int cap;

  if (f == NULL)
    return;
  if (f->nparams == f->params_cap)
    {
      cap = f->params_cap ? f->params_cap * 2 : 4;
      p = realloc (f->params, cap * sizeof *p);
      if (p == NULL)
	{
	  snprintf (errbuf, sizeof errbuf, "out of memory");
	  return;
	}
      f->params = p;
      f->params_cap = cap;
    }
  p = &f->params[f->nparams];
  memset (p, 0, sizeof *p);
  p->name = strdup (name != NULL ? name : "");
  p->size = size;
  p->align_log2 = align_log2;
  p->space = space;
  p->cbank = cbank;
  p->offset = offset;
  f->nparams++;
}

/* ------------------------------------------------------------------ */
/* Emission.  */

static unsigned int
align_up (unsigned int value, unsigned int align)
{
  return (value + align - 1) & ~(align - 1);
}

static bool
build_kparam (struct buffer *b, const struct cuda_meta_func *f)
{
  unsigned int i, ordinal = 0;

  for (i = 0; i < f->nparams; i++)
    {
      const struct cuda_meta_param *p = &f->params[i];
      unsigned long packed;
      unsigned char payload[12];
      unsigned int align = 1u << (p->align_log2 & 0x1f);

      packed = (p->align_log2 & 0xff)
	       | ((p->space & 0xf) << 8)
	       | ((p->cbank & 0x1f) << 12)
	       | ((p->space == CUDA_META_SPACE_SHARED ? 1UL : 0UL) << 17)
	       | (((unsigned long) p->size & 0x3fff) << 18);
      payload[0] = 0;			/* plain parameter */
      payload[1] = 0;
      payload[2] = 0;
      payload[3] = 0;
      payload[4] = (unsigned char) (ordinal & 0xff);
      payload[5] = (unsigned char) ((ordinal >> 8) & 0xff);
      payload[6] = (unsigned char) (p->offset & 0xff);
      payload[7] = (unsigned char) ((p->offset >> 8) & 0xff);
      payload[8] = (unsigned char) (packed & 0xff);
      payload[9] = (unsigned char) ((packed >> 8) & 0xff);
      payload[10] = (unsigned char) ((packed >> 16) & 0xff);
      payload[11] = (unsigned char) ((packed >> 24) & 0xff);
      (void) align;
      if (!put_sval (b, EIATTR_KPARAM_INFO, payload, sizeof payload))
	return false;
      ordinal++;
    }
  return true;
}

bool
cuda_meta_build_function_info (const struct cuda_meta_func *f,
			       unsigned char **buf, size_t *len)
{
  struct buffer b = { NULL, 0, 0 };
  unsigned char payload[12];

  errbuf[0] = '\0';
  if (f == NULL || buf == NULL || len == NULL)
    {
      snprintf (errbuf, sizeof errbuf, "invalid argument");
      return false;
    }

  if (f->has_maxntid)
    {
      payload[0] = (unsigned char) (f->maxntid[0] & 0xff);
      payload[1] = (unsigned char) ((f->maxntid[0] >> 8) & 0xff);
      payload[2] = (unsigned char) ((f->maxntid[0] >> 16) & 0xff);
      payload[3] = (unsigned char) ((f->maxntid[0] >> 24) & 0xff);
      payload[4] = (unsigned char) (f->maxntid[1] & 0xff);
      payload[5] = (unsigned char) ((f->maxntid[1] >> 8) & 0xff);
      payload[6] = (unsigned char) ((f->maxntid[1] >> 16) & 0xff);
      payload[7] = (unsigned char) ((f->maxntid[1] >> 24) & 0xff);
      payload[8] = (unsigned char) (f->maxntid[2] & 0xff);
      payload[9] = (unsigned char) ((f->maxntid[2] >> 8) & 0xff);
      payload[10] = (unsigned char) ((f->maxntid[2] >> 16) & 0xff);
      payload[11] = (unsigned char) ((f->maxntid[2] >> 24) & 0xff);
      if (!put_sval (&b, EIATTR_MAX_THREADS, payload, 12))
	goto fail;
    }

  if (f->nparams != 0 && !build_kparam (&b, f))
    goto fail;

  if (f->has_cbank_size
      && !put_hval (&b, EIATTR_CBANK_PARAM_SIZE, f->cbank_size))
    goto fail;

  if (f->has_cbank_size)
    {
      payload[0] = (unsigned char) (f->cbank_symbol_index & 0xff);
      payload[1] = (unsigned char) ((f->cbank_symbol_index >> 8) & 0xff);
      payload[2] = (unsigned char) ((f->cbank_symbol_index >> 16) & 0xff);
      payload[3] = (unsigned char) ((f->cbank_symbol_index >> 24) & 0xff);
      payload[4] = 0;
      payload[5] = 0;			/* offset */
      payload[6] = (unsigned char) (f->cbank_size & 0xff);
      payload[7] = (unsigned char) ((f->cbank_size >> 8) & 0xff);
      if (!put_sval (&b, EIATTR_PARAM_CBANK, payload, 8))
	goto fail;
    }

  *buf = b.data;
  *len = b.len;
  return true;

 fail:
  free (b.data);
  return false;
}

bool
cuda_meta_build_global_info (unsigned char **buf, size_t *len)
{
  struct buffer b = { NULL, 0, 0 };
  unsigned char payload[8];
  size_t i;

  errbuf[0] = '\0';
  if (buf == NULL || len == NULL)
    {
      snprintf (errbuf, sizeof errbuf, "invalid argument");
      return false;
    }

  for (i = 0; i < nfunctions; i++)
    {
      const struct cuda_meta_func *f = &functions[i];
      unsigned long sym = f->func_symbol_index;

      if (!f->has_frame_size)
	continue;
      payload[0] = (unsigned char) (sym & 0xff);
      payload[1] = (unsigned char) ((sym >> 8) & 0xff);
      payload[2] = (unsigned char) ((sym >> 16) & 0xff);
      payload[3] = (unsigned char) ((sym >> 24) & 0xff);
      payload[4] = (unsigned char) (f->frame_size & 0xff);
      payload[5] = (unsigned char) ((f->frame_size >> 8) & 0xff);
      payload[6] = (unsigned char) ((f->frame_size >> 16) & 0xff);
      payload[7] = (unsigned char) ((f->frame_size >> 24) & 0xff);
      if (!put_sval (&b, EIATTR_FRAME_SIZE, payload, 8))
	goto fail;
    }

  for (i = 0; i < nfunctions; i++)
    {
      const struct cuda_meta_func *f = &functions[i];
      unsigned long sym = f->func_symbol_index;

      payload[0] = (unsigned char) (sym & 0xff);
      payload[1] = (unsigned char) ((sym >> 8) & 0xff);
      payload[2] = (unsigned char) ((sym >> 16) & 0xff);
      payload[3] = (unsigned char) ((sym >> 24) & 0xff);
      payload[4] = (unsigned char) (f->regcount & 0xff);
      payload[5] = (unsigned char) ((f->regcount >> 8) & 0xff);
      payload[6] = (unsigned char) ((f->regcount >> 16) & 0xff);
      payload[7] = (unsigned char) ((f->regcount >> 24) & 0xff);
      if (!put_sval (&b, EIATTR_REGCOUNT, payload, 8))
	goto fail;
    }

  for (i = 0; i < nfunctions; i++)
    {
      const struct cuda_meta_func *f = &functions[i];
      unsigned long sym = f->func_symbol_index;

      if (!f->entry || !f->has_min_stack)
	continue;
      payload[0] = (unsigned char) (sym & 0xff);
      payload[1] = (unsigned char) ((sym >> 8) & 0xff);
      payload[2] = (unsigned char) ((sym >> 16) & 0xff);
      payload[3] = (unsigned char) ((sym >> 24) & 0xff);
      payload[4] = (unsigned char) (f->min_stack & 0xff);
      payload[5] = (unsigned char) ((f->min_stack >> 8) & 0xff);
      payload[6] = (unsigned char) ((f->min_stack >> 16) & 0xff);
      payload[7] = (unsigned char) ((f->min_stack >> 24) & 0xff);
      if (!put_sval (&b, EIATTR_MIN_STACK_SIZE, payload, 8))
	goto fail;
    }

  *buf = b.data;
  *len = b.len;
  return true;

 fail:
  free (b.data);
  return false;
}

struct cuda_meta_section *
cuda_meta_emit (size_t *count)
{
  struct cuda_meta_section *sections;
  size_t n = 0, i;
  bool global_needed = nfunctions != 0;

  errbuf[0] = '\0';
  if (count == NULL)
    return NULL;
  *count = 0;
  if (nfunctions == 0)
    return NULL;

  sections = calloc (nfunctions + 1, sizeof *sections);
  if (sections == NULL)
    {
      snprintf (errbuf, sizeof errbuf, "out of memory");
      return NULL;
    }

  for (i = 0; i < nfunctions; i++)
    {
      struct cuda_meta_func *f = &functions[i];
      bool any = f->has_maxntid || f->nparams != 0 || f->has_cbank_size;
      char *name;
      size_t len = strlen (f->name) + sizeof ".nv.info.";

      if (!any)
	continue;
      name = malloc (len);
      if (name == NULL)
	goto fail;
      snprintf (name, len, ".nv.info.%s", f->name);
      sections[n].name = name;
      sections[n].type = SHT_CUDA_INFO;
      sections[n].text_func = f->name;
      sections[n].sh_info_kind = CUDA_META_SH_INFO_TEXT;
      if (!cuda_meta_build_function_info (f, &sections[n].data,
					  &sections[n].size))
	goto fail;
      n++;
    }

  if (global_needed)
    {
      sections[n].name = strdup (".nv.info");
      if (sections[n].name == NULL)
	goto fail;
      sections[n].type = SHT_CUDA_INFO;
      sections[n].text_func = NULL;
      sections[n].sh_info_kind = CUDA_META_SH_INFO_NONE;
      if (!cuda_meta_build_global_info (&sections[n].data,
					&sections[n].size))
	goto fail;
      n++;
    }

  *count = n;
  return sections;

 fail:
  cuda_meta_free_sections (sections, nfunctions + 1);
  return NULL;
}

void
cuda_meta_free_sections (struct cuda_meta_section *sections, size_t count)
{
  size_t i;

  if (sections == NULL)
    return;
  for (i = 0; i < count; i++)
    {
      free (sections[i].name);
      free (sections[i].data);
    }
  free (sections);
}

/* ------------------------------------------------------------------ */
/* Directives.  */

static char *
skip_ws (char *p)
{
  while (*p != '\0' && isspace ((unsigned char) *p))
    p++;
  return p;
}

static bool
parse_uint (char **pp, unsigned long *out)
{
  char *p = skip_ws (*pp);
  char *end;
  unsigned long v;

  if (!isdigit ((unsigned char) *p))
    return false;
  v = strtoul (p, &end, 0);
  if (end == p)
    return false;
  *pp = end;
  *out = v;
  return true;
}

static bool
parse_name (char **pp, char **out, size_t *len)
{
  char *p = skip_ws (*pp);
  char *start = p;

  while (isalnum ((unsigned char) *p) || *p == '_' || *p == '$'
	 || *p == '.' || *p == '@')
    p++;
  if (p == start)
    return false;
  *out = start;
  *len = (size_t) (p - start);
  *pp = p;
  return true;
}

static bool
name_is (const char *s, size_t len, const char *literal)
{
  size_t n = strlen (literal);

  return len == n && memcmp (s, literal, n) == 0;
}

static bool
parse_sep (char **pp)
{
  char *p = skip_ws (*pp);

  if (*p == ',')
    {
      *pp = p + 1;
      return true;
    }
  return false;
}

void
cuda_meta_note_section (const char *section_name)
{
  const char *name;

  if (section_name == NULL)
    return;
  if (strncmp (section_name, ".text.", 6) == 0)
    name = section_name + 6;
  else if (strncmp (section_name, ".nv.info.", 9) == 0)
    name = section_name + 9;
  else if (strncmp (section_name, ".nv.shared.", 11) == 0)
    name = section_name + 11;
  else if (strncmp (section_name, ".nv.local.", 10) == 0)
    name = section_name + 10;
  else if (strncmp (section_name, ".nv.constant", 12) == 0)
    {
      const char *dot = strchr (section_name + 12, '.');
      name = dot != NULL ? dot + 1 : NULL;
    }
  else
    return;
  if (name != NULL && *name != '\0')
    cuda_meta_ensure (name);
}

bool
cuda_meta_try_directive (const char *name, char *args, const char **err)
{
  struct cuda_meta_func *f;
  char *p = args;

  errbuf[0] = '\0';
  if (err != NULL)
    *err = errbuf;

  if (strcmp (name, "regcount") == 0)
    {
      unsigned long v;
      if (!parse_uint (&p, &v) || v > 255)
	{
	  snprintf (errbuf, sizeof errbuf, "invalid .regcount");
	  return false;
	}
      f = current ();
      if (f == NULL)
	return false;
      f->regcount = (unsigned int) v;
      return true;
    }

  if (strcmp (name, "maxntid") == 0)
    {
      unsigned long v[3] = { 1, 1, 1 };
      int i;
      for (i = 0; i < 3; i++)
	{
	  if (i != 0)
	    parse_sep (&p);
	  if (!parse_uint (&p, &v[i]))
	    break;
	}
      f = current ();
      if (f == NULL)
	return false;
      f->has_maxntid = true;
      f->maxntid[0] = (unsigned int) v[0];
      f->maxntid[1] = (unsigned int) v[1];
      f->maxntid[2] = (unsigned int) v[2];
      return true;
    }

  if (strcmp (name, "entry") == 0 || strcmp (name, "func") == 0)
    {
      f = current ();
      if (f == NULL)
	return false;
      f->entry = name[0] == 'e';
      return true;
    }

  if (strcmp (name, "kparam") == 0)
    {
      f = current ();
      if (f == NULL)
	return false;
      f->entry = true;
      return true;
    }

  if (strcmp (name, "frame") == 0)
    {
      unsigned long v;
      if (!parse_uint (&p, &v))
	{
	  snprintf (errbuf, sizeof errbuf, "invalid .frame");
	  return false;
	}
      f = current ();
      if (f == NULL)
	return false;
      f->has_frame_size = true;
      f->frame_size = (unsigned int) v;
      return true;
    }

  if (strcmp (name, "minstack") == 0)
    {
      char *end;
      long v;
      p = skip_ws (p);
      v = strtol (p, &end, 0);
      if (end == p)
	{
	  snprintf (errbuf, sizeof errbuf, "invalid .minstack");
	  return false;
	}
      f = current ();
      if (f == NULL)
	return false;
      f->has_min_stack = true;
      f->min_stack = (int) v;
      return true;
    }

  if (strcmp (name, "cbanksize") == 0)
    {
      unsigned long v;
      if (!parse_uint (&p, &v) || v > 0xffff)
	{
	  snprintf (errbuf, sizeof errbuf, "invalid .cbanksize");
	  return false;
	}
      f = current ();
      if (f == NULL)
	return false;
      f->has_cbank_size = true;
      f->cbank_size = (unsigned int) v;
      return true;
    }

  if (strcmp (name, "param") == 0)
    {
      unsigned long size = 0, align = 0, space = CUDA_META_SPACE_CONST;
      unsigned long cbank = 0;
      unsigned int offset;
      char *pname;
      size_t pname_len;
      char *tok;
      size_t toklen;

      p = skip_ws (p);
      while (*p == '.')
	{
	  p++;
	  if (!parse_name (&p, &tok, &toklen))
	    break;
	  if (name_is (tok, toklen, "u32") || name_is (tok, toklen, "s32")
	      || name_is (tok, toklen, "f32"))
	    size = 4;
	  else if (name_is (tok, toklen, "u64")
		   || name_is (tok, toklen, "s64")
		   || name_is (tok, toklen, "f64"))
	    size = 8;
	  else if (name_is (tok, toklen, "size"))
	    {
	      if (!parse_uint (&p, &size))
		break;
	    }
	  else if (name_is (tok, toklen, "align"))
	    {
	      if (!parse_uint (&p, &align))
		break;
	      if (align == 0 || (align & (align - 1)) != 0)
		{
		  snprintf (errbuf, sizeof errbuf, ".param align must be a power of two");
		  return false;
		}
	      {
		unsigned int a = 0, v = (unsigned int) align;
		while (v > 1)
		  {
		    v >>= 1;
		    a++;
		  }
		align = a;
	      }
	    }
	  else if (name_is (tok, toklen, "space"))
	    {
	      char *s;
	      size_t slen;
	      if (!parse_name (&p, &s, &slen))
		break;
	      if (name_is (s, slen, "const"))
		space = CUDA_META_SPACE_CONST;
	      else if (name_is (s, slen, "global"))
		space = CUDA_META_SPACE_GLOBAL;
	      else if (name_is (s, slen, "shared"))
		space = CUDA_META_SPACE_SHARED;
	      else if (name_is (s, slen, "local"))
		space = CUDA_META_SPACE_LOCAL;
	      else
		space = CUDA_META_SPACE_GENERIC;
	    }
	  else if (name_is (tok, toklen, "cbank"))
	    {
	      if (!parse_uint (&p, &cbank))
		break;
	    }
	  else
	    {
	      snprintf (errbuf, sizeof errbuf,
			"unsupported .param qualifier `.%s'", tok);
	      return false;
	    }
	  p = skip_ws (p);
	}

      if (!parse_name (&p, &pname, &pname_len))
	{
	  snprintf (errbuf, sizeof errbuf, ".param needs a name");
	  return false;
	}
      if (size == 0)
	size = 4;
      if (align == 0)
	{
	  unsigned int v = (unsigned int) size, a = 0;
	  while (v > 1)
	    {
	      v >>= 1;
	      a++;
	    }
	  align = a;
	}
      f = current ();
      if (f == NULL)
	return false;
      offset = 0;
      {
	unsigned int i;
	for (i = 0; i < f->nparams; i++)
	  {
	    unsigned int end = f->params[i].offset + f->params[i].size;
	    if (end > offset)
	      offset = end;
	  }
      }
      offset = align_up (offset, 1u << align);
      {
	char *copy = strndup (pname, pname_len);
	if (copy == NULL)
	  {
	    snprintf (errbuf, sizeof errbuf, "out of memory");
	    return false;
	  }
	cuda_meta_add_param (f->name, copy, (unsigned int) size,
			     (unsigned int) align, (unsigned int) space,
			     (unsigned int) cbank, offset);
	free (copy);
      }
      return true;
    }

  if (strcmp (name, "section") == 0)
    {
      char *s;
      size_t slen;
      if (!parse_name (&p, &s, &slen))
	{
	  snprintf (errbuf, sizeof errbuf, ".section needs a name");
	  return false;
	}
      {
	char *copy = strndup (s, slen);
	if (copy != NULL)
	  {
	    cuda_meta_note_section (copy);
	    free (copy);
	  }
      }
      return true;
    }

  return false;
}
