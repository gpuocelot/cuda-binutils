/* cuda-meta.h -- CUDA cubin metadata (.nv.info) builder for GAS.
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

#ifndef CUDA_META_H
#define CUDA_META_H

#include <stdbool.h>
#include <stddef.h>

/* Address spaces of a kernel parameter (EIATTR_KPARAM_INFO).  */
#define CUDA_META_SPACE_NONE	0
#define CUDA_META_SPACE_LOCAL	1
#define CUDA_META_SPACE_SHARED	2
#define CUDA_META_SPACE_CONST	3
#define CUDA_META_SPACE_GLOBAL	4
#define CUDA_META_SPACE_GENERIC	5

/* sh_info policy for an emitted metadata section.  */
#define CUDA_META_SH_INFO_NONE	0
#define CUDA_META_SH_INFO_TEXT	1

struct cuda_meta_param
{
  char *name;
  unsigned int size;		/* bytes */
  unsigned int align_log2;
  unsigned int space;		/* CUDA_META_SPACE_* */
  unsigned int cbank;
  unsigned int offset;		/* byte offset in the parameter bank */
};

struct cuda_meta_func
{
  char *name;
  unsigned int regcount;
  bool entry;			/* kernel (STO_CUDA_ENTRY) */
  bool has_maxntid;
  unsigned int maxntid[3];
  bool has_frame_size;
  unsigned int frame_size;
  bool has_min_stack;
  int min_stack;
  unsigned int nparams;
  unsigned int params_cap;
  struct cuda_meta_param *params;
  bool has_cbank_size;
  unsigned int cbank_size;
  /* Filled by the caller once section/symbol indices are known.  */
  unsigned int text_section_index;
  unsigned int func_symbol_index;
  unsigned int cbank_symbol_index;
};

struct cuda_meta_section
{
  char *name;
  unsigned char *data;
  size_t size;
  unsigned int type;		/* SHT_CUDA_INFO for all of them */
  const char *text_func;	/* NULL for the global .nv.info */
  int sh_info_kind;		/* CUDA_META_SH_INFO_* */
};

extern void cuda_meta_init (void);
extern void cuda_meta_destroy (void);

extern struct cuda_meta_func *cuda_meta_ensure (const char *name);
extern struct cuda_meta_func *cuda_meta_lookup (const char *name);
extern void cuda_meta_set_current (const char *name);

/* Directive support.  NAME is the directive without the leading dot.
   Returns true when handled; on failure *ERR points at a static message.  */
extern bool cuda_meta_try_directive (const char *name, char *args,
				     const char **err);

/* Called by the front end for every section it creates.  */
extern void cuda_meta_note_section (const char *section_name);

extern void cuda_meta_set_regcount (const char *func, unsigned int n);
extern void cuda_meta_set_maxntid (const char *func, unsigned int x,
				   unsigned int y, unsigned int z);
extern void cuda_meta_set_frame_size (const char *func, unsigned int n);
extern void cuda_meta_set_min_stack (const char *func, int n);
extern void cuda_meta_set_cbank_size (const char *func, unsigned int n);
extern void cuda_meta_add_param (const char *func, const char *name,
				 unsigned int size, unsigned int align_log2,
				 unsigned int space, unsigned int cbank,
				 unsigned int offset);

/* Supply indices once gas has assigned them.  */
extern void cuda_meta_set_indices (const char *func,
				   unsigned int text_section_index,
				   unsigned int func_symbol_index,
				   unsigned int cbank_symbol_index);

/* regcount << 24 | function symbol index.  */
extern unsigned int cuda_meta_text_sh_info (const char *func);

/* Builders return malloc'ed buffers.  */
extern bool cuda_meta_build_function_info (const struct cuda_meta_func *func,
					   unsigned char **buf, size_t *len);
extern bool cuda_meta_build_global_info (unsigned char **buf, size_t *len);

/* Build every .nv.info section.  The returned array and its contents are
   malloc'ed; release with cuda_meta_free_sections.  */
extern struct cuda_meta_section *cuda_meta_emit (size_t *count);
extern void cuda_meta_free_sections (struct cuda_meta_section *sections,
				     size_t count);

extern const char *cuda_meta_last_error (void);

#endif /* CUDA_META_H */
