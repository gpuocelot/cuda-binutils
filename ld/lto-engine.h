/* LTO engine adapter for the CUDA device linker.

   binutils never links an LTO optimiser into itself: LLVM and libNVVM are
   both external processes, driven by name.  This header is the boundary.

   Contract: given N LLVM bitcode modules, produce one PTX file, or fail
   with a diagnostic that names the engine, its version, the module list
   and the command line that failed.  LTO inputs are never silently
   dropped: a missing or failing engine is a hard error.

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

#ifndef LTO_ENGINE_H
#define LTO_ENGINE_H

#include <stddef.h>
#include <stdbool.h>

/* Which external LTO engine to use.  AUTO probes in order: nvvm, llvm.  */
enum lto_engine_kind
{
  LTO_ENGINE_AUTO = 0,
  LTO_ENGINE_NVVM,
  LTO_ENGINE_LLVM,
  LTO_ENGINE_NONE
};

struct lto_engine;

/* Create an engine from a kind and an optional search directory.  Returns
   NULL and sets *ERR when no engine of that kind can be found.  */
extern struct lto_engine *lto_engine_create (enum lto_engine_kind,
					     const char *search_dir,
					     char **err);

/* Run the engine over MODULES, writing PTX to OUT_PTX.
   Returns true on success; on failure sets *ERR to a malloc'd message
   describing the engine, its version, the modules and the failing
   command.  */
extern bool lto_engine_compile (struct lto_engine *engine,
				char **modules, size_t n_modules,
				const char *out_ptx, char **err);

/* Human-readable identity, for diagnostics and for recording in output.  */
extern const char *lto_engine_name (const struct lto_engine *);
extern const char *lto_engine_version (const struct lto_engine *);
extern const char *lto_engine_program (const struct lto_engine *);

extern void lto_engine_destroy (struct lto_engine *);

/* Parse "auto", "nvvm", "llvm", "none".  Returns false on an unknown
   name.  */
extern bool lto_engine_kind_from_string (const char *, enum lto_engine_kind *);

#endif /* LTO_ENGINE_H */
