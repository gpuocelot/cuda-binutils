/* LTO engine adapter for the CUDA device linker.

   Nothing from LLVM or libNVVM is linked into binutils: both engines are
   run as external processes, and this file is the only place that knows
   how to invoke them.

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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "lto-engine.h"

/* One backend.  An engine is a program plus the knowledge of how to drive
   it; adding a third engine means adding one entry here.  */

struct lto_backend
{
  const char *name;
  enum lto_engine_kind kind;
  /* Program that must exist for this backend to be usable.  For LLVM the
     probe program is llvm-link; llc is checked as well.  */
  const char *probe_program;
  /* Extra program that must also exist, or NULL.  */
  const char *probe_program2;
  /* Compile MODULES into OUT_PTX.  */
  bool (*compile) (const char *program, const char *program2,
		   char **modules, size_t n_modules,
		   const char *out_ptx, char **err);
};

struct lto_engine
{
  const struct lto_backend *backend;
  char *program;		/* resolved path or bare name */
  char *program2;		/* llc for the LLVM backend, else NULL */
  char *version;		/* first line of --version, or "unknown" */
};

/* ------------------------------------------------------------------ */
/* Small helpers                                                       */
/* ------------------------------------------------------------------ */

static bool
file_exists (const char *path)
{
  struct stat st;
  return path != NULL && stat (path, &st) == 0 && S_ISREG (st.st_mode);
}

static char *
lto_concat (const char *a, const char *b)
{
  size_t la = strlen (a);
  size_t lb = strlen (b);
  char *s = xmalloc (la + lb + 2);
  memcpy (s, a, la);
  s[la] = '/';
  memcpy (s + la + 1, b, lb);
  s[la + 1 + lb] = '\0';
  return s;
}

/* Resolve NAME against DIR when given, otherwise return a copy of NAME so
   that pex searches PATH.  Sets *ERR when DIR is given and nothing is
   there.  */

static char *
resolve_program (const char *name, const char *dir, char **err)
{
  if (dir != NULL && dir[0] != '\0')
    {
      char *candidate = lto_concat (dir, name);
      if (file_exists (candidate))
	return candidate;
      free (candidate);
      if (err != NULL)
	*err = xasprintf ("%s not found in %s", name, dir);
      return NULL;
    }
  /* No directory: let the platform search PATH.  */
  return xstrdup (name);
}

/* Run ARGV, capturing stdout into OUTNAME when non-NULL.  Returns true
   when the program ran and exited 0.  */

static bool
run_argv (char *const *argv, const char *outname, char **err,
	  const char *what, const char *program)
{
  int status = 0;
  int pexerr = 0;
  const char *msg;

  /* PEX_LAST is required for OUTNAME to be honoured: pex_one forwards the
     flags verbatim and only the last process in a pipeline gets its
     output redirected.  */
  msg = pex_one (PEX_LAST, argv[0], argv, "ld", outname, NULL, &status,
		 &pexerr);
  if (msg != NULL || pexerr != 0)
    {
      if (err != NULL)
	*err = xasprintf ("%s: cannot run `%s': %s", what, program,
			  msg != NULL ? msg : xstrerror (pexerr));
      return false;
    }
  if (!WIFEXITED (status) || WEXITSTATUS (status) != 0)
    {
      if (err != NULL)
	*err = xasprintf ("%s: `%s' failed with exit status %d",
			  what, program,
			  WIFEXITED (status) ? WEXITSTATUS (status) : -1);
      return false;
    }
  return true;
}

/* Read the first line of a version output file, trimmed.  */

static char *
read_first_line (const char *path)
{
  FILE *f = fopen (path, "r");
  char buf[256];

  if (f == NULL)
    return NULL;
  if (fgets (buf, sizeof buf, f) == NULL)
    {
      fclose (f);
      return NULL;
    }
  fclose (f);
  buf[strcspn (buf, "\r\n")] = '\0';
  while (buf[0] != '\0' && ISSPACE (buf[0]))
    memmove (buf, buf + 1, strlen (buf));
  while (buf[0] != '\0' && ISSPACE (buf[strlen (buf) - 1]))
    buf[strlen (buf) - 1] = '\0';
  return xstrdup (buf);
}

/* Ask PROGRAM for its version.  A missing --version is not fatal: the
   engine is still usable, we just report "unknown".  */

static char *
probe_version (const char *program)
{
  char *tmp = make_temp_file ("ltov");
  char *argv[3];
  char *version = NULL;

  argv[0] = (char *) program;
  argv[1] = (char *) "--version";
  argv[2] = NULL;

  if (tmp != NULL)
    {
      run_argv (argv, tmp, NULL, "probe", program);
      version = read_first_line (tmp);
      unlink (tmp);
      free (tmp);
    }
  return version != NULL ? version : xstrdup ("unknown");
}

/* ------------------------------------------------------------------ */
/* Backends                                                            */
/* ------------------------------------------------------------------ */

/* libNVVM is a library, not a program, so the nvvm backend drives a small
   shim.  The shim's contract is deliberately narrow and documented for
   users:

     nvvm-lto -o OUT.ptx MOD1.bc [MOD2.bc ...]

   It is expected to call nvvmCreateProgram / nvvmAddModuleToProgram /
   nvvmCompileProgram with the nvvm option string from the environment
   (NVVM_OPTIONS, default "-arch=compute_90").  We ship no NVIDIA code.  */

static bool
nvvm_compile (const char *program, const char *program2 ATTRIBUTE_UNUSED,
	      char **modules, size_t n_modules,
	      const char *out_ptx, char **err)
{
  char **argv = xmalloc ((n_modules + 4) * sizeof (char *));
  size_t i;
  bool ok;

  argv[0] = (char *) program;
  argv[1] = (char *) "-o";
  argv[2] = (char *) out_ptx;
  for (i = 0; i < n_modules; i++)
    argv[3 + i] = modules[i];
  argv[3 + n_modules] = NULL;

  ok = run_argv (argv, NULL, err, "nvvm", program);
  free (argv);
  return ok;
}

/* LLVM: llvm-link the modules, then lower with llc -march=nvptx64.  */

static bool
llvm_compile (const char *program, const char *program2,
	      char **modules, size_t n_modules,
	      const char *out_ptx, char **err)
{
  char *merged = make_temp_file ("ltobc");
  char **argv;
  size_t i;
  bool ok;

  if (merged == NULL)
    {
      *err = xstrdup ("llvm: cannot create a temporary file");
      return false;
    }

  argv = xmalloc ((n_modules + 4) * sizeof (char *));
  argv[0] = (char *) program;
  argv[1] = (char *) "-o";
  argv[2] = merged;
  for (i = 0; i < n_modules; i++)
    argv[3 + i] = modules[i];
  argv[3 + n_modules] = NULL;

  ok = run_argv (argv, NULL, err, "llvm-link", program);
  free (argv);

  if (ok)
    {
      char *lcargv[7];
      lcargv[0] = (char *) program2;
      lcargv[1] = (char *) "-march=nvptx64";
      lcargv[2] = (char *) "-o";
      lcargv[3] = (char *) out_ptx;
      lcargv[4] = merged;
      lcargv[5] = NULL;
      ok = run_argv (lcargv, NULL, err, "llc", program2);
    }

  unlink (merged);
  free (merged);
  return ok;
}

static const struct lto_backend lto_backends[] =
{
  { "nvvm", LTO_ENGINE_NVVM, "nvvm-lto", NULL, nvvm_compile },
  { "llvm", LTO_ENGINE_LLVM, "llvm-link", "llc", llvm_compile },
};

/* ------------------------------------------------------------------ */
/* Public interface                                                    */
/* ------------------------------------------------------------------ */

bool
lto_engine_kind_from_string (const char *s, enum lto_engine_kind *out)
{
  if (s == NULL)
    return false;
  if (strcmp (s, "auto") == 0)
    *out = LTO_ENGINE_AUTO;
  else if (strcmp (s, "nvvm") == 0)
    *out = LTO_ENGINE_NVVM;
  else if (strcmp (s, "llvm") == 0)
    *out = LTO_ENGINE_LLVM;
  else if (strcmp (s, "none") == 0)
    *out = LTO_ENGINE_NONE;
  else
    return false;
  return true;
}

static struct lto_engine *
try_backend (const struct lto_backend *be, const char *search_dir,
	     char **why_not)
{
  struct lto_engine *engine;
  char *err = NULL;
  char *prog = resolve_program (be->probe_program, search_dir, &err);
  char *prog2 = NULL;

  if (prog == NULL)
    {
      if (why_not != NULL && *why_not == NULL)
	*why_not = err != NULL
	  ? err : xasprintf ("%s not found", be->probe_program);
      else
	free (err);
      return NULL;
    }
  if (be->probe_program2 != NULL)
    {
      prog2 = resolve_program (be->probe_program2, search_dir, &err);
      if (prog2 == NULL)
	{
	  if (why_not != NULL && *why_not == NULL)
	    *why_not = err != NULL
	      ? err : xasprintf ("%s not found", be->probe_program2);
	  else
	    free (err);
	  free (prog);
	  return NULL;
	}
    }

  engine = xmalloc (sizeof *engine);
  engine->backend = be;
  engine->program = prog;
  engine->program2 = prog2;
  engine->version = probe_version (prog);
  return engine;
}

struct lto_engine *
lto_engine_create (enum lto_engine_kind kind, const char *search_dir,
		   char **err)
{
  size_t i;
  char *why_not = NULL;

  if (kind == LTO_ENGINE_NONE)
    {
      if (err != NULL)
	*err = xstrdup ("LTO is disabled by --lto-engine=none");
      return NULL;
    }

  for (i = 0; i < ARRAY_SIZE (lto_backends); i++)
    {
      const struct lto_backend *be = &lto_backends[i];
      struct lto_engine *engine;

      if (kind != LTO_ENGINE_AUTO && be->kind != kind)
	continue;
      engine = try_backend (be, search_dir, &why_not);
      if (engine != NULL)
	{
	  free (why_not);
	  return engine;
	}
    }

  if (err != NULL)
    {
      if (kind == LTO_ENGINE_AUTO)
	*err = xasprintf ("no LTO engine found (%s); pass --lto-engine-path=DIR "
			  "or select an engine explicitly with "
			  "--lto-engine={nvvm,llvm}",
			  why_not != NULL ? why_not : "nothing probed");
      else
	*err = xasprintf ("LTO engine `%s' is not available (%s); "
			  "pass --lto-engine-path=DIR",
			  kind == LTO_ENGINE_NVVM ? "nvvm" : "llvm",
			  why_not != NULL ? why_not : "not found");
    }
  free (why_not);
  return NULL;
}

bool
lto_engine_compile (struct lto_engine *engine,
		    char **modules, size_t n_modules,
		    const char *out_ptx, char **err)
{
  char *inner = NULL;

  if (engine == NULL)
    {
      *err = xstrdup ("no LTO engine");
      return false;
    }
  if (n_modules == 0)
    {
      *err = xstrdup ("no modules to compile");
      return false;
    }

  if (!engine->backend->compile (engine->program, engine->program2,
				 modules, n_modules, out_ptx, &inner))
    {
      /* Name the engine, its version, the modules and the failure.  The
	 caller prints this verbatim: LTO inputs are never dropped.  */
      size_t i, len = 0;
      char *list;

      for (i = 0; i < n_modules; i++)
	len += strlen (modules[i]) + 1;
      list = xmalloc (len + 1);
      list[0] = '\0';
      for (i = 0; i < n_modules; i++)
	{
	  strcat (list, modules[i]);
	  if (i + 1 < n_modules)
	    strcat (list, " ");
	}

      *err = xasprintf ("LTO engine %s (%s, %s): %s\n  modules: %s",
			engine->backend->name, engine->program,
			engine->version != NULL ? engine->version : "unknown",
			inner != NULL ? inner : "compilation failed",
			list);
      free (list);
      free (inner);
      return false;
    }
  free (inner);
  return true;
}

const char *
lto_engine_name (const struct lto_engine *engine)
{
  return engine != NULL ? engine->backend->name : "none";
}

const char *
lto_engine_version (const struct lto_engine *engine)
{
  return engine != NULL && engine->version != NULL ? engine->version
						   : "unknown";
}

const char *
lto_engine_program (const struct lto_engine *engine)
{
  return engine != NULL ? engine->program : "";
}

void
lto_engine_destroy (struct lto_engine *engine)
{
  if (engine == NULL)
    return;
  free (engine->program);
  free (engine->program2);
  free (engine->version);
  free (engine);
}
