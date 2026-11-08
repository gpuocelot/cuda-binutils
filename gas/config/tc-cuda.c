/* tc-cuda.c -- Assembler for NVIDIA CUDA SASS.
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

#include "as.h"
#include "subsegs.h"
#include "elf/common.h"
#include "elf/nvidia.h"
#include <ctype.h>

const char comment_chars[]        = "#";
const char line_comment_chars[]   = "#";
const char line_separator_chars[] = ";";
const char EXP_CHARS[]            = "eE";
const char FLT_CHARS[]            = "fFdD";

/* Output class: cubins exist as both ELF32 and ELF64 for every SM.  */
static bool cuda_64bit = true;

/* Selected SASS machine, zero until -m or .target is seen.  */
static unsigned int cuda_mach = 0;
static bool cuda_mach_from_option = false;
static bool cuda_mach_from_directive = false;

/* A future opcodes/gas encoder provides this entry point.  It receives
   the mnemonic (without a guard), the operand string, the SM number,
   and fills BUF/LEN or returns false with an error in ERR.  Keeping it
   weak lets the target skeleton build before the encoders land.  */
typedef bool cuda_encode_fn (const char *, const char *, unsigned int,
			     char *, unsigned int *, const char **);
extern bool cuda_encode_insn (const char *, const char *, unsigned int,
			      char *, unsigned int *, const char **)
  __attribute__ ((weak));

const char *
cuda_target_format (void)
{
  return cuda_64bit ? "elf64-nvidia" : "elf32-nvidia";
}

/* Parse sm_80 / sm80 / 80 / compute_80 into a machine number.  */
static bool
cuda_parse_sm (const char *s, unsigned int *out)
{
  char *end;
  unsigned long v;

  if (strncmp (s, "compute_", 8) == 0)
    s += 8;
  else if (strncmp (s, "compute", 7) == 0)
    s += 7;
  else if (strncmp (s, "sm_", 3) == 0)
    s += 3;
  else if (strncmp (s, "sm", 2) == 0)
    s += 2;

  if (!isdigit ((unsigned char) *s))
    return false;
  v = strtoul (s, &end, 10);
  if (*end != '\0' || v < 20 || v > 200)
    return false;
  *out = (unsigned int) v;
  return true;
}

/* .target sm_XX */
static void
cuda_directive_target (int ignore ATTRIBUTE_UNUSED)
{
  char *p = input_line_pointer;
  char *start;
  unsigned int mach;

  while (isblank ((unsigned char) *p))
    p++;
  start = p;
  while (*p != '\0' && !isspace ((unsigned char) *p) && *p != ';')
    p++;
  if (p == start)
    {
      as_bad (_("missing machine after .target"));
      return;
    }
  input_line_pointer = p;
  {
    char *name = xstrndup (start, p - start);
    bool ok = cuda_parse_sm (name, &mach);
    free (name);
    if (!ok)
      {
	as_bad (_("invalid machine for .target"));
	return;
      }
  }

  if (cuda_mach_from_option && cuda_mach != mach)
    {
      as_bad (_(".target sm_%u conflicts with -m sm_%u"),
	      mach, cuda_mach);
      return;
    }
  cuda_mach = mach;
  cuda_mach_from_directive = true;
  bfd_set_arch_mach (stdoutput, bfd_arch_cuda, mach);
  input_line_pointer = p;
}

void
cuda_frob_symbol (symbolS *sym, int *punt)
{
  elf_frob_symbol (sym, punt);
  if (S_IS_FUNCTION (sym))
    S_SET_OTHER (sym, S_GET_OTHER (sym) | STO_CUDA_ENTRY);
}

void
cuda_elf_final_processing (void)
{
}

void
md_begin (void)
{
  /* Guards at the start of a line are names (@P0, @!P0).  */
  lex_type['@'] |= LEX_BEGIN_NAME;

  bfd_set_arch_mach (stdoutput, bfd_arch_cuda, cuda_mach);
}

void
md_assemble (char *str)
{
  char *p = str;
  char *mnemonic;
  char *operands;
  char buf[16];
  unsigned int len = 0;
  const char *err = NULL;

  while (isblank ((unsigned char) *p))
    p++;
  if (*p == '\0' || *p == ';')
    return;

  {
    char *start = p;
    while (*p != '\0' && !isspace ((unsigned char) *p) && *p != ';')
      p++;
    mnemonic = xstrndup (start, p - start);
  }
  while (isblank ((unsigned char) *p))
    p++;
  operands = p;

  if (cuda_encode_insn == NULL)
    {
      as_bad (_("no SASS encoder linked for `%s'"), mnemonic);
      free (mnemonic);
      return;
    }
  if (!cuda_encode_insn (mnemonic, operands, cuda_mach, buf, &len, &err))
    {
      as_bad ("%s", err != NULL ? err : _("cannot encode instruction"));
      free (mnemonic);
      return;
    }
  free (mnemonic);
  if (len == 0 || len > sizeof (buf))
    {
      as_bad (_("encoder returned an invalid instruction length"));
      return;
    }
  memcpy (frag_more (len), buf, len);
}

/* Round a section size up to its alignment.  */

valueT
md_section_align (segT segment, valueT size)
{
  int align = bfd_section_alignment (segment);

  return (size + ((valueT) 1 << align) - 1) & ~(((valueT) 1 << align) - 1);
}

/* Apply a fixup whose symbol is already resolved.  */

void
md_apply_fix (fixS *fixP, valueT *valP, segT seg ATTRIBUTE_UNUSED)
{
  char *where;
  valueT val = *valP;

  if (fixP->fx_addsy != NULL && !S_IS_DEFINED (fixP->fx_addsy))
    return;

  where = fixP->fx_frag->fr_literal + fixP->fx_where;
  switch (fixP->fx_size)
    {
    case 1:
      md_number_to_chars (where, val, 1);
      break;
    case 2:
      md_number_to_chars (where, val, 2);
      break;
    case 4:
      md_number_to_chars (where, val, 4);
      break;
    case 8:
      md_number_to_chars (where, val, 8);
      break;
    default:
      as_bad (_("unsupported fixup size %d"), fixP->fx_size);
      return;
    }
  fixP->fx_done = 1;
}

arelent *
tc_gen_reloc (asection *section ATTRIBUTE_UNUSED, fixS *fixP)
{
  arelent *reloc;

  reloc = XNEW (arelent);
  reloc->sym_ptr_ptr = XNEW (asymbol *);
  *reloc->sym_ptr_ptr = (fixP->fx_addsy != NULL
			 ? symbol_get_bfdsym (fixP->fx_addsy)
			 : bfd_abs_section_ptr->symbol);
  reloc->address = fixP->fx_frag->fr_address + fixP->fx_where;
  reloc->addend = fixP->fx_offset;
  reloc->howto = bfd_reloc_type_lookup (stdoutput, fixP->fx_r_type);
  if (reloc->howto == NULL)
    {
      as_bad_where (fixP->fx_file, fixP->fx_line,
		    _("no relocation type for fixup"));
      return NULL;
    }
  return reloc;
}

/* Command-line options.  */

enum options
{
  OPTION_64 = OPTION_MD_BASE,
  OPTION_32
};

const char md_shortopts[] = "m:";

const struct option md_longopts[] =
{
  { "64", no_argument, NULL, OPTION_64 },
  { "32", no_argument, NULL, OPTION_32 },
  { NULL, no_argument, NULL, 0 }
};

const size_t md_longopts_size = sizeof (md_longopts);

int
md_parse_option (int c, const char *arg)
{
  switch (c)
    {
    case 'm':
      {
	unsigned int mach;
	if (!cuda_parse_sm (arg, &mach))
	  {
	    as_fatal (_("unknown machine `%s'"), arg);
	    return 1;
	  }
	if (cuda_mach_from_directive && cuda_mach != mach)
	  as_fatal (_("-m sm_%u conflicts with .target sm_%u"),
		    mach, cuda_mach);
	cuda_mach = mach;
	cuda_mach_from_option = true;
	return 1;
      }
    case OPTION_64:
      cuda_64bit = true;
      return 1;
    case OPTION_32:
      cuda_64bit = false;
      return 1;
    default:
      return 0;
    }
}

/* Generic expression fallbacks required by gas.  The SASS operands are
   parsed by the encoder, not by gas' expression parser, so these are
   deliberately minimal.  */

void
md_operand (expressionS *exp)
{
  exp->X_op = O_illegal;
}

symbolS *
md_undefined_symbol (char *name ATTRIBUTE_UNUSED)
{
  return NULL;
}

const char *
md_atof (int type, char *litP, int *sizeP)
{
  return ieee_md_atof (type, litP, sizeP, false);
}

void
md_number_to_chars (char *buf, valueT val, int n)
{
  number_to_chars_littleendian (buf, val, n);
}

void
md_convert_frag (bfd *abfd ATTRIBUTE_UNUSED, segT sec ATTRIBUTE_UNUSED,
		 fragS *fragP ATTRIBUTE_UNUSED)
{
  as_fatal (_("fragment relaxation is not supported for CUDA SASS"));
}

int
md_estimate_size_before_relax (fragS *fragP ATTRIBUTE_UNUSED,
			       segT seg ATTRIBUTE_UNUSED)
{
  return 0;
}

long
md_pcrel_from (fixS *fixP)
{
  return fixP->fx_frag->fr_address + fixP->fx_where;
}

void
md_show_usage (FILE *stream)
{
  fprintf (stream, _("\
CUDA SASS options:\n\
  -m sm_XX                    select the SASS machine (sm_80, sm_86, ...)\n\
  --64 | --32                 select the cubin ELF class\n"));
}

const pseudo_typeS md_pseudo_table[] =
{
  { "target", cuda_directive_target, 0 },
  { NULL, NULL, 0 }
};
