/* tc-cuda.c -- Assembler for NVIDIA CUDA SASS.
   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of GAS, the GNU Assembler.

   GAS is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 3, or (at your option)
   any later version.

   GAS is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with GAS; see the file COPYING.  If not, write to the Free
   Software Foundation, 51 Franklin Street - Fifth Floor, Boston, MA
   02110-1301, USA.  */

#include "as.h"
#include "subsegs.h"
#include "elf/common.h"
#include "elf/nvidia.h"
#include "tc-cuda.h"
#include "cuda-enc-arch.h"
#include <ctype.h>
#include <errno.h>
#include <stdarg.h>
#include <string.h>
#include <strings.h>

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

/* Print the parsed instruction instead of calling the encoder.  */
static bool cuda_dump_operands = false;

/* Start of the statement being parsed, for column diagnostics.  */
static const char *cuda_stmt_start;

const char *
cuda_target_format (void)
{
  return cuda_64bit ? "elf64-nvidia" : "elf32-nvidia";
}

/* Sticky scheduling/control word applied to subsequent instructions
   (0..2^23-1).  gas does not schedule, and no safe default can be
   derived: 0 of 281600 ptxas instructions in the reference corpus carry
   zero control bits, and the field encodes scoreboard and barrier
   semantics, not just stall hints, so a guessed value could change
   program behaviour.  The modes are therefore explicit:
     unset  - zero bits are emitted, but the first instruction to do so
              is reported, so the default never passes silently;
     value  - .control 0x... supplied by the user (sticky);
     none   - .control none, explicit opt-in to zero control bits.  */
static unsigned long long cuda_control_value;
static bool cuda_control_set;
static bool cuda_control_none;
static bool cuda_control_warned;
static unsigned int cuda_bra32;
static bool cuda_bra32_set;

static void
cuda_directive_bra32 (int ignore ATTRIBUTE_UNUSED)
{
  offsetT value = get_absolute_expression ();

  if (value != 0 && value != 1)
    as_bad (_(".bra32 takes 0 or 1"));
  else
    {
      cuda_bra32 = (unsigned int) value;
      cuda_bra32_set = true;
    }
}

static void
cuda_directive_control (int ignore ATTRIBUTE_UNUSED)
{
  char *p = input_line_pointer;
  offsetT value;

  while (isblank ((unsigned char) *p))
    p++;

  /* On Maxwell and Pascal the scheduling word is a separate word of the
     32-byte group, not a field of the instruction word; the disassembler
     prints it as data and the assembler reproduces it as data.  There is
     no control field to fill, so the directive has no meaning there.  */
  if (cuda_mach >= 50 && cuda_mach <= 62)
    {
      as_bad (_("`.control' is not supported on sm_%u: the scheduling word "
		"of this architecture is a separate word of the group, not a "
		"field of the instruction"), cuda_mach);
      return;
    }

  /* `.control none' opts in to zero control bits explicitly.  */
  if (strncasecmp (p, "none", 4) == 0
      && !isalnum ((unsigned char) p[4]) && p[4] != '_')
    {
      input_line_pointer = p + 4;
      cuda_control_none = true;
      cuda_control_set = false;
      return;
    }

  /* `.control auto' is refused: see the comment on the state above.  */
  if (strncasecmp (p, "auto", 4) == 0
      && !isalnum ((unsigned char) p[4]) && p[4] != '_')
    {
      input_line_pointer = p + 4;
      /* The diagnostic below already explains the situation; do not
	 follow it with the generic missing-.control warning.  */
      cuda_control_warned = true;
      as_bad (_("`.control auto' is not supported: no control word can be "
	       "derived from the instruction stream (0 of the reference "
	       "corpus instructions carry zero control bits, and the field "
	       "encodes barrier semantics, not only stall hints).  Supply "
	       "`.control 0x...' from a disassembly, or `.control none' to "
	       "accept output that differs from ptxas"));
      return;
    }

  value = get_absolute_expression ();

  if (value < 0 || value > 0x7fffff)
    as_bad (_("control word must be in the range 0..0x7fffff"));
  else
    {
      cuda_control_value = (unsigned long long) value;
      cuda_control_set = true;
      cuda_control_none = false;
    }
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

/* ------------------------------------------------------------------ */
/* Operand parsing.  The front-end accepts the canonical text printed
   by the disassembler: guards, R/UR/P/PT, c[bank][ofs], [Rn+off],
   desc[URn][Rn.N], SR_ names, barrier ids and symbolic targets.  */

static const char *
cuda_kind_name (enum cuda_operand_kind kind)
{
  switch (kind)
    {
    case CUDA_OP_GPR:	return "gpr";
    case CUDA_OP_UGPR:	return "ugpr";
    case CUDA_OP_PRED:	return "pred";
    case CUDA_OP_UPRED:	return "upred";
    case CUDA_OP_IMM:	return "imm";
    case CUDA_OP_MEM:	return "mem";
    case CUDA_OP_CBANK:	return "cbank";
    case CUDA_OP_DESC:	return "desc";
    case CUDA_OP_TMEM:	return "tmem";
    case CUDA_OP_VECTOR:	return "vector";
    case CUDA_OP_SYSREG:	return "sysreg";
    case CUDA_OP_BARRIER:	return "barrier";
    case CUDA_OP_SYMBOL:	return "symbol";
    case CUDA_OP_STRING:	return "string";
    }
  return "?";
}

static void
cuda_op_error (const char *tok, const char *fmt, ...)
{
  char msg[200];
  va_list ap;

  va_start (ap, fmt);
  vsnprintf (msg, sizeof (msg), fmt, ap);
  va_end (ap);
  as_bad (_("operand `%s' at column %ld: %s"), tok,
	  cuda_stmt_start != NULL ? (long) (tok - cuda_stmt_start) + 1 : 0,
	  msg);
}

static char *
cuda_trim (char *s)
{
  char *e;

  while (*s != '\0' && isspace ((unsigned char) *s))
    s++;
  e = s + strlen (s);
  while (e > s && isspace ((unsigned char) e[-1]))
    *--e = '\0';
  return s;
}

/* True when the token is a hexadecimal literal ("0x1f"): such a literal
   spells the bits of the field it goes into, not a value.  */
static bool
cuda_is_hex_literal (const char *s)
{
  if (*s == '+' || *s == '-')
    s++;
  return s[0] == '0' && (s[1] == 'x' || s[1] == 'X');
}

static bool
cuda_parse_long (const char *s, long long *out){
  char *end;
  long long v;

  {
    const char *p = s;
    int base = 10;

    if (*p == '+' || *p == '-')
      p++;
    if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X'))
      base = 16;
    if (*s == '\0')
      return false;
    errno = 0;
    v = strtoll (s, &end, base);
  }
  if (errno != 0 || *end != '\0')
    return false;
  *out = v;
  return true;
}

/* The number of general purpose registers the target architecture has.
   Every Volta+ encoding table carries the GPR fields eight bits wide, so
   the count is 256 there; the Maxwell/Pascal generations have fewer.  The
   corpus uses registers up to R255 on sm_80, so a hardcoded R0..R63 limit
   rejected valid instructions.  */
static unsigned int
cuda_pred_count (void)
{
  /* gm10x encodes the guard in 4 bits (0..15, with 7 meaning "no guard"),
     so 8..15 name real predicates.  Volta and later have P0..P6.  */
  if (cuda_mach >= 50 && cuda_mach < 70)
    return 16;
  return 7;
}

static unsigned int
cuda_gpr_count (void)
{
  /* The register field is 8 bits wide in every generation the tables
     cover: the gm10x table declares GPR operands as {kind=GPR, width=8}
     for all 1136 entries, and the Volta+ tables use the same width.  A
     smaller limit would reject registers the hardware has.  */
  if (cuda_mach >= 50)
    return 256;
  return 32;
}

static bool
cuda_parse_reg (const char *s, const char *prefix, unsigned int max,
		unsigned int *out, const char **rest)
{
  const char *p = s + strlen (prefix);
  unsigned long v = 0;

  {
    size_t i;

    for (i = 0; prefix[i] != '\0'; i++)
      if (toupper ((unsigned char) s[i])
	  != toupper ((unsigned char) prefix[i]))
	return false;
  }
  if (!isdigit ((unsigned char) *p))
    return false;
  while (isdigit ((unsigned char) *p))
    {
      v = v * 10 + (*p - '0');
      if (v > max)
	return false;
      p++;
    }
  if (*p != '\0' && *p != '.' && *p != '+'
      && *p != '-' && *p != ']' && !isspace ((unsigned char) *p))
    return false;
  *out = (unsigned int) v;
  *rest = p;
  return true;
}

/* Parse a memory expression inside brackets.  */
static bool
cuda_parse_mem (char *s, struct cuda_operand *op, const char *tok)
{
  unsigned int r;
  const char *rest;
  long long off = 0;
  char sign = 0;

  op->reg = ~0U;
  op->imm = 0;
  op->width = 0;
  s = cuda_trim (s);
  if (*s == '\0')
    {
      cuda_op_error (tok, _("empty memory operand"));
      return false;
    }

  if (cuda_parse_reg (s, "UR", 63, &r, &rest))
    {
      op->reg = r;
      op->flags |= CUDA_OPF_UNIFORM;
      s = (char *) rest;
    }
  else if (strncasecmp (s, "RZ", 2) == 0
	   && (s[2] == '\0' || s[2] == '+' || s[2] == '-' || s[2] == '.'))
    {
      /* The zero register is the all-ones encoding (0xff), the same
	 value the disassembler prints as RZ.  The closing bracket has
	 already been cut by the caller.  */
      op->reg = 0xff;
      s += 2;
    }
  else if (cuda_parse_reg (s, "R", 255, &r, &rest))
    {
      op->reg = r;
      s = (char *) rest;
    }
  else
    {
      long long addr;
      if (!cuda_parse_long (s, &addr))
	{
	  cuda_op_error (tok, _("memory operand needs a register or an absolute address"));
	  return false;
	}
      op->imm = addr;
      op->kind = CUDA_OP_MEM;
      return true;
    }

  if (*s == '.' && (s[1] == 'X' || s[1] == 'x')
      && (((s[2] == '4' || s[2] == '8')
	   && (s[3] == '\0' || s[3] == '+' || s[3] == '-'))
	  || (s[2] == '1' && s[3] == '6'
	      && (s[4] == '\0' || s[4] == '+' || s[4] == '-'))))
    {
      op->flags |= (s[2] == '4' ? CUDA_OPF_SCALE_X4
		    : s[2] == '8' ? CUDA_OPF_SCALE_X8 : CUDA_OPF_SCALE_X16);
      s += s[2] == '1' ? 4 : 3;
    }
  else if (*s == '.' && strncasecmp (s + 1, "U32", 3) == 0
	   && (s[4] == '\0' || s[4] == '+' || s[4] == '-'))
    {
      op->flags |= CUDA_OPF_U32;
      s += 4;
    }
  else if (*s == '.')
    {
      char *end;
      s++;
      op->width = (unsigned int) strtoul (s, &end, 10);
      if (*end != '\0' && *end != '+' && *end != '-')
	{
	  cuda_op_error (tok, _("invalid width suffix"));
	  return false;
	}
      s = end;
    }

  /* [Rn+URm] / [Rn+URm+off]: the address is indexed by a uniform
     register (LDS on sm_80, as the disassembler prints it).  */
  if (s[0] == '+' && strncasecmp (s + 1, "URZ", 3) == 0
      && (s[4] == '\0' || s[4] == '+' || s[4] == '-'))
    {
      op->ureg = 63;
      op->flags |= CUDA_OPF_UREG_INDEX;
      s += 4;
    }
  else if (s[0] == '+' && (s[1] == 'U' || s[1] == 'u')
	   && cuda_parse_reg (s + 1, "UR", 63, &r, &rest))
    {
      op->ureg = r;
      op->flags |= CUDA_OPF_UREG_INDEX;
      s = (char *) rest;
    }

  if (*s == '+' || *s == '-')
    {
      sign = *s++;
      if (*s == '-' && sign == '+')	/* [R2+-0x10], as printed  */
	{
	  sign = '-';
	  s++;
	}
      if (!cuda_parse_long (s, &off))
	{
	  cuda_op_error (tok, _("memory offset is not a constant"));
	  return false;
	}
      if (sign == '-')
	off = -off;
    }
  else if (*s != '\0')
    {
      cuda_op_error (tok, _("unexpected text after memory base register"));
      return false;
    }

  op->imm = off;
  op->kind = CUDA_OP_MEM;
  return true;
}

static bool
cuda_parse_cbank (char *s, struct cuda_operand *op, const char *tok)
{
  char *close, *inner, *next;
  long long bank;

  op->reg = ~0U;
  op->bank = ~0U;
  op->imm = 0;
  op->width = 0;
  s = cuda_trim (s + 2);		/* skip "c["  */
  close = strchr (s, ']');
  if (close == NULL)
    {
      cuda_op_error (tok, _("missing ] in constant bank"));
      return false;
    }
  *close = '\0';
  if (!cuda_parse_long (cuda_trim (s), &bank) || bank < 0 || bank > 63)
    {
      cuda_op_error (tok, _("constant bank must be 0..63"));
      return false;
    }
  next = cuda_trim (close + 1);
  if (*next != '[')
    {
      cuda_op_error (tok, _("missing [offset] after constant bank"));
      return false;
    }
  inner = cuda_trim (next + 1);
  close = strchr (inner, ']');
  if (close == NULL)
    {
      cuda_op_error (tok, _("missing ] after constant bank offset"));
      return false;
    }
  *close = '\0';
  if (!cuda_parse_mem (inner, op, tok))
    return false;
  op->kind = CUDA_OP_CBANK;
  op->bank = (unsigned int) bank;
  return true;
}

static bool
cuda_parse_desc (char *s, struct cuda_operand *op, const char *tok)
{
  char *close, *inner;
  unsigned int ureg;
  const char *rest;

  op->reg = ~0U;
  op->bank = ~0U;
  op->imm = 0;
  op->width = 0;
  s = cuda_trim (s + 5);		/* skip "desc["  */
  if (!cuda_parse_reg (s, "UR", 63, &ureg, &rest))
    {
      cuda_op_error (tok, _("descriptor needs a uniform register base"));
      return false;
    }
  op->ureg = ureg;
  close = strchr ((char *) rest, ']');
  if (close == NULL)
    {
      cuda_op_error (tok, _("missing ] after descriptor register"));
      return false;
    }
  inner = cuda_trim (close + 1);
  if (*inner != '[')
    {
      cuda_op_error (tok, _("missing [address] after descriptor register"));
      return false;
    }
  inner = cuda_trim (inner + 1);
  close = strchr (inner, ']');
  if (close == NULL)
    {
      cuda_op_error (tok, _("missing ] after descriptor address"));
      return false;
    }
  *close = '\0';
  if (!cuda_parse_mem (inner, op, tok))
    return false;
  if (op->flags & CUDA_OPF_UREG_INDEX)
    {
      cuda_op_error (tok, _("a descriptor address has no uniform index"));
      return false;
    }
  op->ureg = ureg;
  op->kind = CUDA_OP_DESC;
  return true;
}

/* True when S (the operand without its ".reuse") is a general register:
   R<number> or RZ.  */

static bool
cuda_parse_operand_reuse_ok (const char *s)
{
  if (strcasecmp (s, "RZ") == 0)
    return true;
  if (toupper ((unsigned char) s[0]) != 'R' || s[1] == '\0')
    return false;
  return strspn (s + 1, "0123456789") == strlen (s + 1);
}

static bool
cuda_parse_operand (char *tok, struct cuda_operand *op)
{
  unsigned int r;
  const char *rest = NULL;
  long long v;
  char *s = cuda_trim (tok);

  memset (op, 0, sizeof (*op));
  op->reg = ~0U;
  op->bank = ~0U;
  op->column = (unsigned int) (tok - cuda_stmt_start) + 1;
  if (*s == '\0')
    {
      cuda_op_error (tok, _("empty operand"));
      return false;
    }

  if (*s == '|')
    {
      char *end = s + strlen (s) - 1;
      if (end <= s || *end != '|')
	{
	  cuda_op_error (tok, _("unterminated |...| operand"));
	  return false;
	}
      *end = '\0';
      s++;
      op->flags |= CUDA_OPF_ABSOLUTE;
    }
  while (*s == '~' || *s == '!'
	 || (*s == '-' && s[1] != '\0'
	     && !isdigit ((unsigned char) s[1]) && s[1] != '.'))
    {
      op->flags |= (*s == '-' ? CUDA_OPF_NEGATE : CUDA_OPF_COMPLEMENT);
      s++;
    }

  /* The operand-reuse marker the disassembler prints after a general
     register, R5.reuse.  It is not part of the register: it sets the
     reuse bit of the register's field in the control word (cuda-enc.c),
     and the encoder refuses it where that field has no reuse slot.  Only
     a general register can carry it.  */
  {
    size_t len = strlen (s);

    if (len > 6 && strcasecmp (s + len - 6, ".reuse") == 0)
      {
	s[len - 6] = '\0';
	if (!cuda_parse_operand_reuse_ok (s))
	  {
	    cuda_op_error (tok, _("`.reuse' is only valid on a general "
				  "register"));
	    return false;
	  }
	op->flags |= CUDA_OPF_REUSE;
      }
  }

  /* A scoreboard list, "DEPBAR {5,4,3,2,1,0}": the set bits of the
     field, listed from the highest (opcodes/cuda-dis.c).  */
  if (*s == '{')
    {
      char *q = s + 1;
      unsigned long long mask = 0;

      for (;;)
	{
	  char *end;
	  unsigned long b;

	  while (isblank ((unsigned char) *q))
	    q++;
	  if (!isdigit ((unsigned char) *q))
	    break;
	  b = strtoul (q, &end, 10);
	  if (b >= 32 || (mask & (1ULL << b)) != 0)
	    break;
	  mask |= 1ULL << b;
	  q = end;
	  while (isblank ((unsigned char) *q))
	    q++;
	  if (*q == ',')
	    q++;
	  else
	    break;
	}
      if (*q != '}' || q[1] != '\0' || mask == 0)
	{
	  cuda_op_error (tok, _("malformed scoreboard list"));
	  return false;
	}
      op->kind = CUDA_OP_IMM;
      op->imm = (long long) mask;
      op->flags |= CUDA_OPF_HEX;
      return true;
    }
  if (strncasecmp (s, "c[", 2) == 0)
    return cuda_parse_cbank (s, op, tok);
  if (strncasecmp (s, "desc[", 5) == 0)
    return cuda_parse_desc (s, op, tok);
  if (*s == '[')
    {
      char *close = strrchr (s, ']');
      if (close == NULL || close[1] != '\0')
	{
	  cuda_op_error (tok, _("unterminated memory operand"));
	  return false;
	}
      *close = '\0';
      return cuda_parse_mem (s + 1, op, tok);
    }
  if (strncasecmp (s, "tmem[", 5) == 0 || strncasecmp (s, "vec[", 4) == 0)
    {
      op->kind = (toupper ((unsigned char) s[0]) == 'T'
		  ? CUDA_OP_TMEM : CUDA_OP_VECTOR);
      op->name = xstrdup (s);
      return true;
    }

  if (strcasecmp (s, "RZ") == 0)
    {
      op->kind = CUDA_OP_GPR;
      op->reg = 255;
      op->flags |= CUDA_OPF_ZERO;
      return true;
    }
  if (strcasecmp (s, "URZ") == 0)
    {
      op->kind = CUDA_OP_UGPR;
      op->reg = 63;
      op->flags |= CUDA_OPF_UNIFORM | CUDA_OPF_ZERO;
      return true;
    }
  if (strcasecmp (s, "PT") == 0)
    {
      op->kind = CUDA_OP_PRED;
      op->reg = 7;
      return true;
    }
  if (strcasecmp (s, "UPT") == 0)
    {
      op->kind = CUDA_OP_UPRED;
      op->reg = 7;
      op->flags |= CUDA_OPF_UNIFORM;
      return true;
    }
  /* The named convergence-barrier states a BMOV moves, spelt as the
     disassembler prints them (cuda_cbu_state_names, elf/nvidia.h).  */
  {
    unsigned int k;

    for (k = 0; k < 16; k++)
      if (strcmp (s, cuda_cbu_state_names[k]) == 0)
	{
	  op->kind = CUDA_OP_BARRIER;
	  op->reg = CUDA_CBU_STATE_NAMED + k;
	  return true;
	}
    /* MCOLLECTIVE, the convergence-barrier unit state 32, is named by
       the disassembler on sm_90 alone (opcodes/cuda-dis.c prints the
       value 0x20 of the cbu_state field that way, and prints the number
       on every other architecture), so the name is a name of that
       architecture only.  */
    if (cuda_mach == 90 && strcmp (s, "MCOLLECTIVE") == 0)
      {
	op->kind = CUDA_OP_BARRIER;
	op->reg = CUDA_CBU_STATE_NAMED + 16;
	return true;
      }
    /* The PC register an RPCMOV reads or writes: the printer writes the
       RpcN field as "Rpc.LO" or "Rpc.HI" (opcodes/cuda-dis.c), and the
       header names the two values of that field (KEYWORD_PC_REG_RPC_LO
       0 and KEYWORD_PC_REG_RPC_HI 1; ga10x_sass.h and its siblings).
       The flag says the operand names that field and no other one.  */
    if (strcasecmp (s, "Rpc.LO") == 0 || strcasecmp (s, "Rpc.HI") == 0)
      {
	op->kind = CUDA_OP_BARRIER;
	op->reg = strcasecmp (s, "Rpc.HI") == 0 ? 1 : 0;
	op->flags |= CUDA_OPF_PCREG;
	return true;
      }
    /* A special register whose name depends on the architecture
       (cuda_sr_arch_names); the encoder checks the architecture.  */
    for (k = 0;
	 k < sizeof (cuda_sr_arch_names) / sizeof (cuda_sr_arch_names[0]); k++)
      if (strcmp (s, cuda_sr_arch_names[k].name) == 0)
	{
	  op->kind = CUDA_OP_SYSREG;
	  op->name = xstrdup (s);
	  return true;
	}
  }
  if (strncasecmp (s, "SR_", 3) == 0 || strcasecmp (s, "SRZ") == 0)
    {
      op->kind = CUDA_OP_SYSREG;
      op->name = xstrdup (s);
      return true;
    }
  /* The special registers the disassembler has no name for are printed
     as SR<number>; they are special registers, not symbols.  */
  if (strncasecmp (s, "SR", 2) == 0 && isdigit ((unsigned char) s[2]))
    {
      const char *p = s + 2;

      while (isdigit ((unsigned char) *p))
	p++;
      if (*p == '\0')
	{
	  op->kind = CUDA_OP_SYSREG;
	  op->name = xstrdup (s);
	  return true;
	}
    }
  if (cuda_parse_reg (s, "UR", 63, &r, &rest))
    {
      op->kind = CUDA_OP_UGPR;
      op->reg = r;
      op->flags |= CUDA_OPF_UNIFORM;
    }
  else if (cuda_parse_reg (s, "UP", 7, &r, &rest))
    {
      op->kind = CUDA_OP_UPRED;
      op->reg = r;
      op->flags |= CUDA_OPF_UNIFORM;
    }
  else if (cuda_parse_reg (s, "R", 255, &r, &rest))
    {
      if (r >= cuda_gpr_count ())
	{
	  cuda_op_error (tok,
			 _("GPR R%u is outside the supported range R0..R%u"),
			 r, cuda_gpr_count () - 1);
	  return false;
	}
      op->kind = CUDA_OP_GPR;
      op->reg = r;
    }
  else if (cuda_parse_reg (s, "P", 7, &r, &rest))
    {
      op->kind = CUDA_OP_PRED;
      op->reg = r;
    }
  else if (cuda_parse_reg (s, "B", 15, &r, &rest)
	   && (*rest == '\0' || isspace ((unsigned char) *rest)))
    {
      op->kind = CUDA_OP_BARRIER;
      op->reg = r;
      return true;
    }
  else if (cuda_parse_long (s, &v))
    {
      op->kind = CUDA_OP_IMM;
      op->imm = v;
      if (cuda_is_hex_literal (s))
	/* A hexadecimal literal spells the bits of the field, the way
	   the older prints of the floating-point constants did.  */
	op->flags |= CUDA_OPF_HEX;
      else
	{
	  /* A decimal literal is a value.  Keep it as one: a field that
	     holds a floating-point constant reads the value the
	     disassembler prints ("2", "1.9375"), not the bits behind
	     it.  */
	  op->fimm = strtod (s, NULL);
	  op->flags |= CUDA_OPF_DECIMAL;
	}
      return true;
    }
  else if ((*s == '.' || isdigit ((unsigned char) *s)
	    || ((*s == '+' || *s == '-')
		&& (isdigit ((unsigned char) s[1]) || s[1] == '.')))
	   && (strchr (s, '.') != NULL || strchr (s, 'e') != NULL
	       || strchr (s, 'E') != NULL)
	   && strncmp (s, "0x", 2) != 0 && strncmp (s, "0X", 2) != 0)
    {
      char *end;
      double d = strtod (s, &end);
      if (*end == '\0')
	{
	  op->kind = CUDA_OP_IMM;
	  op->fimm = d;
	  op->flags |= CUDA_OPF_FLOAT | CUDA_OPF_DECIMAL;
	  return true;
	}
      cuda_op_error (tok, _("malformed floating-point immediate"));
      return false;
    }
  else
    {
      const char *p = s;
      bool reglike = false;

      if (strncasecmp (p, "UR", 2) == 0 || strncasecmp (p, "UP", 2) == 0)
	{
	  p += 2;
	  reglike = true;
	}
      else if (toupper ((unsigned char) p[0]) == 'R'
	       || toupper ((unsigned char) p[0]) == 'P'
	       || toupper ((unsigned char) p[0]) == 'B')
	{
	  p += 1;
	  reglike = true;
	}

      /* Reject only tokens that are exactly a register name with an
	 out-of-range number; R0x / P0_label are legal symbols.  */
      if (reglike && *p != '\0'
	  && strspn (p, "0123456789") == strlen (p))
	{
	  cuda_op_error (tok, _("invalid register or register number out of range"));
	  return false;
	}
      if (strncasecmp (s, "UPT", 3) == 0 && isdigit ((unsigned char) s[3]))
	{
	  cuda_op_error (tok, _("invalid uniform predicate register"));
	  return false;
	}

      if (isalpha ((unsigned char) *s) || *s == '_' || *s == '.'
	  || *s == '$')
	{
	  op->kind = CUDA_OP_SYMBOL;
	  op->name = xstrdup (s);
	  return true;
	}
      cuda_op_error (tok, _("unrecognised operand syntax"));
      return false;
    }

  /* A register may carry a width suffix such as R2.64.  */
  if (*rest == '.')
    {
      char *end;
      op->width = (unsigned int) strtoul (rest + 1, &end, 10);
      if (*end != '\0')
	{
	  cuda_op_error (tok, _("invalid width suffix on register"));
	  return false;
	}
    }
  else if (*rest != '\0')
    {
      cuda_op_error (tok, _("unexpected text after register"));
      return false;
    }
  return true;
}

/* Parse an optional leading guard.  */
static bool
cuda_parse_guard (char **pp, struct cuda_insn_request *req)
{
  char *p = *pp;
  unsigned int r;

  req->guard = 7;
  req->guard_neg = 0;
  req->guard_uniform = 0;
  while (isblank ((unsigned char) *p))
    p++;
  if (*p != '@')
    {
      *pp = p;
      return true;
    }
  p++;
  if (*p == '!')
    {
      /* The gm10x encoder does not read guard_neg, so a negated guard
	 there would be dropped and the instruction would encode as if the
	 guard were not negated.  Refuse rather than emit different code.  */
      if (cuda_mach >= 50 && cuda_mach < 70)
	{
	  as_bad (_("a negated predicate guard is not supported on sm_%u"),
		  cuda_mach);
	  return false;
	}
      req->guard_neg = 1;
      p++;
    }
  if (toupper ((unsigned char) p[0]) == 'P'
      && toupper ((unsigned char) p[1]) == 'T')
    {
      req->guard = 7;
      p += 2;
    }
  else if (toupper ((unsigned char) p[0]) == 'U'
	   && toupper ((unsigned char) p[1]) == 'P'
	   && toupper ((unsigned char) p[2]) == 'T')
    {
      req->guard = 7;
      req->guard_uniform = 1;
      p += 3;
    }
  else if (toupper ((unsigned char) p[0]) == 'U'
	   && toupper ((unsigned char) p[1]) == 'P'
	   && isdigit ((unsigned char) p[2]))
    {
      const char *rest;
      if (!cuda_parse_reg (p, "UP", 7, &r, &rest))
	{
	  as_bad (_("invalid uniform predicate guard"));
	  return false;
	}
      req->guard = r;
      req->guard_uniform = 1;
      p = (char *) rest;
    }
  else
    {
      const char *rest;
      /* The predicate count is per architecture: Volta and later have
	 P0..P6, while the gm10x guard field is 4 bits wide and 8..15 are
	 ordinary predicates.  P7 is NOT a predicate on gm10x: the encoding
	 uses 7 for "no guard", so accepting it would silently drop the
	 guard.  */
      if (!cuda_parse_reg (p, "P", cuda_pred_count () - 1, &r, &rest)
	  || (cuda_mach >= 50 && cuda_mach < 70 && r == 7))
	{
	  as_bad (_("invalid predicate guard at column %ld"),
		  cuda_stmt_start != NULL ? (long) (p - cuda_stmt_start) + 1 : 0);
	  return false;
	}
      req->guard = r;
      p = (char *) rest;
    }
  if (*p != '\0' && !isspace ((unsigned char) *p))
    {
      as_bad (_("unexpected text after predicate guard"));
      return false;
    }
  while (isblank ((unsigned char) *p))
    p++;
  if (*p == '@')
    {
      as_bad (_("multiple predicate guards on one instruction"));
      return false;
    }
  *pp = p;
  return true;
}

/* Section-relative offset of the next instruction byte.  Gas keeps the
   section contents in one obstack; subtracting the fragment headers from
   the allocated size counts every byte emitted by any directive without a
   hand-maintained list, including alignment padding and revisited
   sections.  */
struct cuda_pc_entry
{
  segT seg;
  addressT count;
  /* Name of the last directive that emitted bytes into this section, so
     the pc-drift diagnostic can point at it instead of printing counts
     only.  NULL when no directive has emitted yet.  */
  const char *last_directive;
  struct cuda_pc_entry *next;
};

static struct cuda_pc_entry *cuda_pc_entries;

static addressT *
cuda_pc_slot (void)
{
  struct cuda_pc_entry *e;

  for (e = cuda_pc_entries; e != NULL; e = e->next)
    if (e->seg == now_seg)
      return &e->count;
  e = XNEW (struct cuda_pc_entry);
  e->seg = now_seg;
  e->count = 0;
  e->last_directive = NULL;
  e->next = cuda_pc_entries;
  cuda_pc_entries = e;
  return &e->count;
}

/* Record that DIRECTIVE emitted bytes into the current section, so that a
   pc drift can be reported against a named directive.  */
static void
cuda_note_directive (const char *directive)
{
  struct cuda_pc_entry *e;

  for (e = cuda_pc_entries; e != NULL; e = e->next)
    if (e->seg == now_seg)
      {
	e->last_directive = directive;
	return;
      }
  (void) cuda_pc_slot ();
  cuda_note_directive (directive);
}

static bfd_vma
cuda_current_pc (void)
{
  if (now_seg == absolute_section)
    return abs_section_offset;
  return *cuda_pc_slot ();
}

/* End-of-assembly safety net: if a directive emitted bytes without
   advancing the pc counter, fail loudly instead of silently skewing
   branch displacements.  */
void
cuda_post_relax_hook (void)
{
  struct cuda_pc_entry *e;

  if (cuda_dump_operands || had_errors ())
    return;
  /* Runs after relax_seg/size_seg convert align/space fragments and
     before bfd_close, so fragment sizes are final and still valid.  */
  for (e = cuda_pc_entries; e != NULL; e = e->next)
    {
      frchainS *fc;
      addressT actual = 0;

      for (fc = seg_info (e->seg)->frchainP; fc != NULL; fc = fc->frch_next)
	{
	  fragS *f;
	  for (f = fc->frch_root; f != NULL; f = f->fr_next)
	    actual += f->fr_fix + f->fr_offset * f->fr_var;
	}
      if (actual != e->count)
	{
	  addressT align = (addressT) 1 << bfd_section_alignment (e->seg);
	  addressT rounded = (e->count + align - 1) & ~(align - 1);

	  /* Only the final section-align tail may differ; anything else is
	     uncounted content.  */
	  if (actual != rounded)
	    {
	      if (e->last_directive != NULL)
		as_fatal (_("CUDA pc drift in section %s: counter %lu, emitted "
			    "%lu; the last directive to emit was `.%s'; the "
			    "output may exist and is invalid"),
			  segment_name (e->seg), (unsigned long) e->count,
			  (unsigned long) actual, e->last_directive);
	      as_fatal (_("CUDA pc drift in section %s: counter %lu, emitted "
			  "%lu; the output may exist and is invalid"),
			segment_name (e->seg), (unsigned long) e->count,
			(unsigned long) actual);
	    }
	}
    }
}

static void
cuda_emit_pad (addressT n, int fill)
{
  if (n != 0)
    {
      char *p = frag_more (n);
      memset (p, fill, n);
      *cuda_pc_slot () += n;
      cuda_note_directive (".fill");
    }
}

static void
cuda_directive_zero (int ignore ATTRIBUTE_UNUSED)
{
  offsetT n = get_absolute_expression ();
  if (n < 0)
    as_bad (_("negative size for .zero/.space"));
  else
    cuda_emit_pad ((addressT) n, 0);
}

static void
cuda_directive_org (int ignore ATTRIBUTE_UNUSED)
{
  offsetT target = get_absolute_expression ();
  addressT *pc = cuda_pc_slot ();

  if (target < 0 || (addressT) target < *pc)
    as_bad (_(".org target is before the current location"));
  else if ((addressT) target > *pc)
    cuda_emit_pad (target - *pc, 0);
}

static void
cuda_directive_align (int ignore ATTRIBUTE_UNUSED)
{
  offsetT n = get_absolute_expression ();
  int fill = 0;
  addressT align, pc, pad;

  if (*input_line_pointer == ',')
    {
      input_line_pointer++;
      fill = (int) get_absolute_expression ();
    }
  if (n < 0 || n > 20)
    {
      as_bad (_(".align value out of range"));
      return;
    }
  align = (addressT) 1 << n;
  record_alignment (now_seg, (unsigned int) n);
  pc = *cuda_pc_slot ();
  pad = (align - (pc % align)) % align;
  cuda_emit_pad (pad, fill);
}

static void
cuda_directive_balign (int ignore ATTRIBUTE_UNUSED)
{
  offsetT n = get_absolute_expression ();
  int fill = 0;
  addressT align, pc, pad;

  if (*input_line_pointer == ',')
    {
      input_line_pointer++;
      fill = (int) get_absolute_expression ();
    }
  if (n <= 0)
    {
      as_bad (_(".balign value out of range"));
      return;
    }
  align = (addressT) n;
  {
    unsigned int bits = 0;
    while (((addressT) 1 << bits) < align && bits < 20)
      bits++;
    record_alignment (now_seg, bits);
  }
  pc = *cuda_pc_slot ();
  pad = (align - (pc % align)) % align;
  cuda_emit_pad (pad, fill);
}

static void
cuda_directive_fill (int ignore ATTRIBUTE_UNUSED)
{
  offsetT repeat = get_absolute_expression ();
  offsetT size = 1;
  offsetT value = 0;
  char pattern[8];
  addressT *pc = cuda_pc_slot ();
  addressT i;

  if (*input_line_pointer == ',')
    {
      input_line_pointer++;
      size = get_absolute_expression ();
      if (*input_line_pointer == ',')
	{
	  input_line_pointer++;
	  value = get_absolute_expression ();
	}
    }
  if (repeat < 0 || size <= 0 || size > (offsetT) sizeof (pattern))
    {
      as_bad (_("invalid .fill operands"));
      return;
    }
  md_number_to_chars (pattern, (valueT) value, size);
  for (i = 0; i < (addressT) repeat; i++)
    {
      char *p = frag_more (size);
      memcpy (p, pattern, size);
    }
  *pc += (addressT) repeat * size;
}

static void
cuda_directive_cons (int nbytes)
{
  char *p = input_line_pointer;
  int depth = 0;
  int count = 1;

  while (*p != '\0' && *p != ';' && *p != '\n')
    {
      if (*p == '(' || *p == '[')
	depth++;
      else if (*p == ')' || *p == ']')
	depth--;
      else if (*p == ',' && depth == 0)
	count++;
      p++;
    }
  cons (nbytes);
  *cuda_pc_slot () += (addressT) count * nbytes;
  cuda_note_directive (".byte/.short/.hword/.2byte/.word/.4byte/.long/.8byte/.quad");
}

static void
cuda_directive_float (int kind)
{
  char *p = input_line_pointer;
  int depth = 0;
  int count = 1;

  while (*p != '\0' && *p != ';')
    {
      if (*p == '(' || *p == '[')
	depth++;
      else if (*p == ')' || *p == ']')
	depth--;
      else if (*p == ',' && depth == 0)
	count++;
      p++;
    }
  float_cons (kind);
  *cuda_pc_slot () += (addressT) count * (kind == 'd' ? 8 : 4);
}

/* .ds/.dcb use gas' default element size of two bytes.  */
static void
cuda_directive_ds (int ignore ATTRIBUTE_UNUSED)
{
  offsetT n = get_absolute_expression ();
  if (n < 0)
    as_bad (_("negative .ds size"));
  else
    cuda_emit_pad ((addressT) n * 2, 0);
}

static void
cuda_directive_dcb (int ignore ATTRIBUTE_UNUSED)
{
  offsetT n = get_absolute_expression ();
  int fill = 0;
  addressT i;

  if (*input_line_pointer == ',')
    {
      input_line_pointer++;
      fill = (int) get_absolute_expression ();
    }
  if (n < 0)
    {
      as_bad (_("negative .dcb count"));
      return;
    }
  for (i = 0; i < (addressT) n * 2; i++)
    cuda_emit_pad (1, fill);
}

static void
cuda_directive_string (int append_zero)
{
  char *p = input_line_pointer;
  addressT n = 0;

  while (isspace ((unsigned char) *p))
    p++;
  if (*p == '"')
    {
      p++;
      while (*p != '\0' && *p != '"' && *p != '\n')
	{
	  if (*p == '\\' && p[1] != '\0')
	    {
	      p++;
	      if (*p >= '0' && *p <= '7')
		{
		  int digits = 0;
		  while (digits < 3 && *p >= '0' && *p <= '7')
		    {
		      p++;
		      digits++;
		    }
		}
	      else if (*p == 'x' || *p == 'X')
		{
		  p++;
		  while (isxdigit ((unsigned char) *p))
		    p++;
		}
	      else
		p++;
	    }
	  else
	    p++;
	  n++;
	}
    }
  stringer (8 + append_zero);
  *cuda_pc_slot () += n + (append_zero ? 1 : 0);
}

static void
cuda_strip_comments (char *s)
{
  char *r = s, *w = s;

  while (*r != '\0')
    {
      if (r[0] == '/' && r[1] == '/')
	break;
      if (r[0] == '/' && r[1] == '*')
	{
	  r += 2;
	  while (*r != '\0' && !(r[0] == '*' && r[1] == '/'))
	    r++;
	  if (*r != '\0')
	    r += 2;
	  continue;
	}
      *w++ = *r++;
    }
  *w = '\0';
}

static void
cuda_dump_parsed (const struct cuda_insn_request *req)
{
  unsigned int i;

  printf ("cuda: mnemonic=%s mach=%u guard=%u neg=%u uniform=%u nops=%u"
	  " pc=%llu\n", req->mnemonic, req->mach, req->guard,
	  req->guard_neg, req->guard_uniform, req->nops,
	  (unsigned long long) req->pc);
  for (i = 0; i < req->nops; i++)
    {
      const struct cuda_operand *op = &req->ops[i];
      printf ("cuda: op%u kind=%s reg=%u ureg=%u bank=%d width=%u flags=0x%x"
	      " imm=%lld fimm=%.17g name=%s\n",
	      i, cuda_kind_name (op->kind), op->reg, op->ureg,
	      op->bank == ~0U ? -1 : (int) op->bank, op->width, op->flags,
	      op->imm, op->fimm, op->name != NULL ? op->name : "-");
    }
  fflush (stdout);
}

/* True when MNEMONIC (possibly carrying dotted modifier suffixes) names an
   instruction whose branch target may be a symbol.  Mirrors the branch set
   the SASS decoder recognises.  */

static bool
cuda_mnemonic_is_branch (const char *mnemonic)
{
  static const char *const names[] =
    { "bra", "brx", "brxu", "jmp", "jmx", "jmxu", "call", "callabs" };
  unsigned int i;

  if (mnemonic == NULL)
    return false;
  for (i = 0; i < sizeof (names) / sizeof (names[0]); i++)
    {
      size_t n = strlen (names[i]);

      if (strncasecmp (mnemonic, names[i], n) == 0
	  && (mnemonic[n] == '\0' || mnemonic[n] == '.'))
	return true;
    }
  return false;
}

static bool
cuda_is_cuda_reloc (bfd_reloc_code_real_type type)
{
  switch (type)
    {
    case BFD_RELOC_CUDA_32:
    case BFD_RELOC_CUDA_64:
    case BFD_RELOC_CUDA_32_PCREL:
    case BFD_RELOC_CUDA_ABS24_40:
    case BFD_RELOC_CUDA_ABS47_34:
    case BFD_RELOC_CUDA_ABS55_16_34:
    case BFD_RELOC_CUDA_FUNC_DESC_32:
    case BFD_RELOC_CUDA_FUNC_DESC_64:
    case BFD_RELOC_CUDA_CALL:
    case BFD_RELOC_CUDA_PCREL_IMM24_26:
    case BFD_RELOC_CUDA_PCREL_IMM24_23:
    case BFD_RELOC_CUDA_ABS24_26:
    case BFD_RELOC_CUDA_ABS24_23:
    case BFD_RELOC_CUDA_32_LO:
    case BFD_RELOC_CUDA_32_HI:
      return true;
    default:
      return false;
    }
}

/* ------------------------------------------------------------------ */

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
  char *line;
  char *p;
  struct cuda_insn_request req;
  char *orig_mnemonic = NULL;
  unsigned int i;

  /* One spare byte: the mnemonic split below shifts a bracketed operand
     one byte to the right to make room for a terminator, and xstrdup
     allocates exactly strlen + 1.  Without the spare byte that shift
     writes past the end of the buffer.  */
  {
    size_t len = strlen (str);
    line = (char *) xmalloc (len + 2);
    memcpy (line, str, len + 1);
  }
  cuda_strip_comments (line);
  p = cuda_trim (line);
  cuda_stmt_start = line;
  if (*p == '\0')
    {
      free (line);
      return;
    }

  memset (&req, 0, sizeof (req));
  req.control = cuda_control_value;
  req.has_control = cuda_control_set;
  req.has_bra32 = cuda_bra32_set;
  req.bra32 = cuda_bra32;
  req.pc = cuda_current_pc ();
  if (!cuda_parse_guard (&p, &req))
    {
      free (line);
      return;
    }
  while (isblank ((unsigned char) *p))
    p++;
  if (*p == '\0' || *p == ';')
    {
      free (line);
      return;
    }

  req.mnemonic = p;
  while (*p != '\0' && !isspace ((unsigned char) *p)
	 && *p != ';' && *p != ',' && *p != '[')
    p++;
  if (*p == '[')
    {
      /* The mnemonic runs straight into a bracketed operand (NVIDIA prints
	 "ST.STRONG.SYS [R17+0xa8]").  Make room for the terminator by
	 shifting the operand one byte to the right; the line buffer is a
	 private copy, so this is safe.  */
      memmove (p + 1, p, strlen (p) + 1);
      *p = '\0';
      p++;
    }
  else if (*p != '\0')
    *p++ = '\0';
  orig_mnemonic = xstrdup (req.mnemonic);
  /* Gas folds mnemonics to lower case in most contexts, but not after a
     guard.  Canonicalise here so the encoder sees one spelling; keep the
     original for diagnostics.  */
  {
    char *q;
    for (q = (char *) req.mnemonic; *q != '\0'; q++)
      *q = tolower ((unsigned char) *q);
  }
  req.mach = cuda_mach;
  /* RET prints its register and immediate separated by a space rather
     than a comma (`RET R12 0x20`).  Normalise that form.  */
  if (strncmp (req.mnemonic, "ret", 3) == 0)
    {
      char *q;
      int depth = 0;
      for (q = p; *q != '\0' && *q != ';'; q++)
	{
	  if (*q == '[')
	    depth++;
	  else if (*q == ']')
	    depth--;
	  else if (depth == 0 && isspace ((unsigned char) *q))
	    *q = ',';
	}
    }
  /* BRX/BRXU print their signed byte displacement after the register,
     separated by whitespace rather than a comma (`BRX R6 -0x1610';
     opcodes/cuda-dis.c).  Gas's input scrubber drops the blank in front
     of a `-', so the register may run straight into the sign.  Normalise
     either spelling to a comma; the line buffer has a spare byte for the
     inserted one (no bracket shift happens for BRX).  */
  if (strcmp (req.mnemonic, "brx") == 0 || strcmp (req.mnemonic, "brxu") == 0)
    {
      char *q = p;

      while (isblank ((unsigned char) *q))
	q++;
      while (isalnum ((unsigned char) *q) || *q == '_' || *q == '.')
	q++;
      if (isblank ((unsigned char) *q))
	{
	  char *r = q;

	  while (isblank ((unsigned char) *r))
	    r++;
	  if (*r != '\0' && *r != ';' && *r != ',')
	    *q = ',';
	}
      else if (*q == '-' && q[1] != '\0')
	{
	  memmove (q + 1, q, strlen (q) + 1);
	  *q = ',';
	}
    }
  if (req.mnemonic[0] == '\0')
    {
      as_bad (_("missing instruction mnemonic"));
      free (orig_mnemonic);
      free (line);
      return;
    }

  /* Split operands at top-level commas.  */
  while (1)
    {
      char *start;
      int depth = 0;

      while (isblank ((unsigned char) *p))
	p++;
      if (*p == '\0' || *p == ';')
	break;
      start = p;
      while (*p != '\0')
	{
	  if (*p == '[' || *p == '{')
	    depth++;
	  else if (*p == ']' || *p == '}')
	    depth--;
	  else if (*p == ',' && depth == 0)
	    break;
	  else if (*p == ';' && depth == 0)
	    break;
	  p++;
	}
      if (depth != 0)
	{
	  as_bad (_("unbalanced brackets in operand list at column %ld"),
		  (long) (start - cuda_stmt_start) + 1);
	  goto fail;
	}
      if (*p == ',')
	{
	  char *q;
	  *p++ = '\0';
	  q = p;
	  while (isblank ((unsigned char) *q))
	    q++;
	  if (*q == '\0' || *q == ';')
	    {
	      cuda_op_error (q, _("trailing comma in operand list"));
	      goto fail;
	    }
	}
      else
	{
	  char *end = p;
	  while (*p != '\0' && *p != ';')
	    p++;
	  if (*p == ';')
	    *p = '\0';
	  (void) end;
	}
      start = cuda_trim (start);
      if (*start == '\0')
	{
	  cuda_op_error (start, _("empty operand"));
	  goto fail;
	}
      if (req.nops >= CUDA_MAX_OPERANDS)
	{
	  as_bad (_("too many operands (maximum %u) at column %ld"),
		  CUDA_MAX_OPERANDS,
		  (long) (start - cuda_stmt_start) + 1);
	  goto fail;
	}
      if (!cuda_parse_operand (start, &req.ops[req.nops]))
	goto fail;
      req.nops++;
    }

  if (cuda_dump_operands)
    {
      cuda_dump_parsed (&req);
      goto done;
    }

  /* Neither `.control 0x...' nor `.control none' has been given: emit
     zero bits but say so once, so the difference from ptxas is never
     silent.  The Maxwell and Pascal targets have no control field in the
     instruction word (the scheduling word is a separate word of the
     group, printed as data), so there is nothing to warn about there.  */
  if (!cuda_control_set && !cuda_control_none && !cuda_control_warned
      && !(req.mach >= 50 && req.mach <= 62))
    {
      cuda_control_warned = true;
      as_warn (_("no `.control' word for `%s': emitting zero control bits, "
		 "which no ptxas instruction uses.  Add `.control 0x...' "
		 "from a disassembly, or `.control none' to silence this"),
	       req.mnemonic);
    }

  /* A uniform predicate guard is the same field as a predicate one.  The
     Blackwell encoder fills it; the other encoders do not model it.  */
  if (req.guard_uniform
      && !(req.mach >= 100 && req.mach <= 121))
    {
      as_bad (_("uniform predicate guards are not supported by the SASS "
		"encoder yet"));
      goto fail;
    }
  /* "R2P PR, Ra[, mask]": PR, the whole predicate register file, is the
     implicit destination; nvdisasm omits the mask when it is 0xff
     ("R2P PR, R2" is 0x000000ff02007804, "R2P PR, R3, 0xf" is
     0x0000000f03007804).  The encoding rows take Ra and the mask.  */
  if (req.mach >= 70 && strcasecmp (req.mnemonic, "r2p") == 0
      && req.nops >= 2 && req.nops <= 3
      && req.ops[0].kind == CUDA_OP_SYMBOL
      && strcmp (req.ops[0].name, "PR") == 0
      && req.ops[0].flags == 0)
    {
      memmove (&req.ops[0], &req.ops[1], (req.nops - 1) * sizeof (req.ops[0]));
      req.nops--;
      if (req.nops == 1)
	{
	  memset (&req.ops[1], 0, sizeof (req.ops[1]));
	  req.ops[1].kind = CUDA_OP_IMM;
	  req.ops[1].imm = 0xff;
	  req.ops[1].flags = CUDA_OPF_HEX;
	  req.ops[1].column = req.ops[0].column;
	  req.ops[1].bank = ~0U;
	  req.nops = 2;
	}
    }
  /* "P2R Rd, PR, Ra, mask": PR, the predicate register file, is the
     implicit source (nvdisasm prints it); the rows take Rd, Ra, mask.  */
  if (req.mach >= 70 && strcasecmp (req.mnemonic, "p2r") == 0
      && req.nops == 4
      && req.ops[1].kind == CUDA_OP_SYMBOL
      && strcmp (req.ops[1].name, "PR") == 0
      && req.ops[1].flags == 0)
    {
      memmove (&req.ops[1], &req.ops[2], 2 * sizeof (req.ops[0]));
      req.nops = 3;
    }
  /* VOTE leaves out a destination register that is RZ: "VOTE.ANY P0,
     P3" (opcodes/cuda-dis.c, sm_70..sm_88).  The rows take Rd first.  */
  if (req.mach >= 70 && req.mach <= 90
      && strncasecmp (req.mnemonic, "vote.", 5) == 0
      && req.nops == 2 && req.nops < CUDA_MAX_OPERANDS
      && req.ops[0].kind == CUDA_OP_PRED)
    {
      memmove (&req.ops[1], &req.ops[0], req.nops * sizeof (req.ops[0]));
      memset (&req.ops[0], 0, sizeof (req.ops[0]));
      req.ops[0].kind = CUDA_OP_GPR;
      req.ops[0].reg = 255;
      req.ops[0].bank = ~0U;
      req.ops[0].column = req.ops[1].column;
      req.nops++;
    }
  /* "UR2UP UPR, URa, mask" and "UP2UR URd, UPR, URa, mask": UPR, the
     uniform predicate register file, is the implicit operand the printer
     spells (opcodes/cuda-dis.c, sm_75..sm_88); the rows take the uniform
     registers and the mask.  */
  if (req.mach >= 75 && req.mach <= 90)
    {
      /* The mask of UR2UP defaults to 0xff, which the printer leaves
	 out: "UR2UP UPR, UR7" (sm_90).  */
      if (strcasecmp (req.mnemonic, "ur2up") == 0 && req.nops == 2
	  && req.ops[1].kind == CUDA_OP_UGPR)
	{
	  memset (&req.ops[2], 0, sizeof (req.ops[2]));
	  req.ops[2].kind = CUDA_OP_IMM;
	  req.ops[2].imm = 0xff;
	  req.ops[2].flags = CUDA_OPF_HEX;
	  req.ops[2].column = req.ops[1].column;
	  req.ops[2].bank = ~0U;
	  req.nops = 3;
	}
      int at = (strcasecmp (req.mnemonic, "ur2up") == 0 && req.nops == 3) ? 0
	       : (strcasecmp (req.mnemonic, "up2ur") == 0 && req.nops == 4) ? 1
	       : -1;

      if (at >= 0
	  && req.ops[at].kind == CUDA_OP_SYMBOL
	  && strcmp (req.ops[at].name, "UPR") == 0
	  && req.ops[at].flags == 0)
	{
	  memmove (&req.ops[at], &req.ops[at + 1],
		   (req.nops - at - 1) * sizeof (req.ops[0]));
	  req.nops--;
	}
    }
  /* "BMOV.64 ATEXIT_PC, <src>" and "RPCMOV.64 Rpc, <src>": the 64-bit
     moves to the convergence unit and to the return PC have a fixed
     destination that no field of the encoding names (the header's
     BMOV_DST64_* and RPCMOV_DSTPC64_* rows carry the source only), and
     NVIDIA prints that destination on every such word (opcodes/cuda-dis.c
     prints "ATEXIT_PC" and "Rpc").  The operand is not a choice, so it
     is dropped: the row that encodes the source is the row the printed
     form names, and a source that spells another destination is refused
     by the encoder because its operand list does not fit any row.  */
  if (req.nops >= 1 && req.ops[0].kind == CUDA_OP_SYMBOL
      && req.ops[0].flags == 0
      && ((strcmp (req.mnemonic, "bmov.64") == 0
	   && strcmp (req.ops[0].name, "ATEXIT_PC") == 0)
	  || (strcmp (req.mnemonic, "rpcmov.64") == 0
	      && strcmp (req.ops[0].name, "Rpc") == 0)))
    {
      memmove (&req.ops[0], &req.ops[1],
	       (req.nops - 1) * sizeof (req.ops[0]));
      req.nops--;
    }
  for (i = 0; i < req.nops; i++)
    {
      /* A symbolic branch target is encoded as a CUDA relocation.  On the
	 Maxwell and Pascal targets a symbol that names a special register
	 is one too; the gm10x encoder resolves it.  Every other symbolic
	 operand still has no encoding.  The group selector of a
	 WARPGROUPSET.SB is the one exception: it names no field of the
	 encoding (the Hopper word holds it in its fixed bits), so the
	 encoder, not the parser, decides whether it can be encoded.  */
      if (req.ops[i].kind == CUDA_OP_SYMBOL
	  && !cuda_mnemonic_is_branch (req.mnemonic)
	  && !(req.mach >= 50 && req.mach <= 62)
	  && !(req.mach == 90
	       && strcmp (req.mnemonic, "warpgroupset.sb") == 0
	       && strcmp (req.ops[i].name, "gsb0") == 0))
	{
	  as_bad (_("symbolic operand `%s' is not supported by the SASS "
		    "encoder yet at column %u"), req.ops[i].name,
		  req.ops[i].column);
	  goto fail;
	}
      /* A complemented predicate is the negated form LOP3.LUT prints as
	 its last operand; the encoder has a field for it (bit 90) and
	 refuses the instruction if the row cannot express it.  A negated
	 source ("-Rn") is a bit of the source's field: the encoder fills
	 it when the row has that bit, and refuses the instruction when it
	 does not.  Every other unary modifier is still not modelled.  */
      if ((req.ops[i].flags & (CUDA_OPF_NEGATE | CUDA_OPF_COMPLEMENT
			       | CUDA_OPF_ABSOLUTE)) != 0
	  && !((req.ops[i].kind == CUDA_OP_PRED
		 || req.ops[i].kind == CUDA_OP_UPRED)
	       && (req.ops[i].flags & CUDA_OPF_COMPLEMENT) != 0
	       && (req.ops[i].flags & (CUDA_OPF_NEGATE | CUDA_OPF_ABSOLUTE))
		  == 0)
	  && (req.ops[i].flags & (CUDA_OPF_COMPLEMENT | CUDA_OPF_ABSOLUTE))
	     == 0)
	{
	  /* A negated source: the encoder decides.  */
	}
      else if ((req.ops[i].kind == CUDA_OP_GPR
		|| req.ops[i].kind == CUDA_OP_UGPR
		|| req.ops[i].kind == CUDA_OP_CBANK)
	       && ((req.ops[i].flags & (CUDA_OPF_NEGATE | CUDA_OPF_COMPLEMENT
					| CUDA_OPF_ABSOLUTE))
		   == CUDA_OPF_COMPLEMENT
		   || (req.ops[i].kind == CUDA_OP_CBANK
		       && (req.ops[i].flags & (CUDA_OPF_NEGATE
					       | CUDA_OPF_COMPLEMENT
					       | CUDA_OPF_ABSOLUTE))
			  == CUDA_OPF_NEGATE)))
	{
	  /* "~Rn": the inverted source of an extended-precision add
	     (IADD3.X, IMAD.X); the encoder decides.  */
	}
      else if ((req.ops[i].flags & (CUDA_OPF_NEGATE | CUDA_OPF_COMPLEMENT
				    | CUDA_OPF_ABSOLUTE)) != 0
	       && !((req.ops[i].kind == CUDA_OP_PRED
		 || req.ops[i].kind == CUDA_OP_UPRED)
		    && (req.ops[i].flags & CUDA_OPF_COMPLEMENT) != 0
		    && (req.ops[i].flags & (CUDA_OPF_NEGATE | CUDA_OPF_ABSOLUTE))
		       == 0))
	{
	  as_bad (_("unary modifier on operand %u is not supported by the "
		    "SASS encoder yet"), i + 1);
	  goto fail;
	}
      /* `.reuse' is a bit of the Volta+ control word; only the sm_70 ..
	 sm_90 encoder (cuda-enc.c) knows where it goes.  The Blackwell
	 encoder knows it too: the reuse bit is a field of the row
	 (cuda-enc-blackwell.c).  Refuse it on the other encoders rather
	 than drop it.  */
      if ((req.ops[i].flags & CUDA_OPF_REUSE) != 0
	  && !(req.mach >= 70 && req.mach <= 90)
	  && !(req.mach >= 100 && req.mach <= 121))
	{
	  as_bad (_("`.reuse' on operand %u is not supported by the SASS "
		    "encoder for sm_%u"), i + 1, req.mach);
	  goto fail;
	}
    }

  {
    struct cuda_encode_result res;
    const char *err = NULL;
    char *out;

    memset (&res, 0, sizeof (res));
    if (!cuda_encode_insn_arch (&req, &res, &err))
      {
	as_bad ("%s", err != NULL ? err : _("cannot encode instruction"));
	goto fail;
      }
    if (res.len == 0 || res.len > sizeof (res.bytes))
      {
	as_bad (_("encoder returned an invalid instruction length"));
	goto fail;
      }
    if (res.nrelocs > sizeof (res.relocs) / sizeof (res.relocs[0]))
      {
	as_bad (_("encoder requested too many relocations (%u)"),
		res.nrelocs);
	goto fail;
      }
    out = frag_more (res.len);
    memcpy (out, res.bytes, res.len);
    *cuda_pc_slot () += res.len;
    cuda_note_directive (".text (instruction)");
    for (i = 0; i < res.nrelocs; i++)
      {
	const struct cuda_reloc_request *r = &res.relocs[i];
	symbolS *sym;

	if (r->op_index >= req.nops
	    || req.ops[r->op_index].kind != CUDA_OP_SYMBOL
	    || req.ops[r->op_index].name == NULL)
	  {
	    as_bad (_("encoder requested a relocation for a non-symbol operand"));
	    goto fail;
	  }
	{
	  unsigned int size = r->size != 0 ? r->size : 4;

	  if (size > res.len || r->offset > res.len - size)
	    {
	      as_bad (_("encoder requested a relocation outside the instruction"));
	      goto fail;
	    }
	}
	sym = symbol_find_or_make ((char *) req.ops[r->op_index].name);
	fix_new (frag_now, out - frag_now->fr_literal + r->offset,
		 r->size != 0 ? r->size : 4, sym, r->addend,
		 r->pcrel != 0, r->type);
      }
  }

 done:
  for (i = 0; i < req.nops; i++)
    if (req.ops[i].name != NULL)
      free ((char *) req.ops[i].name);
  free (orig_mnemonic);
  free (line);
  return;

 fail:
  for (i = 0; i < req.nops; i++)
    if (req.ops[i].name != NULL)
      free ((char *) req.ops[i].name);
  free (orig_mnemonic);
  free (line);
}

/* Round a section size up to its alignment.  */

valueT
md_section_align (segT segment, valueT size)
{
  int align = bfd_section_alignment (segment);

  return (size + ((valueT) 1 << align) - 1) & ~(((valueT) 1 << align) - 1);
}

/* Apply a fixup whose symbol is already resolved.  CUDA relocations are
   always kept for the device linker/loader; ordinary data fixups are
   resolved here.  */

/* Set WIDTH bits of VALUE at bit POS inside the 16-byte instruction at
   P.  Bit 0 is the least significant bit of the first byte.  */

static void
cuda_set_bits (unsigned char *p, unsigned int pos, unsigned int width,
	       unsigned long long value)
{
  unsigned int i;

  for (i = 0; i < width; i++)
    {
      unsigned int b = pos + i;
      unsigned char bit = (unsigned char) (1u << (b & 7));

      if ((value >> i) & 1)
	p[b / 8] |= bit;
      else
	p[b / 8] &= (unsigned char) ~bit;
    }
}

/* Resolve a branch whose target is known at assembly time: write the
   displacement into the instruction and drop the relocation, exactly as
   ptxas does for a same-section branch.

   Pre-Hopper: 24-bit signed count at bit 34, unit 4.
   Hopper+: 56-bit signed count split as 8 bits at 16..23 and 48 bits at
   34..81, unit 4 (see spec-sass-2.md §10).  */

static bool
cuda_resolve_branch_fix (fixS *fixP, valueT val)
{
  unsigned char *p = (unsigned char *) fixP->fx_frag->fr_literal
		     + fixP->fx_where;
  bfd_vma pc = fixP->fx_frag->fr_address + fixP->fx_where;
  long long delta = (long long) val - (long long) (pc + 0x10);
  long long v;

  if (delta % 4 != 0)
    {
      as_bad_where (fixP->fx_file, fixP->fx_line,
		    _("branch target is not 4-byte aligned"));
      return false;
    }
  v = delta / 4;

  if (cuda_mach >= 90)
    {
      if (v < -(1LL << 55) || v >= (1LL << 55))
	{
	  as_bad_where (fixP->fx_file, fixP->fx_line,
			_("branch displacement out of range for sm_%u"),
			cuda_mach);
	  return false;
	}
      cuda_set_bits (p, 16, 8, (unsigned long long) v & 0xff);
      cuda_set_bits (p, 34, 48, ((unsigned long long) v >> 8) & 0xffffffffffffULL);
    }
  else
    {
      if (v < -(1LL << 23) || v >= (1LL << 23))
	{
	  as_bad_where (fixP->fx_file, fixP->fx_line,
			_("branch displacement out of range for sm_%u"),
			cuda_mach);
	  return false;
	}
      cuda_set_bits (p, 34, 24, (unsigned long long) v & 0xffffff);
    }
  return true;
}

void
md_apply_fix (fixS *fixP, valueT *valP, segT seg)
{
  char *where;
  valueT val = *valP;

  if (cuda_is_cuda_reloc (fixP->fx_r_type))
    {
      /* A branch whose target is defined in this very section is resolved
	 here: a REL relocation cannot carry the target offset, so emitting
	 one would send the branch to the section start.  Cross-section
	 targets (the normal cross-function case) keep the relocation.  */
      if (fixP->fx_addsy != NULL && S_IS_DEFINED (fixP->fx_addsy)
	  && S_GET_SEGMENT (fixP->fx_addsy) == seg
	  && cuda_resolve_branch_fix (fixP, val))
	{
	  fixP->fx_done = 1;
	  return;
	}
      fixP->fx_done = 0;
      return;
    }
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
  OPTION_32,
  OPTION_DUMP_OPERANDS
};

const char md_shortopts[] = "m:";

const struct option md_longopts[] =
{
  { "64", no_argument, NULL, OPTION_64 },
  { "32", no_argument, NULL, OPTION_32 },
  { "dump-operands", no_argument, NULL, OPTION_DUMP_OPERANDS },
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
    case OPTION_DUMP_OPERANDS:
      cuda_dump_operands = true;
      return 1;
    default:
      return 0;
    }
}

/* Generic expression fallbacks required by gas.  SASS operands are
   parsed by this front-end, not by gas' expression parser.  */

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
  --64 | --32                 select the cubin ELF class\n\
  --dump-operands             print the parsed operand request and emit nothing\n"));
}

const pseudo_typeS md_pseudo_table[] =
{
  { "target", cuda_directive_target, 0 },
  { "control", cuda_directive_control, 0 },
  { "bra32", cuda_directive_bra32, 0 },
  { "zero", cuda_directive_zero, 0 },
  { "space", cuda_directive_zero, 0 },
  { "skip", cuda_directive_zero, 0 },
  { "org", cuda_directive_org, 0 },
  { "align", cuda_directive_align, 0 },
  { "p2align", cuda_directive_align, 0 },
  { "balign", cuda_directive_balign, 0 },
  { "fill", cuda_directive_fill, 0 },
  { "byte", cuda_directive_cons, 1 },
  { "short", cuda_directive_cons, 2 },
  { "hword", cuda_directive_cons, 2 },
  { "2byte", cuda_directive_cons, 2 },
  { "word", cuda_directive_cons, 4 },
  { "4byte", cuda_directive_cons, 4 },
  { "long", cuda_directive_cons, 4 },
  { "8byte", cuda_directive_cons, 8 },
  { "quad", cuda_directive_cons, 8 },
  { "float", cuda_directive_float, 'f' },
  { "single", cuda_directive_float, 'f' },
  { "double", cuda_directive_float, 'd' },
  { "ds", cuda_directive_ds, 0 },
  { "dcb", cuda_directive_dcb, 0 },
  { "ascii", cuda_directive_string, 0 },
  { "asciz", cuda_directive_string, 1 },
  { "string", cuda_directive_string, 1 },
  { NULL, NULL, 0 }
};

/* gas links only the target's own object (config/tc-cuda.o), so the
   encoder is included here rather than linked as a second object.  It is
   compiled exactly once: config/cuda-enc.c includes the generated tables
   in cuda-enc-volta.c textually, and neither file appears in
   TARGET_CPU_CFILES (they are distributed through TARGET_EXTRA_FILES).
   Compiling them separately would duplicate the strong table symbols and
   link only by accident of archive-member selection.
   cuda-meta.c is not wired into the assembler yet; it is distributed but
   not built (see its header comment).  */
#include "cuda-enc.c"

/* The encoders for the architectures that do not share the Volta+ layout:
   gm10x (Maxwell/Pascal) and Blackwell.  They are included here for the
   same reason as cuda-enc.c: gas links only the target's own object, so
   the encoder is part of it.  */
#include "cuda-enc-arch.c"
#include "cuda-enc-gm10x.c"
#include "cuda-enc-blackwell.c"
