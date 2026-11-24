/* NVIDIA CUDA (cubin) ELF support for BFD.
   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of BFD, the Binary File Descriptor library.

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

#ifndef _ELF_NVIDIA_H
#define _ELF_NVIDIA_H

#include "elf/reloc-macros.h"

/* A cubin is an ELF relocatable or executable object using
   EM_CUDA (190), ELFOSABI_CUDA (51) and little-endian data.
   The on-disk layout is described here; sections whose format is
   CUDA-specific use the processor-specific section type range.

   Objects produced by CUDA 12.9 and later use OS/ABI value 0x41 (65)
   with EI_ABIVERSION 8, and move the SASS SM number from e_flags bits
   0..7 to bits 8..15 (see EF_CUDA_SASS_MACH_V2).  */

#define ELFOSABI_CUDA_ABI8	0x41 /* CUDA ABI 8 (CUDA 12.9+).  */

/* Processor-specific section types.  */
#define SHT_CUDA_INFO		0x70000000 /* .nv.info[.<entry>] */
#define SHT_CUDA_CALLGRAPH	0x70000001 /* .nv.callgraph */
#define SHT_CUDA_PROTOTYPE	0x70000002 /* .nv.prototype */
#define SHT_CUDA_RESOLVED_RELA	0x70000003 /* .nv.resolvedrela.<target> */
#define SHT_CUDA_METADATA	0x70000004 /* .nv.metadata[.<entry>] */
#define SHT_CUDA_PGO_INFO	0x70000005 /* .nv.pgoinfo.<target> */
/* Used for .nv.constant<bank>[.<entry>] by recent toolchains; most
   cubins still mark their constant sections SHT_PROGBITS.  */
#define SHT_CUDA_CONSTANT	0x70000006

/* Always the section named .nv.rel.action: a per-toolkit relocation
   action template, added by nvlink and not rewritten by it.  Each record
   is { u16 kind, u8 src_start, u8 num_bits, u16 dst_start, u16 reserved };
   tools display the section as opaque data.  */
#define SHT_CUDA_RELOCINFO	0x7000000b

/* Processor-specific program header types.  */
#define PT_CUDA_LOAD_ENTRY	0x60000000 /* Per-entry loadable segment;
					      entry symbol index is
					      p_flags >> 8.  */

/* e_flags.  */
#define EF_CUDA_SASS_MACH	0x000000ff /* SASS SM version.  */
#define EF_CUDA_SASS_MACH_SHIFT	0
/* CUDA 12.9 (OSABI 0x41) places the SM number in bits 8..15.  */
#define EF_CUDA_SASS_MACH_V2	0x0000ff00
#define EF_CUDA_SASS_MACH_V2_SHIFT 8
#define EF_CUDA_VIRTUAL_MACH	0x00ff0000 /* Virtual (PTX) SM version.  */
#define EF_CUDA_VIRTUAL_MACH_SHIFT 16
#define EF_CUDA_TEXMODE_UNIFIED		0x00000100
#define EF_CUDA_TEXMODE_INDEPENDENT	0x00000200
#define EF_CUDA_64BIT_ADDRESS		0x00000400
/* Two historical texture workarounds; still set by some toolkits.  */
#define EF_CUDA_SW_1729687		0x00000800
#define EF_CUDA_SW_1729687_V2		0x00001000

/* Bits 20..26 of sh_flags hold the barrier count of a .text section.  */
#define SHF_CUDA_BARRIERS	0x07f00000
#define SHF_CUDA_BARRIERS_SHIFT	20

/* Values of EI_ABIVERSION.  */
#define ELFOSABIV_CUDA_CTAID16		0
#define ELFOSABIV_CUDA_CTAID32		1
#define ELFOSABIV_CUDA_DWARF_RELOC	2
#define ELFOSABIV_CUDA_FERMI		3
#define ELFOSABIV_CUDA_SYSCALL		4
#define ELFOSABIV_CUDA_FERMI_KEPLER	5
#define ELFOSABIV_CUDA_R16		6
#define ELFOSABIV_CUDA_LATEST		7

/* Symbol types.  */
#define STT_CUDA_TEXTURE	10
#define STT_CUDA_SAMPLER	11
#define STT_CUDA_SURFACE	12
#define STT_CUDA_OBJECT		13

/* st_other bits and fields.  */
#define STO_CUDA_MANAGED	0x04
#define STO_CUDA_OBSCURED	0x08
#define STO_CUDA_ENTRY		0x10 /* The symbol is a kernel entry.  */
#define STO_CUDA_MEMSPACE	0xe0 /* Memory space of STT_CUDA_OBJECT.  */
#define STO_CUDA_MEM_GLOBAL	0x20
#define STO_CUDA_MEM_SHARED	0x40
#define STO_CUDA_MEM_LOCAL	0x60
#define STO_CUDA_MEM_CONSTANT	0x80

/* Relocations.  A cubin uses SHT_REL for .rel.<target> and SHT_RELA
   for .rela.<target>; both share the R_CUDA_* namespace.  */
START_RELOC_NUMBERS (elf_cuda_reloc_type)
  RELOC_NUMBER (R_CUDA_NONE,			0)
  RELOC_NUMBER (R_CUDA_32,			1)
  RELOC_NUMBER (R_CUDA_64,			2)
  RELOC_NUMBER (R_CUDA_G32,			3)
  RELOC_NUMBER (R_CUDA_G64,			4)
  RELOC_NUMBER (R_CUDA_ABS32_26,		5)
  RELOC_NUMBER (R_CUDA_TEX_HEADER_INDEX,	6)
  RELOC_NUMBER (R_CUDA_SAMP_HEADER_INDEX,	7)
  RELOC_NUMBER (R_CUDA_SURF_HW_DESC,		8)
  RELOC_NUMBER (R_CUDA_SURF_HW_SW_DESC,		9)
  RELOC_NUMBER (R_CUDA_ABS32_LO_26,		10)
  RELOC_NUMBER (R_CUDA_ABS32_HI_26,		11)
  RELOC_NUMBER (R_CUDA_ABS32_23,		12)
  RELOC_NUMBER (R_CUDA_ABS32_LO_23,		13)
  RELOC_NUMBER (R_CUDA_ABS32_HI_23,		14)
  RELOC_NUMBER (R_CUDA_ABS24_26,		15)
  RELOC_NUMBER (R_CUDA_ABS24_23,		16)
  RELOC_NUMBER (R_CUDA_ABS16_26,		17)
  RELOC_NUMBER (R_CUDA_ABS16_23,		18)
  RELOC_NUMBER (R_CUDA_TEX_SLOT,		19)
  RELOC_NUMBER (R_CUDA_SAMP_SLOT,		20)
  RELOC_NUMBER (R_CUDA_SURF_SLOT,		21)
  RELOC_NUMBER (R_CUDA_TEX_BINDLESSOFF13_32,	22)
  RELOC_NUMBER (R_CUDA_TEX_BINDLESSOFF13_47,	23)
  RELOC_NUMBER (R_CUDA_CONST_FIELD19_28,	24)
  RELOC_NUMBER (R_CUDA_CONST_FIELD19_23,	25)
  RELOC_NUMBER (R_CUDA_TEX_SLOT9_49,		26)
  RELOC_NUMBER (R_CUDA_6_31,			27)
  RELOC_NUMBER (R_CUDA_2_47,			28)
  RELOC_NUMBER (R_CUDA_TEX_BINDLESSOFF13_41,	29)
  RELOC_NUMBER (R_CUDA_TEX_BINDLESSOFF13_45,	30)
  RELOC_NUMBER (R_CUDA_FUNC_DESC32_23,		31)
  RELOC_NUMBER (R_CUDA_FUNC_DESC32_LO_23,	32)
  RELOC_NUMBER (R_CUDA_FUNC_DESC32_HI_23,	33)
  RELOC_NUMBER (R_CUDA_FUNC_DESC_32,		34)
  RELOC_NUMBER (R_CUDA_FUNC_DESC_64,		35)
  RELOC_NUMBER (R_CUDA_CONST_FIELD21_26,	36)
  RELOC_NUMBER (R_CUDA_QUERY_DESC21_37,		37)
  RELOC_NUMBER (R_CUDA_CONST_FIELD19_26,	38)
  RELOC_NUMBER (R_CUDA_CONST_FIELD21_23,	39)
  RELOC_NUMBER (R_CUDA_PCREL_IMM24_26,		40)
  RELOC_NUMBER (R_CUDA_PCREL_IMM24_23,		41)
  RELOC_NUMBER (R_CUDA_ABS32_20,		42)
  RELOC_NUMBER (R_CUDA_ABS32_LO_20,		43)
  RELOC_NUMBER (R_CUDA_ABS32_HI_20,		44)
  RELOC_NUMBER (R_CUDA_ABS24_20,		45)
  RELOC_NUMBER (R_CUDA_ABS16_20,		46)
  RELOC_NUMBER (R_CUDA_FUNC_DESC32_20,		47)
  RELOC_NUMBER (R_CUDA_FUNC_DESC32_LO_20,	48)
  RELOC_NUMBER (R_CUDA_FUNC_DESC32_HI_20,	49)
  RELOC_NUMBER (R_CUDA_CONST_FIELD19_20,	50)
  RELOC_NUMBER (R_CUDA_BINDLESSOFF13_36,	51)
  RELOC_NUMBER (R_CUDA_SURF_HEADER_INDEX,	52)
  RELOC_NUMBER (R_CUDA_INSTRUCTION64,		53)
  RELOC_NUMBER (R_CUDA_CONST_FIELD21_20,	54)
  RELOC_NUMBER (R_CUDA_ABS32_32,		55)
  RELOC_NUMBER (R_CUDA_ABS32_LO_32,		56)
  RELOC_NUMBER (R_CUDA_ABS32_HI_32,		57)
  RELOC_NUMBER (R_CUDA_ABS47_34,		58)
  RELOC_NUMBER (R_CUDA_ABS16_32,		59)
  RELOC_NUMBER (R_CUDA_ABS24_32,		60)
  RELOC_NUMBER (R_CUDA_FUNC_DESC32_32,		61)
  RELOC_NUMBER (R_CUDA_FUNC_DESC32_LO_32,	62)
  RELOC_NUMBER (R_CUDA_FUNC_DESC32_HI_32,	63)
  RELOC_NUMBER (R_CUDA_CONST_FIELD19_40,	64)
  RELOC_NUMBER (R_CUDA_BINDLESSOFF14_40,	65)
  RELOC_NUMBER (R_CUDA_CONST_FIELD21_38,	66)
  RELOC_NUMBER (R_CUDA_INSTRUCTION128,		67)
  RELOC_NUMBER (R_CUDA_YIELD_OPCODE9_0,		68)
  RELOC_NUMBER (R_CUDA_YIELD_CLEAR_PRED4_87,	69)
  RELOC_NUMBER (R_CUDA_32_LO,			70)
  RELOC_NUMBER (R_CUDA_32_HI,			71)
  RELOC_NUMBER (R_CUDA_UNUSED_CLEAR32,		72)
  RELOC_NUMBER (R_CUDA_UNUSED_CLEAR64,		73)
  RELOC_NUMBER (R_CUDA_ABS24_40,		74)
  /* A 55-bit absolute address of the symbol shifted right by two: the
     low 8 bits are placed in instruction bits 16..23 and the next 45
     bits in bits 34..78.  Used for CALL on sm_90 and later.  */
  RELOC_NUMBER (R_CUDA_ABS55_16_34,		75)
  RELOC_NUMBER (R_CUDA_8_0,			76)
  RELOC_NUMBER (R_CUDA_8_8,			77)
  RELOC_NUMBER (R_CUDA_8_16,			78)
  RELOC_NUMBER (R_CUDA_8_24,			79)
  RELOC_NUMBER (R_CUDA_8_32,			80)
  RELOC_NUMBER (R_CUDA_8_40,			81)
  RELOC_NUMBER (R_CUDA_8_48,			82)
  RELOC_NUMBER (R_CUDA_8_56,			83)
  RELOC_NUMBER (R_CUDA_G8_0,			84)
  RELOC_NUMBER (R_CUDA_G8_8,			85)
  RELOC_NUMBER (R_CUDA_G8_16,			86)
  RELOC_NUMBER (R_CUDA_G8_24,			87)
  RELOC_NUMBER (R_CUDA_G8_32,			88)
  RELOC_NUMBER (R_CUDA_G8_40,			89)
  RELOC_NUMBER (R_CUDA_G8_48,			90)
  RELOC_NUMBER (R_CUDA_G8_56,			91)
  RELOC_NUMBER (R_CUDA_FUNC_DESC_8_0,		92)
  RELOC_NUMBER (R_CUDA_FUNC_DESC_8_8,		93)
  RELOC_NUMBER (R_CUDA_FUNC_DESC_8_16,		94)
  RELOC_NUMBER (R_CUDA_FUNC_DESC_8_24,		95)
  RELOC_NUMBER (R_CUDA_FUNC_DESC_8_32,		96)
  RELOC_NUMBER (R_CUDA_FUNC_DESC_8_40,		97)
  RELOC_NUMBER (R_CUDA_FUNC_DESC_8_48,		98)
  RELOC_NUMBER (R_CUDA_FUNC_DESC_8_56,		99)
  RELOC_NUMBER (R_CUDA_ABS20_44,		100)
  RELOC_NUMBER (R_CUDA_SAMP_HEADER_INDEX_0,	101)
END_RELOC_NUMBERS (R_CUDA_max)

/* The special registers of the SASS ISA.  This table is the single source
   for both directions: the disassembler prints the NAME for a number, and
   the assembler turns a name back into the number that goes into the
   instruction.  Keep them in one place so the two cannot drift apart --
   a name that assembles to a different number than it disassembles from
   is a silent corruption.  */

struct cuda_sr_name
{
  unsigned int num;
  const char *name;
};

/* Numbers 40..68 other than the long-standing ones were read off pairs of
   (our number, nvdisasm name) over the sm_75..sm_88 corpus; each number met
   one name on every arch.  0x18 is not listed: nvdisasm calls it
   SR_MACHINE_ID_0 on sm_75 and SR_SW_SCRATCH on sm_80..sm_88.  */

static const struct cuda_sr_name cuda_sr_names[] =
{
  { 0, "SR_LANEID" },
  { 3, "SR_VIRTID" },
  { 32, "SR_TID" },
  { 33, "SR_TID.X" },
  { 34, "SR_TID.Y" },
  { 35, "SR_TID.Z" },
  { 37, "SR_CTAID.X" },
  { 38, "SR_CTAID.Y" },
  { 39, "SR_CTAID.Z" },
  { 40, "SR_NTID" },
  { 41, "SR_CirQueueIncrMinusOne" },
  { 42, "SR_NLATC" },
  { 44, "SR_SM_SPA_VERSION" },
  { 47, "SR_SWINHI" },
  { 48, "SR_SWINLO" },
  { 50, "SR_SMEMSZ" },
  { 53, "SR_LWINSZ" },
  { 54, "SR_LMEMLOSZ" },
  { 55, "SR_LMEMHIOFF" },
  { 56, "SR_EQMASK" },
  { 57, "SR_LTMASK" },
  { 61, "SR_REGALLOC" },
  { 64, "SR_GLOBALERRORSTATUS" },
  { 66, "SR_WARPERRORSTATUS" },
  { 67, "SR_VIRTUALSMID" },
  { 68, "SR_VIRTUALENGINEID" },
  { 84, "SR_ESR_PC" },
  { 133, "SR_TTU_TICKET_INFO" },
  { 136, "SR_CgaCtaId" },
};

/* The number of the zero special register: the disassembler prints it as
   SRZ, and the encoding gives it the all-ones register number.  */
#define CUDA_SR_ZERO 0xff

/* Special-register names that depend on the architecture, consulted
   before the shared table.  Read off nvdisasm over the corpus:
   number 0x18 is SR_MACHINE_ID_0 on sm_75 and SR_SW_SCRATCH on
   sm_80/86/87/88; number 133 (SR_TTU_TICKET_INFO in the shared table) is
   printed __HIR0X000 on sm_75 and sm_86 (sm_80/87/88 have no S2R of it;
   the range is extended over them).  */

struct cuda_sr_arch_name
{
  unsigned int num, mach_lo, mach_hi;
  const char *name;
};

static const struct cuda_sr_arch_name cuda_sr_arch_names[] =
{
  /* GV10X_SR_MACHINE_ID_0 is 24; sm_70/72 print that name too.  */
  { 0x18, 70, 75, "SR_MACHINE_ID_0" },
  { 0x18, 80, 90, "SR_SW_SCRATCH" },
  { 133, 75, 88, "__HIR0X000" },
  /* sm_90 only (samples/sm_90, nvdisasm 13.5: S2R of 0x86, 0x87, 0x89
     and 0x8b; no other corpus arch reads them).  */
  { 0x86, 90, 90, "SR_WARPGROUP_INFO" },
  { 0x87, 90, 90, "SR_WARPGROUPID" },
  { 0x89, 90, 90, "SR_GpcLocalCgaId" },
  { 0x8b, 90, 90, "SR_CTARegPoolSz" },
};

/* The convergence-barrier unit state of a BMOV.  The values are the
   header's KEYWORD_CBU_STATE_DIST_* (ga10x_sass.h, tu10x_sass.h): 0..15
   are the barriers B0..B15, CUDA_CBU_STATE_NAMED + I the named state I of
   this table.  NVIDIA spells a trailing _LO/_HI/_<digit> of a keyword with
   a dot ("ATEXIT_PC.HI", "THREAD_STATE_ENUM.4", "TRAP_RETURN_PC.LO") and
   keeps the others ("MEXITED", "OPT_STACK"), as nvdisasm prints them.
   Shared by the disassembler and the assembler.  */

#define CUDA_CBU_STATE_NAMED 16

static const char *const cuda_cbu_state_names[16] =
{
  "THREAD_STATE_ENUM.0", "THREAD_STATE_ENUM.1",
  "THREAD_STATE_ENUM.2", "THREAD_STATE_ENUM.3",
  "THREAD_STATE_ENUM.4", "TRAP_RETURN_PC.LO", "TRAP_RETURN_PC.HI",
  "TRAP_RETURN_MASK", "MEXITED", "MKILL", "MACTIVE", "MATEXIT",
  "OPT_STACK", "API_CALL_DEPTH", "ATEXIT_PC.LO", "ATEXIT_PC.HI"
};

#endif /* _ELF_NVIDIA_H */
