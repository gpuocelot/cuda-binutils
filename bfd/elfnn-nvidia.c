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

/* This file is compiled twice, as elf32-nvidia.c and elf64-nvidia.c,
   with the string NN replaced by the ELF class.  A cubin exists in both
   classes for every SM version: the ELF class only describes the width
   of addresses and section structures, not the device architecture.  */

#include "sysdep.h"
#include "bfd.h"
#include "libbfd.h"
#include "elf-bfd.h"
#include "elf/nvidia.h"

/* Relocations are never applied by this backend; a cubin is an input
   format for dumping.  The howto entries exist so that objdump -r and
   readelf -r can print relocation names and addends.  */

#define CUDA_HOWTO(name) \
  HOWTO (name, 0, 0, 0, false, 0, complain_overflow_dont, NULL, #name, \
	 false, 0, 0, false)

static reloc_howto_type cuda_elf_howto_table[] =
{
  CUDA_HOWTO (R_CUDA_NONE),
  CUDA_HOWTO (R_CUDA_32),
  CUDA_HOWTO (R_CUDA_64),
  CUDA_HOWTO (R_CUDA_G32),
  CUDA_HOWTO (R_CUDA_G64),
  CUDA_HOWTO (R_CUDA_ABS32_26),
  CUDA_HOWTO (R_CUDA_TEX_HEADER_INDEX),
  CUDA_HOWTO (R_CUDA_SAMP_HEADER_INDEX),
  CUDA_HOWTO (R_CUDA_SURF_HW_DESC),
  CUDA_HOWTO (R_CUDA_SURF_HW_SW_DESC),
  CUDA_HOWTO (R_CUDA_ABS32_LO_26),
  CUDA_HOWTO (R_CUDA_ABS32_HI_26),
  CUDA_HOWTO (R_CUDA_ABS32_23),
  CUDA_HOWTO (R_CUDA_ABS32_LO_23),
  CUDA_HOWTO (R_CUDA_ABS32_HI_23),
  CUDA_HOWTO (R_CUDA_ABS24_26),
  CUDA_HOWTO (R_CUDA_ABS24_23),
  CUDA_HOWTO (R_CUDA_ABS16_26),
  CUDA_HOWTO (R_CUDA_ABS16_23),
  CUDA_HOWTO (R_CUDA_TEX_SLOT),
  CUDA_HOWTO (R_CUDA_SAMP_SLOT),
  CUDA_HOWTO (R_CUDA_SURF_SLOT),
  CUDA_HOWTO (R_CUDA_TEX_BINDLESSOFF13_32),
  CUDA_HOWTO (R_CUDA_TEX_BINDLESSOFF13_47),
  CUDA_HOWTO (R_CUDA_CONST_FIELD19_28),
  CUDA_HOWTO (R_CUDA_CONST_FIELD19_23),
  CUDA_HOWTO (R_CUDA_TEX_SLOT9_49),
  CUDA_HOWTO (R_CUDA_6_31),
  CUDA_HOWTO (R_CUDA_2_47),
  CUDA_HOWTO (R_CUDA_TEX_BINDLESSOFF13_41),
  CUDA_HOWTO (R_CUDA_TEX_BINDLESSOFF13_45),
  CUDA_HOWTO (R_CUDA_FUNC_DESC32_23),
  CUDA_HOWTO (R_CUDA_FUNC_DESC32_LO_23),
  CUDA_HOWTO (R_CUDA_FUNC_DESC32_HI_23),
  CUDA_HOWTO (R_CUDA_FUNC_DESC_32),
  CUDA_HOWTO (R_CUDA_FUNC_DESC_64),
  CUDA_HOWTO (R_CUDA_CONST_FIELD21_26),
  CUDA_HOWTO (R_CUDA_QUERY_DESC21_37),
  CUDA_HOWTO (R_CUDA_CONST_FIELD19_26),
  CUDA_HOWTO (R_CUDA_CONST_FIELD21_23),
  CUDA_HOWTO (R_CUDA_PCREL_IMM24_26),
  CUDA_HOWTO (R_CUDA_PCREL_IMM24_23),
  CUDA_HOWTO (R_CUDA_ABS32_20),
  CUDA_HOWTO (R_CUDA_ABS32_LO_20),
  CUDA_HOWTO (R_CUDA_ABS32_HI_20),
  CUDA_HOWTO (R_CUDA_ABS24_20),
  CUDA_HOWTO (R_CUDA_ABS16_20),
  CUDA_HOWTO (R_CUDA_FUNC_DESC32_20),
  CUDA_HOWTO (R_CUDA_FUNC_DESC32_LO_20),
  CUDA_HOWTO (R_CUDA_FUNC_DESC32_HI_20),
  CUDA_HOWTO (R_CUDA_CONST_FIELD19_20),
  CUDA_HOWTO (R_CUDA_BINDLESSOFF13_36),
  CUDA_HOWTO (R_CUDA_SURF_HEADER_INDEX),
  CUDA_HOWTO (R_CUDA_INSTRUCTION64),
  CUDA_HOWTO (R_CUDA_CONST_FIELD21_20),
  CUDA_HOWTO (R_CUDA_ABS32_32),
  CUDA_HOWTO (R_CUDA_ABS32_LO_32),
  CUDA_HOWTO (R_CUDA_ABS32_HI_32),
  CUDA_HOWTO (R_CUDA_ABS47_34),
  CUDA_HOWTO (R_CUDA_ABS16_32),
  CUDA_HOWTO (R_CUDA_ABS24_32),
  CUDA_HOWTO (R_CUDA_FUNC_DESC32_32),
  CUDA_HOWTO (R_CUDA_FUNC_DESC32_LO_32),
  CUDA_HOWTO (R_CUDA_FUNC_DESC32_HI_32),
  CUDA_HOWTO (R_CUDA_CONST_FIELD19_40),
  CUDA_HOWTO (R_CUDA_BINDLESSOFF14_40),
  CUDA_HOWTO (R_CUDA_CONST_FIELD21_38),
  CUDA_HOWTO (R_CUDA_INSTRUCTION128),
  CUDA_HOWTO (R_CUDA_YIELD_OPCODE9_0),
  CUDA_HOWTO (R_CUDA_YIELD_CLEAR_PRED4_87),
  CUDA_HOWTO (R_CUDA_32_LO),
  CUDA_HOWTO (R_CUDA_32_HI),
  CUDA_HOWTO (R_CUDA_UNUSED_CLEAR32),
  CUDA_HOWTO (R_CUDA_UNUSED_CLEAR64),
  CUDA_HOWTO (R_CUDA_ABS24_40),
  CUDA_HOWTO (R_CUDA_ABS55_16_34),
  CUDA_HOWTO (R_CUDA_8_0),
  CUDA_HOWTO (R_CUDA_8_8),
  CUDA_HOWTO (R_CUDA_8_16),
  CUDA_HOWTO (R_CUDA_8_24),
  CUDA_HOWTO (R_CUDA_8_32),
  CUDA_HOWTO (R_CUDA_8_40),
  CUDA_HOWTO (R_CUDA_8_48),
  CUDA_HOWTO (R_CUDA_8_56),
  CUDA_HOWTO (R_CUDA_G8_0),
  CUDA_HOWTO (R_CUDA_G8_8),
  CUDA_HOWTO (R_CUDA_G8_16),
  CUDA_HOWTO (R_CUDA_G8_24),
  CUDA_HOWTO (R_CUDA_G8_32),
  CUDA_HOWTO (R_CUDA_G8_40),
  CUDA_HOWTO (R_CUDA_G8_48),
  CUDA_HOWTO (R_CUDA_G8_56),
  CUDA_HOWTO (R_CUDA_FUNC_DESC_8_0),
  CUDA_HOWTO (R_CUDA_FUNC_DESC_8_8),
  CUDA_HOWTO (R_CUDA_FUNC_DESC_8_16),
  CUDA_HOWTO (R_CUDA_FUNC_DESC_8_24),
  CUDA_HOWTO (R_CUDA_FUNC_DESC_8_32),
  CUDA_HOWTO (R_CUDA_FUNC_DESC_8_40),
  CUDA_HOWTO (R_CUDA_FUNC_DESC_8_48),
  CUDA_HOWTO (R_CUDA_FUNC_DESC_8_56),
  CUDA_HOWTO (R_CUDA_ABS20_44),
  CUDA_HOWTO (R_CUDA_SAMP_HEADER_INDEX_0),
};

static reloc_howto_type *
cuda_elf_howto_from_type (unsigned int r_type)
{
  if (r_type < sizeof (cuda_elf_howto_table) / sizeof (cuda_elf_howto_table[0]))
    return &cuda_elf_howto_table[r_type];
  return NULL;
}

static bool
elfNN_cuda_info_to_howto (bfd *abfd, arelent *cache_ptr,
			  Elf_Internal_Rela *dst)
{
  unsigned int r_type = ELFNN_R_TYPE (dst->r_info);

  cache_ptr->howto = cuda_elf_howto_from_type (r_type);
  if (cache_ptr->howto == NULL)
    {
      /* xgettext:c-format */
      _bfd_error_handler (_("%pB: unsupported relocation type %#x"),
			  abfd, r_type);
      return false;
    }
  return true;
}

static reloc_howto_type *
elfNN_cuda_reloc_type_lookup (bfd *abfd ATTRIBUTE_UNUSED,
			      bfd_reloc_code_real_type code)
{
  bfd_set_error (bfd_error_bad_value);
  return NULL;
}

static reloc_howto_type *
elfNN_cuda_reloc_name_lookup (bfd *abfd ATTRIBUTE_UNUSED,
			      const char *r_name)
{
  unsigned int i;

  for (i = 0; i < sizeof (cuda_elf_howto_table) / sizeof (cuda_elf_howto_table[0]); i++)
    if (strcmp (cuda_elf_howto_table[i].name, r_name) == 0)
      return &cuda_elf_howto_table[i];

  return NULL;
}

/* Set the BFD machine from the SASS SM version in e_flags.  Older
   objects may only record the virtual (PTX) architecture; fall back to
   it so that objdump -f still prints something meaningful.  */

static bool
elfNN_cuda_object_p (bfd *abfd)
{
  unsigned long mach = elf_elfheader (abfd)->e_flags & EF_CUDA_SASS_MACH;

  if (mach == 0)
    mach = ((elf_elfheader (abfd)->e_flags & EF_CUDA_VIRTUAL_MACH)
	    >> EF_CUDA_VIRTUAL_MACH_SHIFT);

  if (mach != 0)
    bfd_default_set_arch_mach (abfd, bfd_arch_cuda, mach);

  return true;
}

/* Add a short CUDA-specific block to objdump -p output.  */

static bool
elfNN_cuda_print_private_bfd_data (bfd *abfd, void *ptr)
{
  unsigned int flags;

  if (! _bfd_elf_print_private_bfd_data (abfd, ptr))
    return false;

  flags = elf_elfheader (abfd)->e_flags;
  fprintf ((FILE *) ptr, _("\nCUDA: SM %u, virtual SM %u, ABI %u\n"),
	   flags & EF_CUDA_SASS_MACH,
	   (flags & EF_CUDA_VIRTUAL_MACH) >> EF_CUDA_VIRTUAL_MACH_SHIFT,
	   elf_elfheader (abfd)->e_ident[EI_ABIVERSION]);

  return true;
}

#define TARGET_LITTLE_SYM	nvidia_elfNN_le_vec
#define TARGET_LITTLE_NAME	"elfNN-nvidia"

#define ELF_ARCH		bfd_arch_cuda
#define ELF_MACHINE_CODE	EM_CUDA

/* A cubin is the only ELF object that uses the CUDA OS/ABI, so match it
   exactly.  Without this the generic elfNN-little target would also
   pass bfd_check_format_matches and might win.  */
#define ELF_OSABI		ELFOSABI_CUDA
#define ELF_OSABI_EXACT		1

/* There is no real memory image; the value only has to be large enough
   for section alignment computations.  */
#define ELF_MAXPAGESIZE		0x1000

#define elf_info_to_howto	elfNN_cuda_info_to_howto
#define elf_info_to_howto_rel	elfNN_cuda_info_to_howto

#define elf_backend_object_p	elfNN_cuda_object_p

/* A cubin may contain both SHT_REL and SHT_RELA sections, even in the
   same file.  */
#define elf_backend_may_use_rel_p	1
#define elf_backend_may_use_rela_p	1
#define elf_backend_default_use_rela_p	1

#define elf_backend_can_gc_sections	0

#define bfd_elfNN_bfd_reloc_type_lookup elfNN_cuda_reloc_type_lookup
#define bfd_elfNN_bfd_reloc_name_lookup elfNN_cuda_reloc_name_lookup
#define bfd_elfNN_bfd_print_private_bfd_data elfNN_cuda_print_private_bfd_data

#include "elfNN-target.h"
