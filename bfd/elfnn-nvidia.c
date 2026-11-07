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
  unsigned int abi = elf_elfheader (abfd)->e_ident[EI_OSABI];
  unsigned int flags = elf_elfheader (abfd)->e_flags;
  unsigned long mach;

  /* Two OS/ABI values occur in the wild: 0x33 (CUDA ABI 7 and earlier)
     and 0x41 (ABI 8, CUDA 12.9+).  Reject other OS/ABI values so that a
     random EM_CUDA file is not claimed by this target.  */
  if (abi != ELFOSABI_CUDA && abi != ELFOSABI_CUDA_ABI8)
    return false;

  if (abi == ELFOSABI_CUDA_ABI8)
    mach = (flags & EF_CUDA_SASS_MACH_V2) >> EF_CUDA_SASS_MACH_V2_SHIFT;
  else
    mach = flags & EF_CUDA_SASS_MACH;

  if (mach == 0)
    mach = ((flags & EF_CUDA_VIRTUAL_MACH)
	    >> EF_CUDA_VIRTUAL_MACH_SHIFT);

  if (mach != 0)
    bfd_default_set_arch_mach (abfd, bfd_arch_cuda, mach);

  return true;
}

/* Some cubins place PT_PHDR outside every PT_LOAD segment.  The device
   loader maps sections, not segments, so accept that layout instead of
   rejecting the file (the generic check is meant for host executables
   where the kernel must map the program headers).  */

static bool
elfNN_cuda_allow_non_load_phdr (bfd *abfd ATTRIBUTE_UNUSED,
				const Elf_Internal_Phdr *phdrs
				ATTRIBUTE_UNUSED,
				unsigned int count ATTRIBUTE_UNUSED)
{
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

/* Writing a cubin.

   The generic ELF writer does not understand the CUDA-specific meaning
   of sh_link and sh_info, cannot emit both a SHT_REL and a SHT_RELA
   section for one section, and resets e_version to EV_CURRENT.  The
   hooks below restore those fields when a cubin is copied (objcopy) or
   otherwise rewritten.  Relocations are still never applied.

   The conventions restored here, measured over the cubin corpus:

     .text.<entry>            sh_link = .symtab
                              sh_info = regcount << 24 | entry symbol
     .nv.info.<entry>         sh_link = .symtab
                              sh_info = index of .text.<entry>
     .nv.shared.<entry>       sh_link = 0, sh_info = index of .text.<entry>
     .nv.constant<bank>.<e>   sh_link = 0, sh_info = index of .text.<entry>
     .nv.info                 sh_link = .symtab or 0, sh_info = 0
     .nv.callgraph            sh_link = .symtab, sh_info = 0
     .nv.prototype            sh_link = .symtab, sh_info = 0

   Note that sh_info of .nv.info.<entry> and of the constant and shared
   sections is a *section* index, while for .text.<entry> the low 24
   bits are a symbol index.  */

struct cuda_section_info
{
  /* sh_info of the input section.  For .text.<entry> this is
     regcount << 24 | entry symbol index.  */
  unsigned int orig_sh_info;
  /* Number of entries in an input SHT_REL / SHT_RELA section.  */
  unsigned int rel_count;
  unsigned int rela_count;
  /* Whether the input section linked to the symbol table.  */
  bool had_sh_link;
  /* Set when the input used both REL and RELA for this section.  */
  bool split_relocs;
  /* The REL part of the relocation list passed to
     bfd_finalize_section_relocs; the RELA part follows it.  */
  arelent **rel_relocs;
};

struct cuda_output_info
{
  unsigned int e_version;
  bool have_e_version;
  /* Whether a section stores offsets into .strtab.  */
  bool strtab_users;
  /* Raw input symbol and string tables, used to detect symbol
     renumbering and to preserve the string table.  */
  bfd_byte *orig_symtab;
  bfd_size_type orig_symtab_size;
  unsigned int orig_sym_entsize;
  bfd_byte *orig_strtab;
  bfd_size_type orig_strtab_size;
};

/* Create the second relocation section header of a section that has
   both REL and RELA relocations.  This mirrors the static
   _bfd_elf_init_reloc_shdr in elf.c, which is not exported.  */

static Elf_Internal_Shdr *
cuda_make_reloc_hdr (bfd *abfd, struct bfd_elf_section_reloc_data *rd,
		     const char *sec_name, bool use_rela_p)
{
  elf_backend_data *bed = get_elf_backend_data (abfd);
  Elf_Internal_Shdr *hdr;
  char *name;

  BFD_ASSERT (rd->hdr == NULL);
  hdr = bfd_zalloc (abfd, sizeof (*hdr));
  if (hdr == NULL)
    return NULL;
  name = bfd_alloc (abfd, sizeof ".rela" + strlen (sec_name));
  if (name == NULL)
    return NULL;
  sprintf (name, "%s%s", use_rela_p ? ".rela" : ".rel", sec_name);
  hdr->sh_name = _bfd_elf_strtab_add (elf_shstrtab (abfd), name, false);
  if (hdr->sh_name == (unsigned int) -1)
    return NULL;
  rd->hdr = hdr;
  hdr->sh_type = use_rela_p ? SHT_RELA : SHT_REL;
  hdr->sh_entsize = use_rela_p ? bed->s->sizeof_rela : bed->s->sizeof_rel;
  hdr->sh_addralign = (bfd_vma) 1 << bed->s->log_file_align;
  return hdr;
}

/* Record the input section's sh_info, relocation split and link flag
   while objcopy creates the output section.  */

static bool
elfNN_cuda_copy_private_section_data (bfd *ibfd, asection *isec,
				      bfd *obfd, asection *osec,
				      struct bfd_link_info *info)
{
  struct bfd_elf_section_data *isd;
  struct cuda_section_info *ci;

  if (! _bfd_elf_copy_private_section_data (ibfd, isec, obfd, osec, info))
    return false;

  /* Only the objcopy path is handled here; a relocatable link has its
     own relocation accounting.  */
  if (info != NULL
      || bfd_get_flavour (ibfd) != bfd_target_elf_flavour
      || elf_elfheader (ibfd)->e_machine != EM_CUDA)
    return true;

  isd = elf_section_data (isec);
  ci = bfd_alloc (obfd, sizeof (*ci));
  if (ci == NULL)
    return false;
  ci->orig_sh_info = isd->this_hdr.sh_info;
  ci->rel_count = isd->rel.hdr != NULL
    ? NUM_SHDR_ENTRIES (isd->rel.hdr) : 0;
  ci->rela_count = isd->rela.hdr != NULL
    ? NUM_SHDR_ENTRIES (isd->rela.hdr) : 0;
  ci->had_sh_link = isd->this_hdr.sh_link != 0;
  ci->split_relocs = false;
  ci->rel_relocs = NULL;
  bfd_set_section_userdata (osec, ci);
  return true;
}

/* Split a flat list of REL and RELA relocations.  elf_slurp_reloc_table
   puts the REL entries first, so the split is by count.  The generic
   writer then emits the RELA section; the REL section is written by
   elfNN_cuda_section_processing.  If objcopy filtered relocations the
   counts no longer add up and the old (merged) behaviour is kept.  */

static bool
elfNN_cuda_finalize_section_relocs (bfd *abfd, asection *sec,
				    arelent **relptr, unsigned int count)
{
  struct cuda_section_info *ci = bfd_section_userdata (sec);

  if (ci == NULL || relptr == NULL
      || ci->rel_count == 0 || ci->rela_count == 0
      || ci->rel_count + ci->rela_count != count)
    return _bfd_generic_finalize_section_relocs (abfd, sec, relptr, count);

  ci->split_relocs = true;
  ci->rel_relocs = relptr;
  return _bfd_generic_finalize_section_relocs (abfd, sec,
					       relptr + ci->rel_count,
					       ci->rela_count);
}

/* Make sure both relocation section headers exist when the input had
   both kinds of relocation section.  */

static bool
elfNN_cuda_fake_sections (bfd *abfd, Elf_Internal_Shdr *this_hdr
			  ATTRIBUTE_UNUSED, asection *asect)
{
  struct cuda_section_info *ci = bfd_section_userdata (asect);
  struct bfd_elf_section_data *esd;

  if (ci == NULL || !ci->split_relocs)
    return true;

  esd = elf_section_data (asect);
  if (esd->rel.hdr == NULL)
    {
      if (cuda_make_reloc_hdr (abfd, &esd->rel, asect->name, false) == NULL)
	return false;
      esd->rel.hdr->sh_size = ci->rel_count * esd->rel.hdr->sh_entsize;
    }
  if (esd->rela.hdr == NULL)
    {
      if (cuda_make_reloc_hdr (abfd, &esd->rela, asect->name, true) == NULL)
	return false;
      esd->rela.hdr->sh_size = ci->rela_count * esd->rela.hdr->sh_entsize;
    }
  return true;
}

/* Write the SHT_REL section that the generic writer skipped.  The
   addend of a REL relocation lives in the relocated word, which has
   been copied unchanged, so only r_offset and r_info are emitted.  */

static bool
cuda_write_rel_section (bfd *abfd, asection *sec, Elf_Internal_Shdr *hdr,
			struct cuda_section_info *ci)
{
  elf_backend_data *bed = get_elf_backend_data (abfd);
  bfd_size_type size;
  bfd_byte *contents;
  bfd_vma addr_offset;
  asymbol *last_sym = NULL;
  int last_sym_idx = 0;
  unsigned int i;

  if (ci->rel_count == 0)
    {
      hdr->sh_size = 0;
      return true;
    }
  if (_bfd_mul_overflow (ci->rel_count, bed->s->sizeof_rel, &size))
    {
      bfd_set_error (bfd_error_file_too_big);
      return false;
    }
  contents = bfd_zalloc (abfd, size);
  if (contents == NULL)
    return false;
  hdr->contents = contents;
  hdr->sh_size = size;

  /* Section relative for a relocatable object, absolute for an
     executable one; this matches elf_write_relocs.  */
  addr_offset = ((abfd->flags & (EXEC_P | DYNAMIC)) != 0) ? sec->vma : 0;

  for (i = 0; i < ci->rel_count; i++)
    {
      arelent *ptr = ci->rel_relocs[i];
      Elf_Internal_Rela rel;
      asymbol *sym;
      int n;

      if (ptr == NULL || ptr->howto == NULL
	  || ptr->sym_ptr_ptr == NULL || *ptr->sym_ptr_ptr == NULL)
	{
	  /* xgettext:c-format */
	  _bfd_error_handler (_("%pB(%pA): malformed relocation"),
			      abfd, sec);
	  bfd_set_error (bfd_error_bad_value);
	  return false;
	}

      sym = *ptr->sym_ptr_ptr;
      if (sym == last_sym)
	n = last_sym_idx;
      else if (bfd_is_abs_section (sym->section)
	       && sym->value == 0 && (sym->flags & BSF_RELC) == 0)
	n = STN_UNDEF;
      else
	{
	  n = _bfd_elf_symbol_from_bfd_symbol (abfd, &sym);
	  if (n < 0)
	    return false;
	  last_sym = sym;
	  last_sym_idx = n;
	}

      rel.r_offset = ptr->address + addr_offset;
      rel.r_info = ELFNN_R_INFO ((bfd_vma) n, (bfd_vma) ptr->howto->type);
      rel.r_addend = 0;
      bed->s->swap_reloc_out (abfd, &rel,
			      contents + i * bed->s->sizeof_rel);
    }
  return true;
}

/* Return the output section index of .text.<func>, or 0.  */

static unsigned int
cuda_text_section_index (bfd *abfd, const char *func)
{
  asection *sec;

  for (sec = abfd->sections; sec != NULL; sec = sec->next)
    {
      const char *name = bfd_section_name (sec);

      if (strncmp (name, ".text.", 6) == 0 && strcmp (name + 6, func) == 0)
	return _bfd_elf_section_from_bfd_section (abfd, sec);
    }
  return 0;
}

/* Find the output symbol index of the canonical entry of .text.<func>.
   The entry symbol is the one marked STO_CUDA_ENTRY; device functions
   that are not entry points have no such symbol and keep index 0.  */

static unsigned int
cuda_find_entry_symbol (bfd *abfd, asection *sec, const char *func,
			unsigned int orig_low)
{
  asymbol **syms = bfd_get_outsymbols (abfd);
  long count = bfd_get_symcount (abfd);
  unsigned int by_name = 0;
  long i;

  for (i = 0; i < count; i++)
    {
      asymbol *sym = syms[i];
      elf_symbol_type *type;

      /* objcopy hands the output BFD the input symbols, so their
	 section points at the input section and must be mapped.  */
      if (sym->udata.i == 0 || sym->section == NULL
	  || (sym->section != sec
	      && sym->section->output_section != sec))
	continue;
      type = elf_symbol_from (sym);
      if (type != NULL
	  && (type->internal_elf_sym.st_other & STO_CUDA_ENTRY) != 0)
	return sym->udata.i & 0xffffffu;
      if (by_name == 0 && strcmp (bfd_asymbol_name (sym), func) == 0)
	by_name = sym->udata.i & 0xffffffu;
    }

  if (orig_low == 0)
    return 0;
  return by_name;
}

/* Restore the CUDA-specific sh_link and sh_info fields.  */

static void
cuda_fix_section_links (bfd *abfd, asection *sec, Elf_Internal_Shdr *hdr)
{
  struct cuda_section_info *ci = bfd_section_userdata (sec);
  const char *name = bfd_section_name (sec);
  unsigned int link = 0;
  unsigned int info = 0;

  if (strncmp (name, ".text.", 6) == 0)
    {
      link = elf_onesymtab (abfd);
      info = ((ci->orig_sh_info & 0xff000000u)
	      | cuda_find_entry_symbol (abfd, sec, name + 6,
					ci->orig_sh_info & 0xffffffu));
    }
  else if (strncmp (name, ".nv.info", 8) == 0
	   && (name[8] == '\0' || name[8] == '.'))
    {
      link = ci->had_sh_link ? elf_onesymtab (abfd) : 0;
      if (name[8] == '.')
	info = cuda_text_section_index (abfd, name + 9);
    }
  else if (strncmp (name, ".nv.shared.", 11) == 0)
    info = cuda_text_section_index (abfd, name + 11);
  else if (strncmp (name, ".nv.constant", 12) == 0)
    {
      const char *p = name + 12;

      while (*p >= '0' && *p <= '9')
	p++;
      if (*p == '.')
	info = cuda_text_section_index (abfd, p + 1);
    }
  else if (strncmp (name, ".nv.callgraph", 13) == 0
	   || strncmp (name, ".nv.prototype", 13) == 0)
    link = ci->had_sh_link ? elf_onesymtab (abfd) : 0;
  else
    return;

  hdr->sh_link = link;
  hdr->sh_info = info;
}

static bool
elfNN_cuda_section_processing (bfd *abfd, Elf_Internal_Shdr *hdr)
{
  asection *sec;

  /* A SHT_REL header without a BFD section is the one created in
     elfNN_cuda_fake_sections.  */
  if (hdr->sh_type == SHT_REL && hdr->bfd_section == NULL)
    {
      for (sec = abfd->sections; sec != NULL; sec = sec->next)
	{
	  struct cuda_section_info *ci = bfd_section_userdata (sec);

	  if (ci != NULL && ci->split_relocs
	      && elf_section_data (sec)->rel.hdr == hdr)
	    return cuda_write_rel_section (abfd, sec, hdr, ci);
	}
      return true;
    }

  sec = hdr->bfd_section;
  if (sec != NULL && bfd_section_userdata (sec) != NULL
      && &elf_section_data (sec)->this_hdr == hdr)
    cuda_fix_section_links (abfd, sec, hdr);
  return true;
}

/* Sections that store offsets into .strtab instead of symbol names.  */

static bool
cuda_has_strtab_users (bfd *abfd)
{
  Elf_Internal_Shdr **shdrs = elf_elfsections (abfd);
  unsigned int n = elf_numsections (abfd);
  unsigned int i;

  if (shdrs == NULL)
    return false;
  for (i = 1; i < n; i++)
    {
      Elf_Internal_Shdr *h = shdrs[i];

      if (h != NULL
	  && (h->sh_type == SHT_CUDA_PROTOTYPE
	      || h->sh_type == SHT_CUDA_CALLGRAPH
	      || h->sh_type == SHT_CUDA_METADATA))
	return true;
    }
  return false;
}

/* Remember e_version: a cubin records the toolkit version multiplied
   by ten there, while _bfd_elf_init_file_header resets it to
   EV_CURRENT.  Also keep the input string table when sections store
   offsets into it: the writer regenerates .strtab from symbol names
   only, which would leave those offsets dangling.  */

static bool
elfNN_cuda_copy_private_bfd_data (bfd *ibfd, bfd *obfd)
{
  if (! _bfd_elf_copy_private_bfd_data (ibfd, obfd))
    return false;

  if (bfd_get_flavour (ibfd) == bfd_target_elf_flavour
      && elf_elfheader (ibfd)->e_machine == EM_CUDA)
    {
      struct cuda_output_info *oi = bfd_usrdata (obfd);
      int symtab_index;

      if (oi == NULL)
	{
	  oi = bfd_alloc (obfd, sizeof (*oi));
	  if (oi == NULL)
	    return false;
	  bfd_set_usrdata (obfd, oi);
	  oi->have_e_version = false;
	  oi->strtab_users = false;
	  oi->orig_symtab = NULL;
	  oi->orig_symtab_size = 0;
	  oi->orig_sym_entsize = 0;
	  oi->orig_strtab = NULL;
	  oi->orig_strtab_size = 0;
	}
      oi->e_version = elf_elfheader (ibfd)->e_version;
      oi->have_e_version = true;
      oi->strtab_users = cuda_has_strtab_users (ibfd);

      symtab_index = elf_onesymtab (ibfd);
      if (symtab_index != 0
	  && (unsigned int) symtab_index < elf_numsections (ibfd))
	{
	  Elf_Internal_Shdr *symh
	    = elf_elfsections (ibfd)[symtab_index];
	  Elf_Internal_Shdr *strh = NULL;

	  if (symh != NULL && symh->sh_link != 0
	      && symh->sh_link < elf_numsections (ibfd))
	    strh = elf_elfsections (ibfd)[symh->sh_link];
	  if (symh != NULL && symh->sh_size != 0 && strh != NULL
	      && strh->sh_size != 0)
	    {
	      bfd_byte *symbuf = bfd_alloc (obfd, symh->sh_size);
	      bfd_byte *strbuf = bfd_alloc (obfd, strh->sh_size);

	      if (symbuf == NULL || strbuf == NULL)
		return false;
	      if (bfd_seek (ibfd, symh->sh_offset, SEEK_SET) != 0
		  || bfd_read (symbuf, symh->sh_size, ibfd) != symh->sh_size
		  || bfd_seek (ibfd, strh->sh_offset, SEEK_SET) != 0
		  || bfd_read (strbuf, strh->sh_size, ibfd) != strh->sh_size)
		return false;
	      oi->orig_symtab = symbuf;
	      oi->orig_symtab_size = symh->sh_size;
	      oi->orig_sym_entsize = symh->sh_entsize;
	      oi->orig_strtab = strbuf;
	      oi->orig_strtab_size = strh->sh_size;
	    }
	}
    }
  return true;
}

/* Name of input symbol INDEX, or NULL.  A cubin is little endian, so the
   symbol name is always a little endian 32-bit field at offset 0.  */

static const char *
cuda_input_sym_name (struct cuda_output_info *oi, unsigned int index)
{
  const bfd_byte *p;
  unsigned int nameoff;
  bfd_size_type count;

  if (oi->orig_symtab == NULL || oi->orig_sym_entsize == 0)
    return NULL;
  count = oi->orig_symtab_size / oi->orig_sym_entsize;
  if (index >= count)
    return NULL;
  p = oi->orig_symtab + (bfd_size_type) index * oi->orig_sym_entsize;
  nameoff = (unsigned int) p[0] | ((unsigned int) p[1] << 8)
    | ((unsigned int) p[2] << 16) | ((unsigned int) p[3] << 24);
  if (nameoff >= oi->orig_strtab_size)
    return NULL;
  return (const char *) (oi->orig_strtab + nameoff);
}

/* True if the generic writer renumbered the symbol table.  It sorts
   locals before globals and may add section symbols, which invalidates
   every symbol index embedded in section contents.  */

static bool
cuda_symbols_renumbered (bfd *abfd, struct cuda_output_info *oi)
{
  asymbol **syms;
  long symcount;
  long origcount;
  long i;

  if (oi->orig_symtab == NULL)
    return false;
  /* The input table includes the null symbol; bfd_get_symcount does
     not.  */
  origcount = oi->orig_symtab_size / oi->orig_sym_entsize;
  symcount = bfd_get_symcount (abfd);
  if (symcount + 1 != origcount)
    return true;
  syms = bfd_get_outsymbols (abfd);
  if (syms == NULL)
    return false;
  for (i = 0; i < symcount; i++)
    {
      unsigned int idx = syms[i]->udata.i;
      const char *name;
      const char *oname;

      /* The writer emits unnamed local section symbols; their names
	 are not part of the symbol identity we compare.  */
      if (idx == 0 || (syms[i]->flags & BSF_SECTION_SYM) != 0)
	continue;
      name = bfd_asymbol_name (syms[i]);
      oname = cuda_input_sym_name (oi, idx);
      if (oname == NULL || strcmp (name, oname) != 0)
	return true;
    }
  return false;
}

/* Find NAME in a string table, returning its offset or -1.  */

static bfd_size_type
cuda_strtab_lookup (const bfd_byte *tab, bfd_size_type size,
		    const char *name)
{
  bfd_size_type off = 0;
  size_t len = strlen (name);

  while (off < size)
    {
      const bfd_byte *nul = memchr (tab + off, 0, size - off);
      size_t entry_len;

      if (nul == NULL)
	break;
      entry_len = nul - (tab + off);
      if (entry_len == len && memcmp (tab + off, name, len) == 0)
	return off;
      off += entry_len + 1;
    }
  return (bfd_size_type) -1;
}

/* Put the original string table at the end of the file, point .strtab
   at it and rewrite the symbol names to use the original offsets.
   Names that are not in the original table (synthetic section symbols
   are the only ones expected) are appended, so the offsets recorded by
   .nv.prototype, .nv.callgraph and .nv.metadata stay valid.  */

static bool
cuda_preserve_strtab (bfd *abfd, struct cuda_output_info *oi)
{
  Elf_Internal_Shdr *symtab = &elf_tdata (abfd)->symtab_hdr;
  Elf_Internal_Shdr *strtab = &elf_tdata (abfd)->strtab_hdr;
  Elf_Internal_Ehdr *ehdr = elf_elfheader (abfd);
  elf_backend_data *bed = get_elf_backend_data (abfd);
  asymbol **syms;
  long symcount;
  bfd_size_type *offs;
  bfd_size_type total;
  bfd_byte *buf;
  file_ptr at;
  long i;

  if (! oi->strtab_users || oi->orig_strtab == NULL
      || symtab->contents == NULL
      || symtab->sh_size == 0 || strtab->sh_size == 0)
    return true;

  syms = bfd_get_outsymbols (abfd);
  symcount = bfd_get_symcount (abfd);
  if (syms == NULL || symcount <= 0)
    return true;

  offs = bfd_alloc (abfd, ((size_t) symcount + 1) * sizeof (*offs));
  if (offs == NULL)
    return false;
  for (i = 0; i <= symcount; i++)
    offs[i] = 0;

  /* Locate every symbol name in the input string table.  */
  total = oi->orig_strtab_size;
  for (i = 0; i < symcount; i++)
    {
      const char *name = bfd_asymbol_name (syms[i]);
      unsigned int idx = syms[i]->udata.i;
      bfd_size_type off;

      if (name == NULL || *name == '\0' || idx == 0
	  || idx > (unsigned int) symcount)
	continue;
      off = cuda_strtab_lookup (oi->orig_strtab, oi->orig_strtab_size, name);
      if (off == (bfd_size_type) -1)
	{
	  off = total;
	  total += strlen (name) + 1;
	}
      offs[idx] = off;
    }

  buf = bfd_alloc (abfd, total);
  if (buf == NULL)
    return false;
  memcpy (buf, oi->orig_strtab, oi->orig_strtab_size);

  /* Copy the names that had to be appended, in the same order.  */
  {
    bfd_size_type fill = oi->orig_strtab_size;

    for (i = 0; i < symcount; i++)
      {
	const char *name = bfd_asymbol_name (syms[i]);
	unsigned int idx = syms[i]->udata.i;

	if (name == NULL || *name == '\0' || idx == 0
	    || idx > (unsigned int) symcount)
	  continue;
	if (offs[idx] >= oi->orig_strtab_size)
	  {
	    size_t len = strlen (name) + 1;

	    memcpy (buf + fill, name, len);
	    fill += len;
	  }
      }
  }

  /* st_name is the first four bytes of either Elf32_Sym or Elf64_Sym.  */
  for (i = 0; i < symcount; i++)
    {
      unsigned int idx = syms[i]->udata.i;

      if (idx == 0 || idx > (unsigned int) symcount)
	continue;
      bfd_put_32 (abfd, offs[idx],
		  symtab->contents + (bfd_size_type) idx * bed->s->sizeof_sym);
    }

  if (bfd_seek (abfd, symtab->sh_offset, SEEK_SET) != 0
      || bfd_write (symtab->contents, symtab->sh_size, abfd)
	 != symtab->sh_size)
    return false;

  /* The section headers have not been written yet; e_shoff currently
     points at the end of the file.  Put the string table there and
     move the headers behind it.  */
  at = ehdr->e_shoff;
  if (bfd_seek (abfd, at, SEEK_SET) != 0
      || bfd_write (buf, total, abfd) != total)
    return false;
  strtab->sh_offset = at;
  strtab->sh_size = total;
  ehdr->e_shoff = (at + total + 7) & ~(bfd_vma) 7;
  return true;
}

/* True if the file has a section of TYPE.  */

static bool
cuda_has_section_type (bfd *abfd, unsigned int type)
{
  Elf_Internal_Shdr **shdrs = elf_elfsections (abfd);
  unsigned int n = elf_numsections (abfd);
  unsigned int i;

  if (shdrs == NULL)
    return false;
  for (i = 1; i < n; i++)
    if (shdrs[i] != NULL && shdrs[i]->sh_type == type)
      return true;
  return false;
}

static bool
elfNN_cuda_final_write_processing (bfd *abfd)
{
  struct cuda_output_info *oi = bfd_usrdata (abfd);

  if (! _bfd_elf_final_write_processing (abfd))
    return false;
  if (oi != NULL && oi->have_e_version)
    {
      /* Section contents that embed symbol indices -- .nv.info
	 attributes, call graph and prototype records -- become invalid
	 when the generic writer renumbers symbols.  This happens for
	 cubins from old toolkits whose symbol table is not sorted with
	 the locals first; warn rather than quietly produce a cubin that
	 may not load.  */
      if (cuda_has_section_type (abfd, SHT_CUDA_INFO)
	  && cuda_symbols_renumbered (abfd, oi))
	_bfd_error_handler
	  /* xgettext:c-format */
	  (_("%pB: warning: symbol table renumbered; symbol indices "
	     "stored in CUDA section contents (.nv.info, .nv.callgraph, "
	     ".nv.prototype) were not updated and the result may not "
	     "load"), abfd);

      elf_elfheader (abfd)->e_version = oi->e_version;
      if (! cuda_preserve_strtab (abfd, oi))
	return false;
    }
  return true;
}

#define TARGET_LITTLE_SYM	nvidia_elfNN_le_vec
#define TARGET_LITTLE_NAME	"elfNN-nvidia"

#define ELF_ARCH		bfd_arch_cuda
#define ELF_MACHINE_CODE	EM_CUDA

/* Cubins use ELFOSABI_CUDA (0x33) or ELFOSABI_CUDA_ABI8 (0x41).
   elf_backend_object_p rejects every other value, so this target cannot
   steal unrelated EM_CUDA files; ELF_OSABI_EXACT must stay 0 because a
   backend can only name one OS/ABI for the match-priority computation.  */
#define ELF_OSABI		ELFOSABI_CUDA
#define ELF_OSABI_EXACT		0

/* There is no real memory image; the value only has to be large enough
   for section alignment computations.  */
#define ELF_MAXPAGESIZE		0x1000

#define elf_info_to_howto	elfNN_cuda_info_to_howto
#define elf_info_to_howto_rel	elfNN_cuda_info_to_howto

#define elf_backend_object_p	elfNN_cuda_object_p
#define elf_backend_allow_non_load_phdr elfNN_cuda_allow_non_load_phdr

/* A cubin may contain both SHT_REL and SHT_RELA sections, even in the
   same file.  A section that only has REL relocations must not be
   turned into a RELA section on the way out, so RELA is not the
   default; the input parser sets use_rela_p when it sees a SHT_RELA
   section.  */
#define elf_backend_may_use_rel_p	1
#define elf_backend_may_use_rela_p	1
#define elf_backend_default_use_rela_p	0

#define elf_backend_can_gc_sections	0

#define bfd_elfNN_bfd_reloc_type_lookup elfNN_cuda_reloc_type_lookup
#define bfd_elfNN_bfd_reloc_name_lookup elfNN_cuda_reloc_name_lookup
#define bfd_elfNN_bfd_print_private_bfd_data elfNN_cuda_print_private_bfd_data

/* Writer hooks.  */
#define bfd_elfNN_bfd_copy_private_bfd_data elfNN_cuda_copy_private_bfd_data
#define bfd_elfNN_bfd_copy_private_section_data \
  elfNN_cuda_copy_private_section_data
#define bfd_elfNN_finalize_section_relocs elfNN_cuda_finalize_section_relocs
#define elf_backend_fake_sections	elfNN_cuda_fake_sections
#define elf_backend_section_processing	elfNN_cuda_section_processing
#define elf_backend_final_write_processing \
  elfNN_cuda_final_write_processing

#include "elfNN-target.h"
