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
#include "cuda-reloc.h"

/* Section userdata shared by the writer and linker paths.  */
#define CUDA_SECTION_INFO_MAGIC 0x43554441u

struct cuda_section_info
{
  /* Tags the structure: the linker also uses section userdata, so a
     non-NULL pointer is not enough to recognise our own record.  */
  unsigned int magic;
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

#define CUDA_OUTPUT_INFO_MAGIC 0x43554442u

struct cuda_output_info
{
  unsigned int magic;
  unsigned int e_version;
  unsigned int e_osabi;
  unsigned int e_abiversion;
  bool have_e_version;
  bool checked_undef;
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

/* Map gas/BFD relocation codes to the CUDA relocation numbers.  The
   instruction-field relocations carry no size in the howto table: gas
   only needs the type number when it records a fixup; the device linker
   implements the bit-level patch.  */

static reloc_howto_type *
elfNN_cuda_reloc_type_lookup (bfd *abfd, bfd_reloc_code_real_type code)
{
  unsigned int r_type;

  switch (code)
    {
    case BFD_RELOC_CUDA_32:		r_type = R_CUDA_32; break;
    case BFD_RELOC_CUDA_64:		r_type = R_CUDA_64; break;
    /* There is no 32-bit data PC-relative relocation in a cubin; keep
       the mapping explicit so gas fails loudly if it ever asks.  */
    case BFD_RELOC_CUDA_32_PCREL:	r_type = R_CUDA_32; break;
    case BFD_RELOC_CUDA_ABS24_40:	r_type = R_CUDA_ABS24_40; break;
    case BFD_RELOC_CUDA_ABS47_34:	r_type = R_CUDA_ABS47_34; break;
    case BFD_RELOC_CUDA_ABS55_16_34:	r_type = R_CUDA_ABS55_16_34; break;
    case BFD_RELOC_CUDA_FUNC_DESC_32:	r_type = R_CUDA_FUNC_DESC_32; break;
    case BFD_RELOC_CUDA_FUNC_DESC_64:	r_type = R_CUDA_FUNC_DESC_64; break;
    case BFD_RELOC_CUDA_PCREL_IMM24_26:	r_type = R_CUDA_PCREL_IMM24_26; break;
    case BFD_RELOC_CUDA_PCREL_IMM24_23:	r_type = R_CUDA_PCREL_IMM24_23; break;
    case BFD_RELOC_CUDA_ABS24_26:	r_type = R_CUDA_ABS24_26; break;
    case BFD_RELOC_CUDA_ABS24_23:	r_type = R_CUDA_ABS24_23; break;
    case BFD_RELOC_CUDA_32_LO:		r_type = R_CUDA_32_LO; break;
    case BFD_RELOC_CUDA_32_HI:		r_type = R_CUDA_32_HI; break;
    case BFD_RELOC_CUDA_CALL:
      /* sm_90+ CALL uses the 55-bit split address; older cores the
	 47-bit form.  The encoder/assembler passes the target machine.  */
      r_type = (abfd != NULL && bfd_get_mach (abfd) >= 90
		? R_CUDA_ABS55_16_34 : R_CUDA_ABS47_34);
      break;
    default:
      bfd_set_error (bfd_error_bad_value);
      return NULL;
    }

  return cuda_elf_howto_from_type (r_type);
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

/* Newer CUDA toolkits emit a symbol table whose local symbols follow
   the globals: ELF requires the opposite order and sh_info to name the
   first global, so elflink rejects such a file unless the table is
   flagged.  The layout is a property of the toolkit, not of the OS/ABI
   byte: ABI 7 cubins from CUDA 12.9 have it too (sm_90a), while older
   ABI 7 cubins do not.  Detect the layout itself.  */

static bool
cuda_symtab_out_of_order (bfd *abfd)
{
  struct elf_backend_data *bed = get_elf_backend_data (abfd);
  Elf_Internal_Shdr *hdr = &elf_symtab_hdr (abfd);
  bfd_size_type sym_size = bed->s->sizeof_sym;
  bfd_size_type total, first, left;
  unsigned int info_off = bed->s->elfclass == ELFCLASS64 ? 4 : 12;
  bfd_byte buf[256 * 24];
  bfd_size_type chunk;
  file_ptr pos;

  if (sym_size == 0 || sym_size > 24 || hdr->sh_size == 0)
    return false;
  total = hdr->sh_size / sym_size;
  first = hdr->sh_info;
  if (first == 0 || first >= total)
    return false;

  pos = hdr->sh_offset + (file_ptr) (first * sym_size);
  left = total - first;
  if (bfd_seek (abfd, pos, SEEK_SET) != 0)
    return false;
  while (left != 0)
    {
      bfd_size_type n = left < 256 ? left : 256;
      bfd_size_type i;

      chunk = n * sym_size;
      if (bfd_read (buf, chunk, abfd) != chunk)
	return false;
      for (i = 0; i < n; i++)
	if (ELF_ST_BIND (buf[i * sym_size + info_off]) == STB_LOCAL)
	  return true;
      left -= n;
    }
  return false;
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
  bool abi8 = abi == ELFOSABI_CUDA_ABI8;

  /* Two OS/ABI values occur in the wild: 0x33 (CUDA ABI 7 and earlier)
     and 0x41 (ABI 8, CUDA 12.9+).  Reject other OS/ABI values so that a
     random EM_CUDA file is not claimed by this target.  */
  if (abi != ELFOSABI_CUDA && !abi8)
    return false;

  /* A non-canonical symbol table (locals after globals) is a layout
     property, independent of the ABI version.  */
  if (abi8 || cuda_symtab_out_of_order (abfd))
    elf_tdata (abfd)->bad_symtab = 1;

  if (abi8)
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

/* Apply the CUDA relocations of one input section during a final link.

   A relocatable link does not come here: the generic ELF linker keeps the
   relocations in the output, which is exactly what a partial link must do.
   For a final link the pure engine in cuda-reloc.c patches the instruction
   fields.  SHT_REL entries carry their addend in the field, SHT_RELA
   entries in r_addend.  */

static unsigned long long cuda_link_rd64 (const bfd_byte *);
static void cuda_link_wr64 (bfd_byte *, unsigned long long);

/* A CUDA symbol table whose locals follow the globals is flagged with
   elf_bad_symtab.  elflink then numbers every symbol from zero and
   recognises a local symbol by its local_sections entry, so the
   r_symndx/sh_info split used for canonical tables is wrong there.  */

static bool
cuda_sym_is_local (bfd *abfd, unsigned long r_symndx,
		   Elf_Internal_Shdr *symtab_hdr, asection **local_sections)
{
  if (elf_bad_symtab (abfd))
    return local_sections != NULL && local_sections[r_symndx] != NULL;
  return r_symndx < symtab_hdr->sh_info;
}

static int
elfNN_cuda_relocate_section (struct bfd_link_info *info,
			     bfd *input_bfd,
			     asection *input_section,
			     bfd_byte *contents,
			     Elf_Internal_Rela *relocs,
			     Elf_Internal_Sym *local_syms,
			     asection **local_sections)
{
  struct elf_backend_data *bed = get_elf_backend_data (input_bfd);
  Elf_Internal_Shdr *symtab_hdr = &elf_symtab_hdr (input_bfd);
  struct elf_link_hash_entry **sym_hashes = elf_sym_hashes (input_bfd);
  struct bfd_elf_section_data *esd = elf_section_data (input_section);
  bfd_size_type size = bfd_section_size (input_section);
  unsigned int elfclass = (bed->s->elfclass == ELFCLASS64 ? 64 : 32);
  unsigned long rel_count = 0;
  Elf_Internal_Rela *rel;
  unsigned long i;

  /* A relocatable link keeps the relocations, but the output header
     still has to remember the input architecture flags.  */
  if (info->output_bfd != NULL)
    {
      Elf_Internal_Ehdr *ohdr = elf_elfheader (info->output_bfd);
      Elf_Internal_Ehdr *ihdr = elf_elfheader (input_bfd);

      if (ohdr->e_flags == 0)
	ohdr->e_flags = ihdr->e_flags;
      /* OSABI and ABIVERSION are propagated from the ABI chosen by
	 cuda_link_choose_version so that they cannot disagree with
	 e_version in a mixed-ABI link.  */
      /* e_version is chosen from all inputs in cuda_link_choose_version,
	 not here: this hook only runs for sections that carry relocations.  */
    }

  /* Remember the register count of a merged .text section: sh_info of
     the input is regcount << 24 | entry symbol.  The output section
     keeps the high byte so that the writer can restore it even though
     the symbol index has to be recomputed.  */
  if (input_section->output_section != NULL
      && strncmp (bfd_section_name (input_section), ".text.", 6) == 0)
    {
      struct cuda_section_info *ci;

      /* Always install a fresh record owned by the output BFD.  The
	 existing userdata may still name a record allocated in an input
	 BFD (the objcopy path does that); reading it after the input is
	 closed is a use-after-free.  */
      ci = bfd_alloc (info->output_bfd, sizeof (*ci));
      if (ci != NULL)
	{
	  ci->magic = CUDA_SECTION_INFO_MAGIC;
	  ci->orig_sh_info
	    = elf_section_data (input_section)->this_hdr.sh_info;
	  ci->rel_count = 0;
	  ci->rela_count = 0;
	  ci->had_sh_link = true;
	  ci->split_relocs = false;
	  ci->rel_relocs = NULL;
	  bfd_set_section_userdata (input_section->output_section, ci);
	}
    }

  if (bfd_link_relocatable (info))
    return true;

  /* .debug_frame is the one section nvlink patches eagerly: self
     relocations become section_base+addend, R_CUDA_UNUSED_CLEAR64 fields
     of removed functions become zero, and relocations against removed
     functions disappear.  The surviving R_CUDA_64 relocations (one per
     retained function) are kept for the loader.  */
  if (info->emitrelocations
      && strcmp (bfd_section_name (input_section), ".debug_frame") == 0)
    {
      for (i = 0, rel = relocs; i < input_section->reloc_count; i++, rel++)
	{
	  unsigned long r_symndx = ELFNN_R_SYM (rel->r_info);
	  unsigned int r_type = ELFNN_R_TYPE (rel->r_info);
	  bfd_vma addend = 0;
	  bfd_vma value;
	  asection *symsec = NULL;
	  bool dead = false;

	  if (r_type == R_CUDA_UNUSED_CLEAR64)
	    {
	      /* Keep the field for live functions; nvlink zeroes it only
		 for the functions it removed.  The symbol may be local or
		 global, so both tables have to be consulted.  */
	      if (r_symndx < symtab_hdr->sh_info)
		{
		  Elf_Internal_Sym *sym = local_syms + r_symndx;

		  if (sym->st_shndx != SHN_UNDEF)
		    {
		      symsec = bfd_section_from_elf_index (input_bfd,
							   sym->st_shndx);
		      dead = symsec != NULL && (symsec->flags & SEC_EXCLUDE);
		    }
		}
	      else
		{
		  /* A global function symbol.  The hash table is indexed
		     from the first global symbol, which is sh_info.  */
		  struct elf_link_hash_entry *h = NULL;

		  if (sym_hashes != NULL)
		    h = sym_hashes[r_symndx - symtab_hdr->sh_info];
		  if (h != NULL && h->root.type == bfd_link_hash_defined
		      && h->root.u.def.section != NULL
		      && (h->root.u.def.section->flags & SEC_EXCLUDE) != 0)
		    dead = true;
		}
	      if (dead && rel->r_offset + 8 <= size)
		memset (contents + rel->r_offset, 0, 8);
	      rel->r_info = ELFNN_R_INFO (0, R_CUDA_NONE);
	      continue;
	    }
	  if (r_type != R_CUDA_64)
	    continue;
	  if (cuda_sym_is_local (input_bfd, r_symndx, symtab_hdr,
				 local_sections))
	    {
	      Elf_Internal_Sym *sym = local_syms + r_symndx;

	      if (sym->st_shndx == SHN_UNDEF)
		continue;
	      symsec = bfd_section_from_elf_index (input_bfd, sym->st_shndx);
	      if (symsec != input_section)
		{
		  /* A relocation to a function's .debug_frame entry.  Drop
		     it when the linker removed that function.  */
		  if (symsec != NULL && (symsec->flags & SEC_EXCLUDE) != 0)
		    rel->r_info = ELFNN_R_INFO (0, R_CUDA_NONE);
		  continue;
		}
	      addend = rel->r_addend;
	      /* For SHT_REL the addend lives in the field being patched.  */
	      if (addend == 0 && rel->r_offset + 8 <= size)
		addend = cuda_link_rd64 (contents + rel->r_offset);
	      value = input_section->output_offset + sym->st_value + addend;
	    }
	  else
	    {
	      /* Global function symbol: drop it if the function is dead.  */
	      struct elf_link_hash_entry *h = NULL;

	      if (sym_hashes != NULL)
		h = sym_hashes[r_symndx - symtab_hdr->sh_info];
	      if (h != NULL && h->root.type == bfd_link_hash_defined
		  && h->root.u.def.section != NULL
		  && (h->root.u.def.section->flags & SEC_EXCLUDE) != 0)
		rel->r_info = ELFNN_R_INFO (0, R_CUDA_NONE);
	      continue;
	    }
	  if (rel->r_offset + 8 <= size)
	    cuda_link_wr64 (contents + rel->r_offset, value);
	  rel->r_info = ELFNN_R_INFO (0, R_CUDA_NONE);
	}
    }

  /* A final cubin keeps its relocations for the driver: nvlink does not
     patch text, constant or debug sections and neither may we.  The
     elf64nvptx emulation enables emitrelocations by default; the generic
     linker then copies the input REL/RELA sections.  --apply-cuda-relocs
     turns this off for diagnostics.  */
  if (info->emitrelocations && !bfd_cuda_get_apply_relocs ())
    {
      unsigned long j;

      /* Relocations are not applied, but undefined global references are
	 still link errors (nvlink rejects them, and so must we).  Weak
	 undefined symbols and the relocations that tolerate a missing
	 symbol (YIELD/UNUSED_CLEAR) are allowed to survive.  */
      for (j = 0, rel = relocs; j < input_section->reloc_count; j++, rel++)
	{
	  unsigned long r_symndx = ELFNN_R_SYM (rel->r_info);
	  unsigned int r_type = ELFNN_R_TYPE (rel->r_info);

	  if (r_type == R_CUDA_NONE
	      || r_type == R_CUDA_YIELD_OPCODE9_0
	      || r_type == R_CUDA_YIELD_CLEAR_PRED4_87
	      || r_type == R_CUDA_UNUSED_CLEAR32
	      || r_type == R_CUDA_UNUSED_CLEAR64)
	    continue;
	  if (cuda_sym_is_local (input_bfd, r_symndx, symtab_hdr,
				 local_sections))
	    {
	      Elf_Internal_Sym *sym = local_syms + r_symndx;

	      if (sym->st_shndx == SHN_UNDEF
		  && ELF_ST_BIND (sym->st_info) != STB_WEAK)
		{
		  if (info->callbacks->undefined_symbol != NULL)
		    (*info->callbacks->undefined_symbol)
		      (info, bfd_elf_string_from_elf_section
		       (input_bfd, symtab_hdr->sh_link, sym->st_name),
		       input_bfd, input_section, rel->r_offset, true);
		  return false;
		}
	    }
	  else if (sym_hashes != NULL)
	    {
	      struct elf_link_hash_entry *h
		= sym_hashes[r_symndx
					   - (elf_bad_symtab (input_bfd)
					      ? 0 : symtab_hdr->sh_info)];

	      if (h != NULL && h->root.type == bfd_link_hash_undefined)
		{
		  if (info->callbacks->undefined_symbol != NULL)
		    (*info->callbacks->undefined_symbol)
		      (info, h->root.root.string, input_bfd,
		       input_section, rel->r_offset, true);
		  return false;
		}
	    }
	}
      return true;
    }

  if (esd->rel.hdr != NULL)
    rel_count = NUM_SHDR_ENTRIES (esd->rel.hdr);

  for (i = 0, rel = relocs; i < input_section->reloc_count; i++, rel++)
    {
      unsigned long r_symndx = ELFNN_R_SYM (rel->r_info);
      unsigned int r_type = ELFNN_R_TYPE (rel->r_info);
      Elf_Internal_Sym *sym = NULL;
      asection *sec = NULL;
      struct elf_link_hash_entry *h = NULL;
      bfd_vma relocation = 0;
      bool unresolved_reloc = false;
      bool warned = false;
      bool ignored = false;
      bfd_signed_vma addend = rel->r_addend;
      const char *errmsg = NULL;
      cuda_reloc_value value;

      if (r_type == R_CUDA_NONE)
	continue;

      if (!cuda_reloc_type_supported (r_type))
	{
	  const char *why = cuda_reloc_unsupported_reason (r_type);

	  _bfd_error_handler
	    /* xgettext:c-format */
	    (_("%pB: cannot link relocation type %u in section %pA: %s"),
	     input_bfd, r_type, input_section,
	     why != NULL ? why : _("unsupported relocation"));
	  return false;
	}

      /* YIELD relocations refer to no symbol: they add a small opcode
	 or clear a predicate field.  */
      if (r_type == R_CUDA_YIELD_OPCODE9_0
	  || r_type == R_CUDA_YIELD_CLEAR_PRED4_87)
	{
	  value.sym = 0;
	  value.addend = addend;
	  value.place = 0;
	  value.bank = 0;
	  value.deleted = 0;
	  if (!cuda_apply_reloc_at (contents, size, elfclass, r_type,
				    rel->r_offset, &value, &errmsg))
	    {
	      _bfd_error_handler
		(_("%pB: cannot apply relocation type %u in %pA at %#lx: %s"),
		 input_bfd, r_type, input_section,
		 (unsigned long) rel->r_offset,
		 errmsg != NULL ? errmsg : _("unknown error"));
	      return false;
	    }
	  continue;
	}

      if (cuda_sym_is_local (input_bfd, r_symndx, symtab_hdr,
			     local_sections))
	{
	  sym = local_syms + r_symndx;
	  sec = local_sections[r_symndx];
	  if (sec == NULL || bfd_is_und_section (sec))
	    {
	      if (info->callbacks->undefined_symbol != NULL)
		(*info->callbacks->undefined_symbol)
		  (info, bfd_elf_string_from_elf_section
		   (input_bfd, symtab_hdr->sh_link, sym->st_name),
		   input_bfd, input_section, rel->r_offset, true);
	      return false;
	    }
	  /* Device sections are zero based: use the offset within the
	     output section, not the link-time vma.  */
	  relocation = (sec->output_offset + sym->st_value);
	}
      else
	{
	  /* RELOC_FOR_GLOBAL_SYMBOL indexes sym_hashes with
	     r_symndx - sh_info.  Under a non-canonical symbol table the
	     hash table is indexed from zero; give the macro a header
	     whose sh_info says so.  */
	  Elf_Internal_Shdr symtab_view = *symtab_hdr;

	  if (elf_bad_symtab (input_bfd))
	    symtab_view.sh_info = 0;
	  RELOC_FOR_GLOBAL_SYMBOL (info, input_bfd, input_section, rel,
				   r_symndx, (&symtab_view), sym_hashes,
				   h, sec, relocation,
				   unresolved_reloc, warned, ignored);
	  /* Device sections are zero based; the macro adds the output
	     section vma, which must not be part of the relocated value.  */
	  if (! unresolved_reloc && sec != NULL && sec->output_section != NULL)
	    relocation -= sec->output_section->vma;
	  if (unresolved_reloc)
	    {
	      /* UNUSED_CLEAR relocations intentionally tolerate a symbol
		 that the linker dropped: they clear the field instead.  */
	      if (r_type == R_CUDA_UNUSED_CLEAR32
		  || r_type == R_CUDA_UNUSED_CLEAR64)
		{
		  relocation = 0;
		  unresolved_reloc = false;
		}
	      else
		{
		  if (info->callbacks->undefined_symbol != NULL)
		    (*info->callbacks->undefined_symbol)
		      (info, h->root.root.string, input_bfd, input_section,
		       rel->r_offset, true);
		  return false;
		}
	    }
	}

      /* SHT_REL keeps the addend in the instruction field; the merged
	 relocation list holds REL entries first.  */
      if (i < rel_count)
	{
	  if (!cuda_reloc_read_addend_at (contents, size, r_type,
					  rel->r_offset, &addend, &errmsg))
	    {
	      _bfd_error_handler
		(_("%pB: cannot read the implicit addend of relocation type %u in %pA at %#lx: %s"),
		 input_bfd, r_type, input_section,
		 (unsigned long) rel->r_offset,
		 errmsg != NULL ? errmsg : _("unknown error"));
	      return false;
	    }
	}

      value.sym = relocation;
      value.addend = addend;
      value.place = input_section->output_offset + rel->r_offset;
      value.bank = 0;
      value.deleted = (unresolved_reloc ? 1 : 0);

      if (!cuda_apply_reloc_at (contents, size, elfclass, r_type,
				rel->r_offset, &value, &errmsg))
	{
	  _bfd_error_handler
	    (_("%pB: cannot apply relocation type %u in %pA at %#lx: %s"),
	     input_bfd, r_type, input_section,
	     (unsigned long) rel->r_offset,
	     errmsg != NULL ? errmsg : _("unknown error"));
	  return false;
	}
    }

  return true;
}

/* Keep the CUDA-specific st_other bits when global symbols are merged.
   The generic visibility merge only looks at the low two bits; without
   this an entry symbol loses STO_CUDA_ENTRY and nvlink no longer sees a
   kernel.  */

static void
elfNN_cuda_merge_symbol_attribute (struct elf_link_hash_entry *h,
				   unsigned int st_other,
				   bool is_definition ATTRIBUTE_UNUSED,
				   bool copy ATTRIBUTE_UNUSED)
{
  h->other |= (st_other
	       & (STO_CUDA_ENTRY | STO_CUDA_MANAGED
		  | STO_CUDA_OBSCURED | STO_CUDA_MEMSPACE));
}

/* After a link, .text.<func> must name the output symbol table index of
   the entry symbol in the low 24 bits of sh_info.  The linker has
   already written the symbol table when this runs, so read it back and
   match the entry flag and the function name.  */

static void
elfNN_cuda_fix_link_entry_indices (bfd *abfd)
{
  elf_backend_data *bed = get_elf_backend_data (abfd);
  asection *symsec = bfd_get_section_by_name (abfd, ".symtab");
  asection *strsec = bfd_get_section_by_name (abfd, ".strtab");
  bfd_byte *symtab;
  bfd_byte *strtab;
  bfd_size_type symsize, strsize;
  bfd_size_type entsize;
  asection *sec;

  if (symsec == NULL || strsec == NULL)
    return;
  symsize = bfd_section_size (symsec);
  strsize = bfd_section_size (strsec);
  entsize = (bfd_size_type) bed->s->sizeof_sym;
  if (entsize == 0 || symsize == 0 || strsize == 0)
    return;

  /* The output BFD is open for writing, so reading the sections back
     through bfd_get_section_contents may fail.  Prefer the raw buffers
     that the linker cached in the ELF data.  */
  if (elf_symtab_hdr (abfd).contents != NULL
      && elf_tdata (abfd)->strtab_hdr.contents != NULL)
    {
      symtab = (bfd_byte *) elf_symtab_hdr (abfd).contents;
      strtab = (bfd_byte *) elf_tdata (abfd)->strtab_hdr.contents;
    }
  else
    {
      symtab = bfd_malloc (symsize);
      strtab = bfd_malloc (strsize);
      if (symtab == NULL || strtab == NULL
	  || !bfd_get_section_contents (abfd, symsec, symtab, 0, symsize)
	  || !bfd_get_section_contents (abfd, strsec, strtab, 0, strsize))
	{
	  free (symtab);
	  free (strtab);
	  return;
	}
    }

  for (sec = abfd->sections; sec != NULL; sec = sec->next)
    {
      const char *name = bfd_section_name (sec);
      Elf_Internal_Shdr *hdr;
      bfd_size_type i;

      if (strncmp (name, ".text.", 6) != 0)
	continue;
      hdr = &elf_section_data (sec)->this_hdr;
      {
	unsigned int func_index = 0;

	for (i = 0; i < symsize / entsize; i++)
	  {
	    Elf_Internal_Sym sym;
	    const char *sym_name;

	    if (!bed->s->swap_symbol_in (abfd, symtab + i * entsize,
					 strtab, &sym))
	      continue;
	    if (sym.st_name >= strsize)
	      continue;
	    sym_name = (const char *) strtab + sym.st_name;
	    if (strcmp (sym_name, name + 6) != 0)
	      continue;
	    if ((sym.st_other & STO_CUDA_ENTRY) != 0)
	      {
		func_index = (unsigned int) i;
		break;
	      }
	    /* A device function that is not an entry point still owns
	       its .text section; record it as a fallback.  */
	    if (ELF_ST_TYPE (sym.st_info) == STT_FUNC && func_index == 0)
	      func_index = (unsigned int) i;
	  }
	if (func_index != 0)
	  hdr->sh_info = ((hdr->sh_info & 0xff000000u)
			  | (func_index & 0xffffffu));
      }
    }

  if (symtab != (bfd_byte *) elf_symtab_hdr (abfd).contents)
    free (symtab);
  if (strtab != (bfd_byte *) elf_tdata (abfd)->strtab_hdr.contents)
    free (strtab);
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
  ci->magic = CUDA_SECTION_INFO_MAGIC;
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

  if (ci == NULL || ci->magic != CUDA_SECTION_INFO_MAGIC || relptr == NULL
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

  if (ci == NULL || ci->magic != CUDA_SECTION_INFO_MAGIC
      || !ci->split_relocs)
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

  /* A linker output does not keep its symbols in the objcopy-style
     outsymbols array; the entry index is then unknown here, so keep the
     input value rather than dereferencing a null array.  */
  if (syms == NULL || count <= 0)
    return orig_low;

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

/* Output section index of .symtab, or 0 when there is none.  */

static unsigned int
cuda_symtab_index (bfd *abfd)
{
  asection *symtab = bfd_get_section_by_name (abfd, ".symtab");

  return symtab != NULL
    ? _bfd_elf_section_from_bfd_section (abfd, symtab) : 0;
}

/* Restore the CUDA-specific sh_link and sh_info fields.  */

static void
cuda_fix_section_links (bfd *abfd, asection *sec, Elf_Internal_Shdr *hdr)
{
  /* A final-link output section may carry userdata inherited from an
     input BFD that has since been closed; never dereference it.  A
     fresh record is installed by the relocation hook for .text
     sections, but the generic writer fields can be derived anyway.  */
  struct cuda_section_info *ci
    = (abfd->flags & (EXEC_P | DYNAMIC)) != 0
      ? NULL : bfd_section_userdata (sec);
  const char *name = bfd_section_name (sec);
  unsigned int link = 0;
  unsigned int info = 0;

  /* The writer records the input fields in section userdata; a linker
     output either has none or uses the field for its own data.  Restore
     the parts that can be derived from the output sections.  The
     register count of a merged function is not available here; a
     relocatable link leaves it zero and a later metadata pass (L2.2)
     fills it in.  */
  if (ci == NULL || ci->magic != CUDA_SECTION_INFO_MAGIC)
    {
      if (strncmp (name, ".text.", 6) == 0)
	{
	  hdr->sh_link = cuda_symtab_index (abfd);
	  /* Keep the register count in the high byte; the low 24 bits
	     still hold the input symbol index and are rewritten in
	     elfNN_cuda_fix_link_entry_indices once the output symbol
	     table exists.  */
	}
      else if (strncmp (name, ".nv.info.", 9) == 0)
	{
	  hdr->sh_link = cuda_symtab_index (abfd);
	  hdr->sh_info = cuda_text_section_index (abfd, name + 9);
	}
      else if (strncmp (name, ".nv.shared.", 11) == 0)
	hdr->sh_info = cuda_text_section_index (abfd, name + 11);
      else if (strncmp (name, ".nv.constant", 12) == 0)
	{
	  const char *p = name + 12;

	  while (*p >= '0' && *p <= '9')
	    p++;
	  if (*p == '.')
	    hdr->sh_info = cuda_text_section_index (abfd, p + 1);
	}
      return;
    }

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

/* Metadata rewriting for a relocatable link.

   A cubin stores symbol *indices* inside .nv.info attributes,
   .nv.callgraph records, .nv.prototype pairs and .nv.resolvedrela
   records.  Those indices are local to the input file's symbol table;
   after a link they must name the merged output symbol table.  We
   remember which input section contributed each output section while
   the linker copies the contents, then translate every index in
   elfNN_cuda_section_processing, just before the contents are written.

   The linker is single threaded, so the part list is kept in static
   storage and released in elfNN_cuda_final_write_processing.  */

struct cuda_link_part
{
  asection *osec;
  bfd *ibfd;
  bfd_size_type off;
  bfd_size_type size;
  /* A private copy of the input contents: the linker writes the output
     section to the file before the symbol table is final, so the
     metadata cannot be patched in place at that point.  */
  bfd_byte *data;
  /* Symbol names of the input file, indexed like its symbol table
     (index 1 is names[0]); copied while the input is still open.  */
  char **names;
  long nnames;
  /* Set for a .text.<func> contribution: its input sh_info carries the
     register count in the high byte.  */
  bool is_text;
  unsigned int text_sh_info;
};

struct cuda_out_sym
{
  const char *name;
  unsigned int index;
  unsigned char st_other;
};

static struct cuda_link_part *cuda_link_parts;
static unsigned int cuda_link_nparts;
static unsigned int cuda_link_parts_alloc;

static struct cuda_out_sym *cuda_link_outsyms;
static unsigned int cuda_link_noutsyms;
static unsigned int cuda_link_outsyms_alloc;

static bfd_byte *cuda_link_symtab_alloc;
static bfd_byte *cuda_link_strtab_alloc;

static bool cuda_link_active;
/* True when the current link produces a final cubin rather than an
   intermediate relocatable object.  Set from the link info in the
   symbol hook, which runs while the output symbol table is built.  */
static bool cuda_link_final;

/* True when garbage collection ran for this link.  The metadata rewrite
   assumes the input symbol table is intact; GC renumbers and drops
   symbols, so the original .strtab must not be reinstated in that
   case.  */
static bool cuda_gc_active;

/* .rela.debug_frame carries information the REL section does not: self
   relocations with an explicit addend and the UNUSED_CLEAR64 sites.  The
   REL section is what nvlink emits in the output, so the RELA one is
   consumed here (its bakes are recorded) and suppressed.  */
struct cuda_df_bake
{
  asection *df;
  bfd_vma off;
  bfd_vma addend;
  bool zero;
};

static struct cuda_df_bake *cuda_df_bakes;
static unsigned int cuda_df_nbakes;
static unsigned int cuda_df_bakes_alloc;

static bool
cuda_df_record_bake (asection *df, bfd_vma off, bfd_vma addend, bool zero)
{
  struct cuda_df_bake *p;

  if (cuda_df_nbakes == cuda_df_bakes_alloc)
    {
      unsigned int n = cuda_df_bakes_alloc ? cuda_df_bakes_alloc * 2 : 16;
      struct cuda_df_bake *np = bfd_malloc (n * sizeof (*np));

      if (np == NULL)
	return false;
      if (cuda_df_bakes != NULL)
	{
	  memcpy (np, cuda_df_bakes, cuda_df_nbakes * sizeof (*np));
	  free (cuda_df_bakes);
	}
      cuda_df_bakes = np;
      cuda_df_bakes_alloc = n;
    }
  p = &cuda_df_bakes[cuda_df_nbakes++];
  p->df = df;
  p->off = off;
  p->addend = addend;
  p->zero = zero;
  return true;
}

static void
cuda_df_free (void)
{
  free (cuda_df_bakes);
  cuda_df_bakes = NULL;
  cuda_df_nbakes = 0;
  cuda_df_bakes_alloc = 0;
}

/* Consume every input .rela.debug_frame: record the bakes and zero
   sites, then hide the section from the output (nvlink writes REL).  */

bool
bfd_cudaNN_prepare_debug_frame (struct bfd_link_info *info)
{
  bfd *sub;

  if (bfd_link_relocatable (info))
    return true;

  for (sub = info->input_bfds; sub != NULL; sub = sub->link.next)
    {
      asection *rs, *df;
      arelent **rels;
      asymbol **syms = NULL;
      long nsyms, n, i;
      bfd_size_type amt;

      if (bfd_get_flavour (sub) != bfd_target_elf_flavour)
	continue;
      rs = bfd_get_section_by_name (sub, ".rela.debug_frame");
      if (rs == NULL || rs->reloc_count == 0)
	continue;
      df = bfd_get_section_by_name (sub, ".debug_frame");
      if (df == NULL)
	continue;
      nsyms = bfd_canonicalize_symtab (sub, NULL);
      if (nsyms > 0)
	{
	  syms = bfd_malloc ((bfd_size_type) (nsyms + 1) * sizeof (*syms));
	  if (syms == NULL)
	    return false;
	  nsyms = bfd_canonicalize_symtab (sub, syms);
	}
      amt = (bfd_size_type) (rs->reloc_count + 1) * sizeof (*rels);
      rels = bfd_malloc (amt);
      if (rels == NULL)
	{
	  free (syms);
	  return false;
	}
      n = bfd_canonicalize_reloc (sub, rs, rels, syms);
      for (i = 0; i < n; i++)
	{
	  arelent *r = rels[i];
	  asymbol *sym;
	  asection *tsec;
	  unsigned int type;

	  if (r == NULL || r->sym_ptr_ptr == NULL)
	    continue;
	  sym = *r->sym_ptr_ptr;
	  if (sym == NULL)
	    continue;
	  type = r->howto != NULL ? r->howto->type : R_CUDA_NONE;
	  tsec = sym->section;
	  if (type == R_CUDA_UNUSED_CLEAR64)
	    {
	      /* Zero only the fields of functions the linker removed.  */
	      if (tsec != NULL && (tsec->flags & SEC_EXCLUDE) != 0
		  && !cuda_df_record_bake (df, r->address, 0, true))
		goto fail;
	      continue;
	    }
	  if (type == R_CUDA_64 && tsec == df)
	    {
	      if (!cuda_df_record_bake (df, r->address, r->addend, false))
		goto fail;
	    }
	}
      free (rels);
      free (syms);
      /* nvlink emits the REL form only.  */
      rs->reloc_count = 0;
      if (elf_section_data (rs)->rela.hdr != NULL)
	elf_section_data (rs)->rela.hdr->sh_size = 0;
      elf_section_data (rs)->rela.count = 0;
      continue;
    fail:
      free (rels);
      free (syms);
      return false;
    }
  return true;
}

static void cuda_link_cache_names (struct cuda_link_part *part);

static void
cuda_link_add_part (asection *osec, bfd *ibfd, bfd_size_type off,
		    bfd_size_type size, const bfd_byte *data)
{
  struct cuda_link_part *p;

  if (cuda_link_nparts == cuda_link_parts_alloc)
    {
      unsigned int n = cuda_link_parts_alloc ? cuda_link_parts_alloc * 2 : 16;
      struct cuda_link_part *np = bfd_malloc (n * sizeof (*np));

      if (np == NULL)
	return;
      if (cuda_link_parts != NULL)
	{
	  memcpy (np, cuda_link_parts, cuda_link_nparts * sizeof (*np));
	  free (cuda_link_parts);
	}
      cuda_link_parts = np;
      cuda_link_parts_alloc = n;
    }
  p = &cuda_link_parts[cuda_link_nparts++];
  p->osec = osec;
  p->ibfd = ibfd;
  p->off = off;
  p->size = size;
  p->names = NULL;
  p->nnames = 0;
  p->data = NULL;
  p->is_text = false;
  p->text_sh_info = 0;
  if (data != NULL && size != 0)
    {
      p->data = bfd_malloc (size);
      if (p->data != NULL)
	memcpy (p->data, data, size);
    }
}

/* Called for every input section during the final link, before the
   generic code copies the contents to the output section.  */

static struct cuda_output_info *
cuda_ensure_output_info (bfd *obfd)
{
  struct cuda_output_info *oi = bfd_usrdata (obfd);

  if (oi != NULL && oi->magic == CUDA_OUTPUT_INFO_MAGIC)
    return oi;
  oi = bfd_zalloc (obfd, sizeof (*oi));
  if (oi == NULL)
    return NULL;
  oi->magic = CUDA_OUTPUT_INFO_MAGIC;
  bfd_set_usrdata (obfd, oi);
  return oi;
}

/* nvlink writes the e_version of the toolkit that built it.  We have no
   toolkit, so pick the value of the newest ABI among the inputs (ABI 8
   uses 1, ABI 7 uses the toolkit constant such as 0x73).  This is a
   heuristic, not preservation.  */

static void
cuda_link_choose_version (bfd *obfd, struct bfd_link_info *info)
{
  struct cuda_output_info *oi = cuda_ensure_output_info (obfd);
  bfd *ibfd;
  unsigned int best_abi = 0;
  unsigned int best_ver = EV_CURRENT;
  unsigned int best_osabi = ELFOSABI_CUDA;
  unsigned int best_abiversion = 0;

  if (oi == NULL || oi->have_e_version)
    return;

  for (ibfd = info->input_bfds; ibfd != NULL; ibfd = ibfd->link.next)
    {
      unsigned int abi, ver;

      if (bfd_get_flavour (ibfd) != bfd_target_elf_flavour
	  || elf_elfheader (ibfd)->e_machine != EM_CUDA)
	continue;
      abi = elf_elfheader (ibfd)->e_ident[EI_ABIVERSION];
      if (elf_elfheader (ibfd)->e_ident[EI_OSABI] == 0x41 && abi < 8)
	abi = 8;
      ver = elf_elfheader (ibfd)->e_version;
      if (abi > best_abi || (abi == best_abi && ver > best_ver))
	{
	  best_abi = abi;
	  best_ver = ver;
	  best_osabi = elf_elfheader (ibfd)->e_ident[EI_OSABI];
	  best_abiversion = elf_elfheader (ibfd)->e_ident[EI_ABIVERSION];
	}
    }

  if (best_abi != 0)
    {
      oi->e_version = best_ver;
      oi->e_osabi = best_osabi;
      oi->e_abiversion = best_abiversion;
      oi->have_e_version = true;
    }
}

/* Undefined device globals must be rejected even when no relocation
   mentions them.  Local undefined symbols are legitimate (nvlink's
   --preserve-relocs output contains one).  */

static bool
cuda_link_check_undefined (bfd *obfd, struct bfd_link_info *info)
{
  struct cuda_output_info *oi = cuda_ensure_output_info (obfd);
  bfd *ibfd;
  bool ok = true;

  if (oi == NULL || oi->checked_undef)
    return true;
  oi->checked_undef = true;

  /* A relocatable link keeps unresolved device references for a later
     final link -- that is what RDC is for.  Only the final link may
     reject them; the ET_REL output carries them as UND symbols.  */
  if (bfd_link_relocatable (info))
    return true;

  for (ibfd = info->input_bfds; ibfd != NULL; ibfd = ibfd->link.next)
    {
      asymbol **syms;
      long n, i;

      if (bfd_get_flavour (ibfd) != bfd_target_elf_flavour
	  || elf_elfheader (ibfd)->e_machine != EM_CUDA)
	continue;
      n = bfd_canonicalize_symtab (ibfd, NULL);
      if (n <= 0)
	continue;
      syms = bfd_alloc (obfd, (bfd_size_type) (n + 1) * sizeof (*syms));
      if (syms == NULL)
	return false;
      n = bfd_canonicalize_symtab (ibfd, syms);
      for (i = 0; i < n; i++)
	{
	  struct bfd_link_hash_entry *h;

	  if (!bfd_is_und_section (syms[i]->section)
	      || (syms[i]->flags & (BSF_WEAK | BSF_LOCAL)) != 0
	      || syms[i]->name == NULL)
	    continue;
	  h = bfd_link_hash_lookup (info->hash, syms[i]->name,
				    false, false, false);
	  if (h == NULL || h->type == bfd_link_hash_undefined)
	    {
	      if (info->callbacks->undefined_symbol != NULL)
		info->callbacks->undefined_symbol (info, syms[i]->name,
						  ibfd, NULL, 0, true);
	      ok = false;
	    }
	}
    }
  return ok;
}

static bool
elfNN_cuda_write_section (bfd *obfd, struct bfd_link_info *info,
			  asection *isec, bfd_byte *contents ATTRIBUTE_UNUSED)
{
  unsigned int type;

  if (elf_elfheader (obfd)->e_machine != EM_CUDA
      || isec->output_section == NULL)
    return false;


  if (info != NULL)
    {
      cuda_link_choose_version (obfd, info);
      if (!cuda_link_check_undefined (obfd, info))
	return false;
    }

  type = elf_section_data (isec)->this_hdr.sh_type;
  if (type == SHT_CUDA_INFO
      || type == SHT_CUDA_CALLGRAPH
      || type == SHT_CUDA_PROTOTYPE
      || type == SHT_CUDA_RESOLVED_RELA
      || (type == SHT_PROGBITS && strncmp (isec->name, ".text.", 6) == 0))
    {
      cuda_link_active = true;
      cuda_link_add_part (isec->output_section, isec->owner,
			  isec->output_offset, isec->size, contents);
      cuda_link_cache_names (&cuda_link_parts[cuda_link_nparts - 1]);
      if (strncmp (isec->name, ".text.", 6) == 0)
	{
	  cuda_link_parts[cuda_link_nparts - 1].is_text = true;
	  cuda_link_parts[cuda_link_nparts - 1].text_sh_info
	    = elf_section_data (isec)->this_hdr.sh_info;
	}
    }
  return false;
}

static unsigned int
cuda_link_rd32 (const bfd_byte *p)
{
  return (unsigned int) p[0] | ((unsigned int) p[1] << 8)
    | ((unsigned int) p[2] << 16) | ((unsigned int) p[3] << 24);
}

static void
cuda_link_wr32 (bfd_byte *p, unsigned int v)
{
  p[0] = v & 0xff;
  p[1] = (v >> 8) & 0xff;
  p[2] = (v >> 16) & 0xff;
  p[3] = (v >> 24) & 0xff;
}

static unsigned long long
cuda_link_rd64 (const bfd_byte *p)
{
  return ((unsigned long long) cuda_link_rd32 (p)
	  | ((unsigned long long) cuda_link_rd32 (p + 4) << 32));
}

static void
cuda_link_wr64 (bfd_byte *p, unsigned long long v)
{
  cuda_link_wr32 (p, (unsigned int) v);
  cuda_link_wr32 (p + 4, (unsigned int) (v >> 32));
}

/* Copy the input symbol names while the input file is still open.  */

static void
cuda_link_cache_names (struct cuda_link_part *part)
{
  asymbol **syms;
  long count, i, bound;

  if (part->names != NULL || part->nnames != 0)
    return;
  bound = bfd_get_symtab_upper_bound (part->ibfd);
  if (bound <= 0)
    return;
  syms = bfd_malloc (bound);
  if (syms == NULL)
    return;
  count = bfd_canonicalize_symtab (part->ibfd, syms);
  if (count <= 0)
    {
      free (syms);
      return;
    }
  part->names = bfd_malloc ((size_t) count * sizeof (*part->names));
  if (part->names == NULL)
    return;
  for (i = 0; i < count; i++)
    {
      const char *name = bfd_asymbol_name (syms[i]);
      size_t len = (name != NULL ? strlen (name) : 0) + 1;
      char *copy = bfd_malloc (len);

      if (copy != NULL)
	{
	  if (name != NULL)
	    memcpy (copy, name, len);
	  else
	    copy[0] = 0;
	}
      part->names[i] = copy;
    }
  part->nnames = count;
  free (syms);
}

static const char *
cuda_link_part_sym_name (struct cuda_link_part *part, unsigned int index)
{
  if (index == 0 || part->names == NULL
      || index > (unsigned int) part->nnames)
    return NULL;
  return part->names[index - 1];
}

/* Map an output symbol name to its symbol table index.  The output
   table is already laid out in elf_tdata; read it directly because the
   file itself is being written.  */

static bool
cuda_link_build_out_map (bfd *abfd)
{
  elf_backend_data *bed = get_elf_backend_data (abfd);
  Elf_Internal_Shdr *symh = &elf_symtab_hdr (abfd);
  Elf_Internal_Shdr *strh = &elf_tdata (abfd)->strtab_hdr;
  bfd_byte *symtab = (bfd_byte *) symh->contents;
  bfd_byte *strtab = (bfd_byte *) strh->contents;
  bfd_size_type count, i;
  asection *symsec, *strsec;

  /* The usual case: the symbol output hook recorded every name and
     index as the table was built.  */
  if (cuda_link_noutsyms != 0)
    return true;
  if (cuda_link_outsyms != NULL)
    return true;
  if (symh->sh_size == 0 || bed->s->sizeof_sym == 0)
    return false;

  /* The linker may have streamed the tables to the file already; read
     them back in that case.  */
  symsec = bfd_get_section_by_name (abfd, ".symtab");
  strsec = bfd_get_section_by_name (abfd, ".strtab");
  if (symsec == NULL || strsec == NULL)
    return false;
  if (symtab == NULL)
    {
      symtab = bfd_malloc (symh->sh_size);
      if (symtab == NULL)
	return false;
      if (! bfd_get_section_contents (abfd, symsec, symtab, 0,
				      symh->sh_size))
	{
	  free (symtab);
	  return false;
	}
      cuda_link_symtab_alloc = symtab;
    }
  if (strtab == NULL)
    {
      strtab = bfd_malloc (strh->sh_size);
      if (strtab == NULL)
	{
	  free (cuda_link_symtab_alloc);
	  cuda_link_symtab_alloc = NULL;
	  return false;
	}
      if (! bfd_get_section_contents (abfd, strsec, strtab, 0,
				      strh->sh_size))
	{
	  free (strtab);
	  free (cuda_link_symtab_alloc);
	  cuda_link_symtab_alloc = NULL;
	  return false;
	}
      cuda_link_strtab_alloc = strtab;
    }

  count = symh->sh_size / bed->s->sizeof_sym;
  for (i = 1; i < count; i++)
    {
      Elf_Internal_Sym sym;
      const char *name;

      if (! bed->s->swap_symbol_in (abfd,
				    symtab + i * bed->s->sizeof_sym,
				    strtab, &sym))
	continue;
      if (sym.st_name == 0 || sym.st_name >= strh->sh_size)
	continue;
      name = (const char *) strtab + sym.st_name;
      if (*name == '\0')
	continue;
      if (cuda_link_noutsyms == cuda_link_outsyms_alloc)
	{
	  unsigned int n = (cuda_link_outsyms_alloc
			    ? cuda_link_outsyms_alloc * 2 : 64);
	  struct cuda_out_sym *np = bfd_malloc (n * sizeof (*np));

	  if (np == NULL)
	    return false;
	  if (cuda_link_outsyms != NULL)
	    {
	      memcpy (np, cuda_link_outsyms,
		      cuda_link_noutsyms * sizeof (*np));
	      free (cuda_link_outsyms);
	    }
	  cuda_link_outsyms = np;
	  cuda_link_outsyms_alloc = n;
	}
      cuda_link_outsyms[cuda_link_noutsyms].name = name;
      cuda_link_outsyms[cuda_link_noutsyms].index = (unsigned int) i;
      cuda_link_outsyms[cuda_link_noutsyms].st_other = sym.st_other;
      cuda_link_noutsyms++;
    }
  return true;
}

static void
cuda_link_add_outsym (const char *name, unsigned int index,
		      unsigned char st_other)
{
  struct cuda_out_sym *np;
  char *copy;
  size_t len;

  if (cuda_link_noutsyms == cuda_link_outsyms_alloc)
    {
      unsigned int n = (cuda_link_outsyms_alloc
			? cuda_link_outsyms_alloc * 2 : 64);

      np = bfd_malloc (n * sizeof (*np));
      if (np == NULL)
	return;
      if (cuda_link_outsyms != NULL)
	{
	  memcpy (np, cuda_link_outsyms,
		  cuda_link_noutsyms * sizeof (*np));
	  free (cuda_link_outsyms);
	}
      cuda_link_outsyms = np;
      cuda_link_outsyms_alloc = n;
    }

  len = strlen (name) + 1;
  copy = bfd_malloc (len);
  if (copy == NULL)
    return;
  memcpy (copy, name, len);
  cuda_link_outsyms[cuda_link_noutsyms].name = copy;
  cuda_link_outsyms[cuda_link_noutsyms].index = index;
  cuda_link_outsyms[cuda_link_noutsyms].st_other = st_other;
  cuda_link_noutsyms++;
}

/* Link-time section vmas, indexed by section header index, saved before
   the final link clears them for the device (zero-based) address model.  */
static bfd_vma *cuda_saved_vmas;
static unsigned int cuda_saved_vma_count;

/* Record the output index of every symbol as the linker emits it.  */

static int
elfNN_cuda_link_output_symbol_hook (struct bfd_link_info *info,
				    const char *name,
				    Elf_Internal_Sym *sym,
				    asection *sec,
				    struct elf_link_hash_entry *h
				    ATTRIBUTE_UNUSED)
{
  if (info->output_bfd != NULL
      && elf_elfheader (info->output_bfd)->e_machine == EM_CUDA)
    {
      unsigned int index = bfd_get_symcount (info->output_bfd);

      cuda_link_final = ! bfd_link_relocatable (info);

      if (name != NULL && *name != '\0')
	cuda_link_add_outsym (name, index,
			      sym != NULL ? sym->st_other : 0);
      /* A section symbol is unnamed, but metadata may refer to it; key
	 it by the section name so an input section symbol can be
	 resolved too.  */
      if (sym != NULL && sec != NULL
	  && ELF_ST_TYPE (sym->st_info) == STT_SECTION)
	cuda_link_add_outsym (bfd_section_name (sec), index,
			      sym != NULL ? sym->st_other : 0);

      /* Device sections are loaded at address zero independently of each
	 other; after a final link the section headers are reset to vma 0
	 (see final_write_processing), so symbol values must become
	 section relative too.  The link-time vmas are saved before they
	 are cleared because this hook may run after that point.  */
      if (! bfd_link_relocatable (info) && sym != NULL
	  && sym->st_shndx > 0 && sym->st_shndx < elf_numsections (info->output_bfd))
	{
	  bfd_vma vma = 0;
	  Elf_Internal_Shdr **shdrs = elf_elfsections (info->output_bfd);

	  if (cuda_saved_vmas != NULL && sym->st_shndx < cuda_saved_vma_count)
	    vma = cuda_saved_vmas[sym->st_shndx];
	  else if (shdrs != NULL && shdrs[sym->st_shndx] != NULL)
	    vma = shdrs[sym->st_shndx]->sh_addr;
	  sym->st_value -= vma;
	}
    }
  return 1;
}

static unsigned int
cuda_link_out_index (const char *name)
{
  unsigned int i;

  if (name == NULL)
    return 0;
  for (i = 0; i < cuda_link_noutsyms; i++)
    if (strcmp (cuda_link_outsyms[i].name, name) == 0)
      return cuda_link_outsyms[i].index;
  return 0;
}

/* Translate one 32-bit symbol index field.  */

static void
cuda_link_xlate32 (bfd_byte *p, struct cuda_link_part *part,
		   bool *changed)
{
  unsigned int old = cuda_link_rd32 (p);
  const char *name = cuda_link_part_sym_name (part, old);
  unsigned int newidx = cuda_link_out_index (name);

  if (newidx != 0 && newidx != old)
    {
      cuda_link_wr32 (p, newidx);
      *changed = true;
    }
}

static void
cuda_link_rewrite_info (bfd_byte *base, bfd_size_type size,
			struct cuda_link_part *part, bool *changed)
{
  bfd_size_type off = 0;

  while (off + 4 <= size)
    {
      unsigned int fmt = base[off];
      unsigned int attr = base[off + 1];
      unsigned int val = (unsigned int) base[off + 2]
	| ((unsigned int) base[off + 3] << 8);
      bfd_size_type payload = off + 4;
      bfd_size_type plen = (fmt == 4 ? val : 0);

      if (fmt == 4 && payload + plen > size)
	break;

      switch (attr)
	{
	case 10:  /* PARAM_CBANK: sym, u16 offset, u16 bytes.  */
	case 17:  /* FRAME_SIZE: sym, u32 size.  */
	case 18:  /* MIN_STACK_SIZE: sym, i32 size.  */
	case 23:  /* KPARAM_INFO: sym, u16 ordinal, u16 offset, u32.  */
	case 35:  /* MAX_STACK_SIZE: sym, i32 size.  */
	case 47:  /* REGCOUNT: sym, u32 registers.  */
	  if (fmt == 4 && plen >= 4)
	    cuda_link_xlate32 (base + payload, part, changed);
	  break;

	case 15:  /* EXTERNS: array of symbol indices.  */
	  if (fmt == 4 && plen % 4 == 0)
	    {
	      bfd_size_type i;
	      for (i = 0; i < plen; i += 4)
		cuda_link_xlate32 (base + payload + i, part, changed);
	    }
	  break;

	default:
	  break;
	}

      off = payload + ((fmt == 4) ? ((plen + 3) & ~(bfd_size_type) 3) : 0);
    }
}

static void
cuda_link_rewrite_callgraph (bfd_byte *base, bfd_size_type size,
			     struct cuda_link_part *part, bool *changed)
{
  bfd_size_type off = 0;

  while (off + 8 <= size)
    {
      unsigned int w0 = cuda_link_rd32 (base + off);
      unsigned int w1 = cuda_link_rd32 (base + off + 4);

      off += 8;
      if (w0 != 0 || (w1 != 0xffffffffU && w1 != 0xfffffffeU
		      && w1 != 0xfffffffdU))
	continue;

      /* A run of records introduced by the marker W1.  */
      while (off + 8 <= size)
	{
	  unsigned int a = cuda_link_rd32 (base + off);
	  unsigned int b = cuda_link_rd32 (base + off + 4);

	  if (a == 0 && (b == 0xffffffffU || b == 0xfffffffeU
			 || b == 0xfffffffdU))
	    break;
	  cuda_link_xlate32 (base + off, part, changed);
	  if (w1 == 0xffffffffU)
	    cuda_link_xlate32 (base + off + 4, part, changed);
	  /* For the prototype markers the second word is a .strtab
	     offset, not a symbol index.  */
	  off += 8;
	}
    }
}

static void
cuda_link_rewrite_prototypes (bfd_byte *base, bfd_size_type size,
			      struct cuda_link_part *part, bool *changed)
{
  bfd_size_type off;

  for (off = 0; off + 8 <= size; off += 8)
    cuda_link_xlate32 (base + off, part, changed);
}

static void
cuda_link_rewrite_resolvedrela (bfd_byte *base, bfd_size_type size,
				struct cuda_link_part *part, bool *changed)
{
  bfd_size_type off;

  /* { u64 offset, u32 type, u32 symbol, u64 addend }.  */
  for (off = 0; off + 24 <= size; off += 24)
    cuda_link_xlate32 (base + off + 12, part, changed);
}

/* Length of one EIATTR record.  Format 4 (SVAL) carries a payload whose
   size is in the header and is padded to four bytes; every other format
   has a four-byte header only.  */
static bfd_size_type
cuda_link_info_rec_len (const bfd_byte *p, bfd_size_type left)
{
  unsigned int fmt;
  unsigned int val;

  if (left < 4)
    return left;
  fmt = p[0];
  val = (unsigned int) p[2] | ((unsigned int) p[3] << 8);
  if (fmt == 4)
    return 4 + ((val + 3) & ~(bfd_size_type) 3);
  return 4;
}

static unsigned int
cuda_link_depth (unsigned int sym, const unsigned int *frame,
		 unsigned char *state, unsigned int *memo,
		 const unsigned int *edges, unsigned int nedges,
		 unsigned int limit)
{
  unsigned int e;
  unsigned int best = 0;

  if (limit == 0)
    return frame[sym];
  if (state[sym] == 1)
    return 0;
  if (state[sym] == 2)
    return memo[sym];
  state[sym] = 1;
  for (e = 0; e < nedges; e++)
    if (edges[e * 2] == sym)
      {
	unsigned int d = cuda_link_depth (edges[e * 2 + 1], frame, state,
					  memo, edges, nedges, limit - 1);
	if (d > best)
	  best = d;
      }
  state[sym] = 2;
  memo[sym] = frame[sym] + best;
  return memo[sym];
}

/* Rebuild the global .nv.info the way nvlink does: FRAME_SIZE and
   REGCOUNT for every function, MIN_STACK_SIZE for entries, with
   MAX_STACK_SIZE and EXTERNS removed.  Unknown attributes are kept in
   their original order.  The section keeps its allocated size; the new
   data is zero padded, and if it does not fit the translated contents
   are left alone.  */
static bfd_size_type
cuda_link_rebuild_global_info (bfd_byte *buf, bfd_size_type size)
{
  unsigned int maxsym = 0;
  unsigned int i;
  unsigned int *frame;
  unsigned int *reg;
  unsigned char *is_func;
  unsigned char *is_entry;
  unsigned char *state;
  unsigned int *memo;
  unsigned int *edges = NULL;
  unsigned int nedges = 0;
  unsigned int edges_alloc = 0;
  bfd_byte *out;
  bfd_size_type off, outoff = 0;

  if (size == 0)
    return 0;
  for (i = 0; i < cuda_link_noutsyms; i++)
    if (cuda_link_outsyms[i].index > maxsym)
      maxsym = cuda_link_outsyms[i].index;
  maxsym += 1;

  frame = bfd_zmalloc (maxsym * sizeof (*frame));
  reg = bfd_zmalloc (maxsym * sizeof (*reg));
  is_func = bfd_zmalloc (maxsym);
  is_entry = bfd_zmalloc (maxsym);
  state = bfd_zmalloc (maxsym);
  memo = bfd_zmalloc (maxsym * sizeof (*memo));
  out = bfd_zmalloc (size);
  if (frame == NULL || reg == NULL || is_func == NULL || is_entry == NULL
      || state == NULL || memo == NULL || out == NULL)
    goto done;

  /* Functions and their register counts come from the .text sections;
     the high byte of sh_info is the register count.  */
  for (i = 0; i < cuda_link_nparts; i++)
    {
      struct cuda_link_part *part = &cuda_link_parts[i];
      const char *name;
      unsigned int sym;

      if (! part->is_text || part->osec == NULL)
	continue;
      name = bfd_section_name (part->osec);
      if (name == NULL || strncmp (name, ".text.", 6) != 0)
	continue;
      sym = cuda_link_out_index (name + 6);
      if (sym != 0 && sym < maxsym)
	{
	  is_func[sym] = 1;
	  reg[sym] = part->text_sh_info >> 24;
	}
    }

  /* FRAME_SIZE/REGCOUNT records in the translated global section.  */
  for (off = 0; off + 4 <= size; )
    {
      unsigned int fmt = buf[off];
      unsigned int attr = buf[off + 1];
      unsigned int val = (unsigned int) buf[off + 2]
	| ((unsigned int) buf[off + 3] << 8);
      bfd_size_type rec = cuda_link_info_rec_len (buf + off, size - off);

      if (fmt == 4 && rec >= 12 && (attr == 17 || attr == 47))
	{
	  unsigned int sym = cuda_link_rd32 (buf + off + 4);

	  if (sym < maxsym)
	    {
	      if (attr == 17)
		frame[sym] = cuda_link_rd32 (buf + off + 8);
	      else
		reg[sym] = cuda_link_rd32 (buf + off + 8);
	    }
	}
      if (rec == 0)
	break;
      off += rec;
    }

  /* Entries: STO_CUDA_ENTRY (0x10) on a function symbol.  */
  for (i = 0; i < cuda_link_noutsyms; i++)
    {
      unsigned int sym = cuda_link_outsyms[i].index;

      if (sym < maxsym && (cuda_link_outsyms[i].st_other & 0x10) != 0)
	is_entry[sym] = 1;
    }

  /* Direct-call edges from the translated callgraph parts.  */
  for (i = 0; i < cuda_link_nparts; i++)
    {
      struct cuda_link_part *part = &cuda_link_parts[i];
      const char *name;
      bfd_size_type p = 0;

      if (part->osec == NULL || part->data == NULL)
	continue;
      name = bfd_section_name (part->osec);
      if (name == NULL || strcmp (name, ".nv.callgraph") != 0)
	continue;
      while (p + 8 <= part->size)
	{
	  unsigned int w0 = cuda_link_rd32 (part->data + p);
	  unsigned int w1 = cuda_link_rd32 (part->data + p + 4);
	  bfd_size_type run;

	  p += 8;
	  if (w0 != 0 || w1 != 0xffffffffU)
	    continue;
	  run = p;
	  while (run + 8 <= part->size)
	    {
	      unsigned int a = cuda_link_rd32 (part->data + run);
	      unsigned int b = cuda_link_rd32 (part->data + run + 4);
	      const char *an;
	      const char *bn;
	      unsigned int as;
	      unsigned int bs;

	      if (a == 0 && (b == 0xffffffffU || b == 0xfffffffeU
			     || b == 0xfffffffdU))
		break;
	      an = cuda_link_part_sym_name (part, a);
	      bn = cuda_link_part_sym_name (part, b);
	      as = cuda_link_out_index (an);
	      bs = cuda_link_out_index (bn);
	      if (as != 0 && bs != 0 && as < maxsym && bs < maxsym)
		{
		  if (nedges == edges_alloc)
		    {
		      unsigned int n = edges_alloc ? edges_alloc * 2 : 64;
		      unsigned int *ne = bfd_malloc (n * 2 * sizeof (*ne));

		      if (ne == NULL)
			break;
		      if (edges != NULL)
			{
			  memcpy (ne, edges, nedges * 2 * sizeof (*ne));
			  free (edges);
			}
		      edges = ne;
		      edges_alloc = n;
		    }
		  edges[nedges * 2] = as;
		  edges[nedges * 2 + 1] = bs;
		  nedges++;
		}
	      run += 8;
	    }
	  p = run;
	}
    }

  /* Deepest call-chain sum, cycles counted once.  */
  for (i = 0; i < maxsym; i++)
    if (is_func[i] && state[i] == 0)
      cuda_link_depth (i, frame, state, memo, edges, nedges, 10000);

  /* Keep the attributes nvlink keeps, then add the recomputed ones.  */
  for (off = 0; off + 4 <= size; )
    {
      unsigned int fmt = buf[off];
      unsigned int attr = buf[off + 1];
      bfd_size_type rec = cuda_link_info_rec_len (buf + off, size - off);

      if (rec == 0)
	break;
      if (attr != 15 && attr != 17 && attr != 18 && attr != 35 && attr != 47)
	{
	  if (outoff + rec <= size)
	    memcpy (out + outoff, buf + off, rec);
	  outoff += rec;
	}
      off += rec;
    }
  for (i = 0; i < maxsym; i++)
    {
      if (! is_func[i])
	continue;
      if (outoff + 12 <= size)
	{
	  out[outoff] = 4;
	  out[outoff + 1] = 17;
	  out[outoff + 2] = 8;
	  out[outoff + 3] = 0;
	  cuda_link_wr32 (out + outoff + 4, i);
	  cuda_link_wr32 (out + outoff + 8, frame[i]);
	  outoff += 12;
	}
      if (outoff + 12 <= size)
	{
	  out[outoff] = 4;
	  out[outoff + 1] = 47;
	  out[outoff + 2] = 8;
	  out[outoff + 3] = 0;
	  cuda_link_wr32 (out + outoff + 4, i);
	  cuda_link_wr32 (out + outoff + 8, reg[i]);
	  outoff += 12;
	}
    }
  for (i = 0; i < maxsym; i++)
    {
      if (! is_entry[i] || ! is_func[i] || outoff + 12 > size)
	continue;
      out[outoff] = 4;
      out[outoff + 1] = 18;
      out[outoff + 2] = 8;
      out[outoff + 3] = 0;
      cuda_link_wr32 (out + outoff + 4, i);
      cuda_link_wr32 (out + outoff + 8, memo[i]);
      outoff += 12;
    }
  if (outoff <= size)
    {
      memset (buf, 0, size);
      memcpy (buf, out, outoff);
    }

done:
  if (outoff > size)
    outoff = 0;
  free (frame);
  free (reg);
  free (is_func);
  free (is_entry);
  free (state);
  free (memo);
  free (edges);
  free (out);
  return outoff;
}

/* Drop EXTERNS records from a per-function .nv.info.  */
static bfd_size_type
cuda_link_filter_externs (bfd_byte *buf, bfd_size_type size)
{
  bfd_byte *out;
  bfd_size_type off = 0, outoff = 0;

  out = bfd_zmalloc (size);
  if (out == NULL)
    return size;
  while (off + 4 <= size)
    {
      unsigned int attr = buf[off + 1];
      bfd_size_type rec = cuda_link_info_rec_len (buf + off, size - off);

      if (rec == 0)
	break;
      if (attr != 15 && outoff + rec <= size)
	{
	  memcpy (out + outoff, buf + off, rec);
	  outoff += rec;
	}
      off += rec;
    }
  memset (buf, 0, size);
  memcpy (buf, out, outoff);
  free (out);
  return outoff;
}

/* Compact away the .debug_frame relocations that were baked into the
   section contents in elfNN_cuda_relocate_section.  */
/* Final chance to drop the .debug_frame relocations that were baked into
   the section: the generic writer keeps its own count while update_relocs
   runs, so compact the section contents here, after they were written but
   before the section headers are emitted.  */
static void
cuda_link_compact_debug_relocs (bfd *abfd, asection *sec,
				Elf_Internal_Shdr *hdr)
{
  struct elf_backend_data *bed = get_elf_backend_data (abfd);
  bfd_size_type entsize = hdr->sh_entsize;
  bfd_size_type count;
  bfd_byte *buf;
  bfd_byte *out;
  bfd_size_type i, kept = 0;
  bool is64 = bed->s->arch_size == 64;

  if (hdr->sh_size == 0 || entsize == 0)
    return;
  count = hdr->sh_size / entsize;
  buf = bfd_malloc (hdr->sh_size);
  out = bfd_malloc (hdr->sh_size);
  if (buf == NULL || out == NULL)
    {
      free (buf);
      free (out);
      return;
    }
  if (! bfd_get_section_contents (abfd, sec, buf, 0, hdr->sh_size))
    {
      free (buf);
      free (out);
      return;
    }
  for (i = 0; i < count; i++)
    {
      bfd_byte *p = buf + i * entsize;
      unsigned long long info = is64
	? ((unsigned long long) cuda_link_rd32 (p + 8)
	   | ((unsigned long long) cuda_link_rd32 (p + 12) << 32))
	: cuda_link_rd32 (p + 4);
      unsigned int type = is64 ? (unsigned int) info : (info & 0xff);
      unsigned int sym = is64 ? (unsigned int) (info >> 32) : (info >> 8);

      if (type == R_CUDA_NONE && sym == 0)
	continue;
      memcpy (out + kept * entsize, p, entsize);
      kept++;
    }
  if (kept != count)
    {
      if (bfd_seek (abfd, hdr->sh_offset, SEEK_SET) != 0
	  || bfd_write (out, kept * entsize, abfd) != kept * entsize)
	_bfd_error_handler
	  /* xgettext:c-format */
	  (_("%pB: warning: cannot compact %s"),
	   abfd, bfd_section_name (sec));
      else
	hdr->sh_size = kept * entsize;
    }
  free (buf);
  free (out);
}

static void
elfNN_cuda_update_relocs (asection *sec,
			  struct bfd_elf_section_reloc_data *reldata)
{
  bfd *abfd;
  struct elf_backend_data *bed;
  bfd_size_type entsize;
  unsigned int count, kept = 0, i;
  bfd_byte *contents;
  bfd_byte *out;
  bool is64;

  if (sec == NULL || reldata == NULL || reldata->hdr == NULL
      || reldata->hdr->contents == NULL || reldata->count == 0)
    return;
  if (bfd_section_name (sec) == NULL
      || strcmp (bfd_section_name (sec), ".debug_frame") != 0)
    return;
  abfd = sec->owner;
  if (abfd == NULL)
    return;
  bed = get_elf_backend_data (abfd);
  is64 = bed->s->arch_size == 64;
  entsize = reldata->hdr->sh_entsize;
  if (entsize == 0)
    return;
  contents = reldata->hdr->contents;
  count = reldata->count;
  out = bfd_malloc ((bfd_size_type) count * entsize);
  if (out == NULL)
    return;
  for (i = 0; i < count; i++)
    {
      bfd_byte *p = contents + i * entsize;
      unsigned long long info = is64
	? ((unsigned long long) cuda_link_rd32 (p + 8)
	   | ((unsigned long long) cuda_link_rd32 (p + 12) << 32))
	: cuda_link_rd32 (p + 4);
      unsigned int type = is64 ? (unsigned int) info : (info & 0xff);
      unsigned int sym = is64 ? (unsigned int) (info >> 32) : (info >> 8);

      if (type == R_CUDA_NONE && sym == 0)
	continue;
      memcpy (out + (bfd_size_type) kept * entsize, p, entsize);
      kept++;
    }
  if (kept != count)
    {
      memcpy (contents, out, (bfd_size_type) kept * entsize);
      reldata->count = kept;
      reldata->hdr->sh_size = kept * entsize;
    }
  free (out);
}

static void
cuda_link_rewrite_section (bfd *abfd, asection *sec, Elf_Internal_Shdr *hdr)
{
  unsigned int i;
  unsigned int nparts = 0;
  bfd_size_type total = 0;
  bfd_size_type size = hdr->sh_size;
  bfd_byte *buf;
  bool changed = false;

  if (! cuda_link_active || sec == NULL || size == 0
      || (hdr->sh_type != SHT_CUDA_INFO
	  && hdr->sh_type != SHT_CUDA_CALLGRAPH
	  && hdr->sh_type != SHT_CUDA_PROTOTYPE
	  && hdr->sh_type != SHT_CUDA_RESOLVED_RELA))
    return;

  for (i = 0; i < cuda_link_nparts; i++)
    {
      struct cuda_link_part *part = &cuda_link_parts[i];

      if (part->osec != sec)
	continue;
      if (part->data == NULL || part->off + part->size > size)
	return;
      nparts++;
      total += part->size;
    }
  if (nparts == 0 || total != size
      || ! cuda_link_build_out_map (abfd))
    return;

  buf = bfd_malloc (size);
  if (buf == NULL)
    return;
  memset (buf, 0, size);
  for (i = 0; i < cuda_link_nparts; i++)
    {
      struct cuda_link_part *part = &cuda_link_parts[i];

      if (part->osec == sec)
	memcpy (buf + part->off, part->data, part->size);
    }

  for (i = 0; i < cuda_link_nparts; i++)
    {
      struct cuda_link_part *part = &cuda_link_parts[i];
      bfd_byte *base;

      if (part->osec != sec)
	continue;
      base = buf + part->off;

      switch (hdr->sh_type)
	{
	case SHT_CUDA_INFO:
	  cuda_link_rewrite_info (base, part->size, part, &changed);
	  break;
	case SHT_CUDA_CALLGRAPH:
	  cuda_link_rewrite_callgraph (base, part->size, part, &changed);
	  break;
	case SHT_CUDA_PROTOTYPE:
	  cuda_link_rewrite_prototypes (base, part->size, part, &changed);
	  break;
	case SHT_CUDA_RESOLVED_RELA:
	  cuda_link_rewrite_resolvedrela (base, part->size, part, &changed);
	  break;
	default:
	  break;
	}
    }

  if (hdr->sh_type == SHT_CUDA_INFO)
    {
      const char *sname = bfd_section_name (sec);

      if (cuda_link_final && sname != NULL && strcmp (sname, ".nv.info") == 0)
	{
	  bfd_size_type n = cuda_link_rebuild_global_info (buf, size);

	  if (n != 0 && n <= size)
	    {
	      size = n;
	      hdr->sh_size = n;
	    }
	  changed = true;
	}
      else if (sname != NULL && strncmp (sname, ".nv.info.", 9) == 0)
	{
	  bfd_size_type n = cuda_link_filter_externs (buf, size);

	  if (n <= size)
	    {
	      size = n;
	      hdr->sh_size = n;
	    }
	  changed = true;
	}
    }

  if (! changed)
    {
      free (buf);
      return;
    }

  if (hdr->contents != NULL)
    memcpy (hdr->contents, buf, size);
  else if (bfd_seek (abfd, hdr->sh_offset, SEEK_SET) != 0
	   || bfd_write (buf, size, abfd) != size)
    _bfd_error_handler
      /* xgettext:c-format */
      (_("%pB: warning: cannot rewrite symbol indices in %s"),
       abfd, bfd_section_name (sec));
  free (buf);
}

static void
cuda_link_reset (void)
{
  unsigned int i;

  for (i = 0; i < cuda_link_nparts; i++)
    {
      long j;

      for (j = 0; j < cuda_link_parts[i].nnames; j++)
	free (cuda_link_parts[i].names[j]);
      free (cuda_link_parts[i].names);
      free (cuda_link_parts[i].data);
    }
  free (cuda_link_parts);
  cuda_link_parts = NULL;
  cuda_link_nparts = cuda_link_parts_alloc = 0;
  for (i = 0; i < cuda_link_noutsyms; i++)
    free ((void *) cuda_link_outsyms[i].name);
  free (cuda_link_outsyms);
  cuda_link_outsyms = NULL;
  cuda_link_noutsyms = cuda_link_outsyms_alloc = 0;
  free (cuda_link_symtab_alloc);
  cuda_link_symtab_alloc = NULL;
  free (cuda_link_strtab_alloc);
  cuda_link_strtab_alloc = NULL;
  free (cuda_saved_vmas);
  cuda_saved_vmas = NULL;
  cuda_saved_vma_count = 0;
  cuda_df_free ();
  cuda_link_active = false;
}

static bool
elfNN_cuda_section_processing (bfd *abfd, Elf_Internal_Shdr *hdr)
{
  asection *sec;

  /* A SHT_REL header without a BFD section is the one created in
     elfNN_cuda_fake_sections.  */
  if (hdr->sh_type == SHT_REL && hdr->bfd_section == NULL
      && (abfd->flags & (EXEC_P | DYNAMIC)) == 0)
    {
      for (sec = abfd->sections; sec != NULL; sec = sec->next)
	{
	  struct cuda_section_info *ci = bfd_section_userdata (sec);

	  if (ci != NULL && ci->magic == CUDA_SECTION_INFO_MAGIC
	      && ci->split_relocs
	      && elf_section_data (sec)->rel.hdr == hdr)
	    return cuda_write_rel_section (abfd, sec, hdr, ci);
	}
      return true;
    }

  sec = hdr->bfd_section;
  if (sec != NULL && &elf_section_data (sec)->this_hdr == hdr)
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

      if (oi == NULL || oi->magic != CUDA_OUTPUT_INFO_MAGIC)
	{
	  oi = bfd_alloc (obfd, sizeof (*oi));
	  if (oi == NULL)
	    return false;
	  bfd_set_usrdata (obfd, oi);
	  oi->magic = CUDA_OUTPUT_INFO_MAGIC;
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

/* Return the function that owns a section, or NULL for a global
   section.  A cubin gives every function its own .text.<func> and
   .nv.info.<func> / .nv.constant<bank>.<func> / .nv.shared.<func>
   sections; relocation sections follow their target.  Only sections
   owned by a function may be discarded by dead-code elimination.  */

static const char *
cuda_section_func_name (const char *name)
{
  const char *p;

  if (name == NULL)
    return NULL;

  /* .rel<target> and .rela<target> belong to the target's function.  */
  if (strncmp (name, ".rela", 5) == 0)
    name += 5;
  else if (strncmp (name, ".rel", 4) == 0)
    name += 4;

  if (strncmp (name, ".text.", 6) == 0)
    p = name + 6;
  else if (strncmp (name, ".nv.info.", 9) == 0)
    p = name + 9;
  else if (strncmp (name, ".nv.shared.", 11) == 0)
    p = name + 11;
  else if (strncmp (name, ".nv.local.", 10) == 0)
    p = name + 10;
  else if (strncmp (name, ".nv.constant", 12) == 0)
    {
      const char *q = name + 12;

      if (*q < '0' || *q > '9')
	return NULL;
      while (*q >= '0' && *q <= '9')
	q++;
      if (*q != '.')
	return NULL;
      p = q + 1;
    }
  else
    return NULL;

  return *p != '\0' ? p : NULL;
}

#ifndef BFD_CUDA_PRUNE_DEFINED
#define BFD_CUDA_PRUNE_DEFINED 1
bool
bfd_cudaNN_prune_unreachable (struct bfd_link_info *info)
{
  struct cuda_func
  {
    asection *text;
    char *name;
    bool live;
  };
  struct cuda_func *funcs = NULL;
  unsigned int nfuncs = 0, alloc = 0, i;
  bfd *sub;
  bool changed;
  struct cuda_symtab
  {
    bfd *abfd;
    asymbol **syms;
    long nsyms;
  } *tabs = NULL;
  unsigned int ntabs = 0, ninputs = 0;

  /* Canonicalize each input's symbol table once.  BFD caches the
     relocation table per section and keeps sym_ptr_ptr values pointing
     into the symbol vector, so the vectors must stay alive for the
     whole link.  One vector per input is bounded; one per function is
     not, which is what this used to allocate.  */
  for (sub = info->input_bfds; sub != NULL; sub = sub->link.next)
    ninputs++;
  if (ninputs != 0)
    {
      tabs = bfd_malloc (ninputs * sizeof (*tabs));
      if (tabs == NULL)
	return false;
    }
  for (sub = info->input_bfds; sub != NULL; sub = sub->link.next)
    {
      long nsyms;
      asymbol **syms = NULL;

      if (bfd_get_flavour (sub) != bfd_target_elf_flavour)
	continue;
      nsyms = bfd_canonicalize_symtab (sub, NULL);
      if (nsyms > 0)
	{
	  syms = bfd_malloc ((bfd_size_type) (nsyms + 1) * sizeof (*syms));
	  if (syms == NULL)
	    return false;
	  nsyms = bfd_canonicalize_symtab (sub, syms);
	  if (nsyms < 0)
	    return false;
	}
      tabs[ntabs].abfd = sub;
      tabs[ntabs].syms = syms;
      tabs[ntabs].nsyms = nsyms;
      ntabs++;
    }

  for (i = 0; i < ntabs; i++)
    {
      asection *sec;
      asymbol **syms = tabs[i].syms;
      long nsyms = tabs[i].nsyms;

      sub = tabs[i].abfd;
      for (sec = sub->sections; sec != NULL; sec = sec->next)
	{
	  const char *name = bfd_section_name (sec);
	  unsigned int idx;

	  if (name == NULL || strncmp (name, ".text.", 6) != 0)
	    continue;
	  if (nfuncs == alloc)
	    {
	      unsigned int n = alloc ? alloc * 2 : 16;
	      struct cuda_func *nf = bfd_malloc (n * sizeof (*nf));

	      if (nf == NULL)
		{
		  /* syms are referenced by the cached reloc table */
		  return false;
		}
	      if (funcs != NULL)
		{
		  memcpy (nf, funcs, nfuncs * sizeof (*nf));
		  free (funcs);
		}
	      funcs = nf;
	      alloc = n;
	    }
	  funcs[nfuncs].text = sec;
	  funcs[nfuncs].name = bfd_malloc (strlen (name + 6) + 1);
	  if (funcs[nfuncs].name != NULL)
	    memcpy (funcs[nfuncs].name, name + 6, strlen (name + 6) + 1);
	  funcs[nfuncs].live = false;
	  idx = elf_section_data (sec)->this_hdr.sh_info & 0xffffffu;
	  if (syms != NULL && idx > 0 && idx <= (unsigned int) nsyms)
	    {
	      elf_symbol_type *es = elf_symbol_from (syms[idx - 1]);

	      if (es != NULL
		  && (es->internal_elf_sym.st_other & STO_CUDA_ENTRY) != 0)
		funcs[nfuncs].live = true;
	    }
	  nfuncs++;
	}
    }

  /* Follow the relocation graph from live text sections.  */
  do
    {
      changed = false;
      for (i = 0; i < nfuncs; i++)
	{
	  asymbol **syms = NULL;
	  arelent **rels;
	  long n, j;
	  unsigned int t;

	  if (!funcs[i].live)
	    continue;
	  sub = funcs[i].text->owner;
	  for (t = 0; t < ntabs; t++)
	    if (tabs[t].abfd == sub)
	      {
		syms = tabs[t].syms;
		break;
	      }
	  n = funcs[i].text->reloc_count;
	  if (n <= 0)
	    continue;
	  rels = bfd_malloc ((bfd_size_type) (n + 1) * sizeof (*rels));
	  if (rels == NULL)
	    return false;
	  n = bfd_canonicalize_reloc (sub, funcs[i].text, rels, syms);
	  for (j = 0; j < n; j++)
	    {
	      asymbol *sym = rels[j]->sym_ptr_ptr != NULL
			     ? *rels[j]->sym_ptr_ptr : NULL;
	      asection *target = sym != NULL ? sym->section : NULL;
	      const char *tname;
	      unsigned int k;

	      tname = target != NULL ? bfd_section_name (target) : NULL;
	      if (tname != NULL && strncmp (tname, ".text.", 6) == 0)
		tname += 6;
	      else if (sym != NULL && sym->name != NULL)
		tname = sym->name;
	      else
		continue;
	      for (k = 0; k < nfuncs; k++)
		if (strcmp (funcs[k].name, tname) == 0)
		  {
		    if (!funcs[k].live)
		      {
			funcs[k].live = true;
			changed = true;
		      }
		    break;
		  }
	    }
	  free (rels);
	}
    }
  while (changed);

  for (i = 0; i < nfuncs; i++)
    if (!funcs[i].live)
      _bfd_error_handler
	/* xgettext:c-format */
	(_("%pB: note: dropping unreachable device function '%s'"),
	 funcs[i].text->owner, funcs[i].name);

  /* Drop dead text, its per-function metadata and relocation sections,
     and debug info (which would otherwise reference removed symbols).  */
  for (sub = info->input_bfds; sub != NULL; sub = sub->link.next)
    {
      asection *sec;

      if (bfd_get_flavour (sub) != bfd_target_elf_flavour)
	continue;
      for (sec = sub->sections; sec != NULL; sec = sec->next)
	{
	  const char *name = bfd_section_name (sec);
	  const char *func;
	  bool dead = false;

	  if (name == NULL)
	    continue;
	  /* .debug_frame is rebuilt for every final link: nvlink keeps it
	     and bakes one relocation per retained function.  */
	  if (strcmp (name, ".debug_frame") == 0
	      || strcmp (name, ".rel.debug_frame") == 0
	      || strcmp (name, ".rela.debug_frame") == 0)
	    continue;
	  if (strncmp (name, ".debug", 6) == 0
	      || strncmp (name, ".rel.debug", 10) == 0
	      || strncmp (name, ".rela.debug", 11) == 0)
	    {
	      sec->flags |= SEC_EXCLUDE;
	      continue;
	    }
	  func = cuda_section_func_name (name);
	  if (func == NULL)
	    continue;
	  for (i = 0; i < nfuncs; i++)
	    if (strcmp (funcs[i].name, func) == 0)
	      {
		dead = !funcs[i].live;
		break;
	      }
	  if (dead)
	    sec->flags |= SEC_EXCLUDE;
	}
    }

  for (i = 0; i < nfuncs; i++)
    free (funcs[i].name);
  free (funcs);
  cuda_gc_active = true;
  return true;
}
#endif /* BFD_CUDA_PRUNE_DEFINED */

/* Apply the recorded RELA bakes to the output .debug_frame bytes.  The
   section was already written, so seek and patch.  */

static void
cuda_df_apply_bakes (bfd *abfd)
{
  asection *dfout;
  bfd_vma df_offset;
  unsigned int i;

  if (cuda_df_nbakes == 0)
    return;
  dfout = bfd_get_section_by_name (abfd, ".debug_frame");
  if (dfout == NULL)
    return;
  df_offset = elf_section_data (dfout)->this_hdr.sh_offset;

  for (i = 0; i < cuda_df_nbakes; i++)
    {
      struct cuda_df_bake *b = &cuda_df_bakes[i];
      bfd_byte buf[8];
      bfd_vma value = b->zero ? 0 : b->df->output_offset + b->addend;

      cuda_link_wr64 (buf, value);
      if (bfd_seek (abfd, df_offset + b->df->output_offset + b->off,
		    SEEK_SET) == 0)
	bfd_write (buf, 8, abfd);
    }
}

static bool
elfNN_cuda_final_write_processing (bfd *abfd)
{
  struct cuda_output_info *oi = bfd_usrdata (abfd);

  if (! _bfd_elf_final_write_processing (abfd))
    return false;

  /* ELF_OSABI_EXACT is deliberately zero so that ABI 8 objects (OSABI
     0x41) are also accepted.  Outputs still carry the CUDA OSABI: it
     gives this target priority over the generic ELF target and is what
     the loader expects.  */
  if (elf_elfheader (abfd)->e_ident[EI_OSABI] == ELFOSABI_NONE)
    elf_elfheader (abfd)->e_ident[EI_OSABI] = ELFOSABI_CUDA;

  /* A linker output starts with a zero e_flags.  Reconstruct the SASS and
     virtual SM fields from the selected architecture and the ABI bits.  */
  /* A linker output has no objcopy-style outsymbols; its .text sh_info
     low bits still name the input symbol index and must be rewritten to
     the output index.  */
  if (bfd_get_outsymbols (abfd) == NULL)
    {
      asection *sec;

      /* Rewrite the symbol indices stored in the metadata sections.
	 They can only be resolved now: the output symbol table is
	 complete, while the section contents were written earlier.  */
      for (sec = abfd->sections; sec != NULL; sec = sec->next)
	{
	  const char *sname = bfd_section_name (sec);

	  if ((sec->flags & SEC_EXCLUDE) != 0)
	    continue;
	  if (sname != NULL
	      && (strcmp (sname, ".rel.debug_frame") == 0
		  || strcmp (sname, ".rela.debug_frame") == 0))
	    cuda_link_compact_debug_relocs
	      (abfd, sec, &elf_section_data (sec)->this_hdr);
	}
      cuda_df_apply_bakes (abfd);
      for (sec = abfd->sections; sec != NULL; sec = sec->next)
	{
	  if ((sec->flags & SEC_EXCLUDE) != 0)
	    continue;
	  cuda_link_rewrite_section (abfd, sec,
				     &elf_section_data (sec)->this_hdr);
	}
      /* The section headers were processed before .symtab existed, so
	 the CUDA sh_link fields could not name it.  Now they can, and
	 the metadata sections have their final indices.  */
      for (sec = abfd->sections; sec != NULL; sec = sec->next)
	{
	  Elf_Internal_Shdr *shdr = &elf_section_data (sec)->this_hdr;
	  const char *sname = bfd_section_name (sec);
	  unsigned int symtab_index = elf_onesymtab (abfd);

	  cuda_fix_section_links (abfd, sec, shdr);
	  /* .symtab may only appear in the section list after the first
	     pass over the headers; set the link explicitly now.  */
	  if (symtab_index != 0
	      && (strncmp (sname, ".text.", 6) == 0
		  || strncmp (sname, ".nv.info", 8) == 0
		  || strcmp (sname, ".nv.callgraph") == 0
		  || strcmp (sname, ".nv.prototype") == 0))
	    shdr->sh_link = symtab_index;
	  /* nvlink writes constant banks as SHT_PROGBITS even when the
	     input used the CUDA-specific section type.  The loader keys on
	     the name and flags, but downstream tools compare the type.  */
	  if (strncmp (sname, ".nv.constant", 12) == 0
	      && shdr->sh_type == SHT_CUDA_CONSTANT)
	    shdr->sh_type = SHT_PROGBITS;
	}
      /* A device module has no host address space: every section is
	 loaded at address zero and symbols are section relative.  Save
	 the link-time vmas for the symbol hook before clearing them.  */
      {
	unsigned int n = elf_numsections (abfd);
	Elf_Internal_Shdr **shdrs = elf_elfsections (abfd);
	unsigned int k;

	free (cuda_saved_vmas);
	cuda_saved_vmas = bfd_malloc (n * sizeof (*cuda_saved_vmas));
	cuda_saved_vma_count = 0;
	if (cuda_saved_vmas != NULL)
	  {
	    for (k = 0; k < n; k++)
	      cuda_saved_vmas[k] = (shdrs != NULL && shdrs[k] != NULL
				    ? shdrs[k]->sh_addr : 0);
	    cuda_saved_vma_count = n;
	  }
      }
      for (sec = abfd->sections; sec != NULL; sec = sec->next)
	elf_section_data (sec)->this_hdr.sh_addr = 0;
      elfNN_cuda_fix_link_entry_indices (abfd);
      for (sec = abfd->sections; sec != NULL; sec = sec->next)
	{
	  unsigned int j;

	  for (j = 0; j < cuda_link_nparts; j++)
	    if (cuda_link_parts[j].is_text
		&& cuda_link_parts[j].osec == sec)
	      {
		Elf_Internal_Shdr *thdr = &elf_section_data (sec)->this_hdr;
		struct cuda_link_part *part = &cuda_link_parts[j];
		unsigned int in_index = part->text_sh_info & 0x00ffffffu;
		unsigned int out_index;

		out_index = cuda_link_out_index
		  (cuda_link_part_sym_name (part, in_index));
		thdr->sh_info
		  = ((part->text_sh_info & 0xff000000u)
		     | ((out_index != 0 ? out_index
			 : (thdr->sh_info & 0x00ffffffu))));
		break;
	      }
	}
    }

  if (oi == NULL || oi->magic != CUDA_OUTPUT_INFO_MAGIC)
    {
      unsigned long mach = bfd_get_mach (abfd);

      if (mach != 0 && mach < 256)
	elf_elfheader (abfd)->e_flags =
	  (elf_elfheader (abfd)->e_flags
	   | (unsigned int) mach
	   | ((unsigned int) mach << EF_CUDA_VIRTUAL_MACH_SHIFT)
	   | EF_CUDA_TEXMODE_UNIFIED
	   | (get_elf_backend_data (abfd)->s->elfclass == ELFCLASS64
	      ? EF_CUDA_64BIT_ADDRESS : 0));
    }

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
      if (oi->e_osabi != 0)
	{
	  elf_elfheader (abfd)->e_ident[EI_OSABI] = oi->e_osabi;
	  elf_elfheader (abfd)->e_ident[EI_ABIVERSION] = oi->e_abiversion;
	}
      if (! cuda_gc_active && ! cuda_preserve_strtab (abfd, oi))
	return false;
    }
  /* nvlink emits no program headers for a cubin and does not set
     SHF_INFO_LINK on relocation sections.  */
  if ((abfd->flags & (EXEC_P | DYNAMIC)) != 0)
    {
      asection *sec;
      Elf_Internal_Ehdr *ehdr = elf_elfheader (abfd);

      ehdr->e_phoff = 0;
      ehdr->e_phnum = 0;
      ehdr->e_phentsize = 0;
      for (sec = abfd->sections; sec != NULL; sec = sec->next)
	{
	  Elf_Internal_Shdr *shdr = &elf_section_data (sec)->this_hdr;
	  if (shdr->sh_type == SHT_REL || shdr->sh_type == SHT_RELA)
	    shdr->sh_flags &= ~(bfd_vma) SHF_INFO_LINK;
	}
    }

  cuda_link_reset ();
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
#define elf_backend_relocate_section	elfNN_cuda_relocate_section
#define elf_backend_write_section	elfNN_cuda_write_section
#define elf_backend_link_output_symbol_hook \
  elfNN_cuda_link_output_symbol_hook
#define elf_backend_merge_symbol_attribute elfNN_cuda_merge_symbol_attribute

/* A cubin may contain both SHT_REL and SHT_RELA sections, even in the
   same file.  A section that only has REL relocations must not be
   turned into a RELA section on the way out, so RELA is not the
   default; the input parser sets use_rela_p when it sees a SHT_RELA
   section.  */
#define elf_backend_may_use_rel_p	1
#define elf_backend_may_use_rela_p	1
#define elf_backend_default_use_rela_p	0

/* Dead-code elimination: nvlink keeps only functions reachable from a
   kernel entry or another reachable function.  The ld emulation calls
   bfd_cudaNN_prune_unreachable for final cubin links; generic
   --gc-sections is not implemented for this target (the pass is
   CUDA-aware: it follows device relocations and function-name
   references that the generic mark phase does not know about).  */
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
#define elf_backend_update_relocs elfNN_cuda_update_relocs
#define elf_backend_final_write_processing \
  elfNN_cuda_final_write_processing

#include "elfNN-target.h"
