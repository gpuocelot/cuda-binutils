/* cuobjdump - dump and extract NVIDIA CUDA binary images.
   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of GNU Binutils.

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

/* cuobjdump reads three kinds of input:

   - a cubin, which is an ELF object with e_machine EM_CUDA;
   - a standalone fatbin container (magic 0xBA55ED50);
   - a host ELF object or executable with .nv_fatbin or __nv_relfatbin
     sections, which hold one or more concatenated fatbin containers.

   The ELF and fatbin formats are handled by the BFD targets elfNN-nvidia
   and nvidia-fatbin; this program walks the containers and formats the
   output.  */

#include "sysdep.h"
#include <stdarg.h>
#include "bfd.h"
#include "safe-ctype.h"
#include "bucomm.h"
#include "libiberty.h"
#include "dis-asm.h"
#include "getopt.h"
#include "elf/common.h"
#include "elf/nvidia.h"
#include "nvidia-fatbin.h"

#define NVIDIA_FATBIN_MAGIC		0xBA55ED50U
#define NVIDIA_FATBIN_WRAPPER_MAGIC	0x466243B1U
#define NVIDIA_LEGACY_FATBIN_MAGIC	0x1EE55A01U

/* Requested actions.  */
#define ACTION_LIST	(1 << 0)
#define ACTION_DUMP_ELF	(1 << 1)
#define ACTION_SECTIONS	(1 << 2)
#define ACTION_SYMBOLS	(1 << 3)
#define ACTION_RELOCS	(1 << 4)
#define ACTION_CONTENTS	(1 << 5)
#define ACTION_SASS	(1 << 6)
#define ACTION_EXTRACT	(1 << 7)
#define ACTION_DUMP_PTX	(1 << 8)
#define ACTION_LIST_PTX	(1 << 9)
#define ACTION_EXTRACT_PTX (1 << 10)
#define ACTION_DUMP_NVVM	(1 << 11)
#define ACTION_WRITE_FATBIN	(1 << 12)

/* An image to store in a container being written.  */

struct write_image
{
  unsigned int kind;		/* FATBIN kind: 1 = PTX, 2 = ELF, 8 = NVVM.  */
  unsigned int sm;
  unsigned int seed;
  char *file;
  bfd_byte *data;
  bfd_size_type size;
};

enum nv_image_kind
{
  NV_IMAGE_CUBIN,
  NV_IMAGE_PTX,
  /* NVVM IR (LTO).  Listable, but its payload uses a proprietary
     container, so it is never decoded here.  */
  NV_IMAGE_NVVM
};

struct nv_image
{
  enum nv_image_kind kind;
  char *origin;			/* Input file name.  */
  char *label;			/* Section name, or "cubin".  */
  unsigned int sm;
  unsigned int bits;
  unsigned int elf_class;
  unsigned int code_version;
  unsigned long long flags;
  unsigned int fatbin_kind;	/* Raw kind word of the fatbin entry.  */
  bfd_size_type declared_size;	/* Payload size reported by the entry.  */
  bfd_byte *data;		/* Payload, owned.  */
  bfd_size_type size;
  unsigned int kind_index;	/* 1-based index among images of this kind.  */
  char *root;			/* Top-level input, used to deduplicate.  */
  char *stem;			/* File name stem for extraction.  */
  bool content_error;		/* Contents exist but cannot be decoded.  */
};

static struct nv_image *images;
static unsigned int num_images;
static unsigned int max_images;

static int actions;
static const char *arch_filter;
static const char *output_dir = ".";
static const char *target_option;
static bool had_error;
static bool ptx_dumped;

/* Images to store in a container being written.  */
static struct write_image *write_images;
static unsigned int num_write_images;
static const char *write_output_name = "out.fatbin";

/* Defined below; used when trimming a stored cubin payload to the size the
   ELF headers declare.  */

static bfd_size_type legacy_elf_size (const bfd_byte *, bfd_size_type);

/* File name stem of ORIGIN: its base name without the extension.  */

static char *
stem_of (const char *origin)
{
  const char *base = lbasename (origin);
  char *stem = xstrdup (base);
  char *dot = strrchr (stem, '.');

  if (dot != NULL && dot != stem)
    *dot = 0;
  return stem;
}

/* Add one image.  ROOT identifies the top-level input and STEM, when
   non-NULL, overrides the extraction file name stem (used for archive
   members).  Images that are byte-identical within one top-level input
   are added once: container scans and .nvFatBinSegment wrappers can
   name the same blob twice.  */

static void
add_image (enum nv_image_kind kind, const char *origin, const char *label,
	   unsigned int sm, unsigned int bits, unsigned int elf_class,
	   unsigned int code_version, unsigned long long flags,
	   const bfd_byte *data, bfd_size_type size,
	   const char *root, const char *stem, bool content_error)
{
  struct nv_image *im;
  bfd_byte *copy;
  unsigned int i;

  for (i = 0; i < num_images; i++)
    if (!content_error && !images[i].content_error
	&& images[i].kind == kind
	&& images[i].size == size
	&& strcmp (images[i].root, root) == 0
	&& (size == 0 || memcmp (images[i].data, data, size) == 0))
      return;

  copy = xmalloc (size > 0 ? size : 1);
  if (size > 0)
    memcpy (copy, data, size);

  if (num_images == max_images)
    {
      max_images = max_images ? max_images * 2 : 16;
      images = xrealloc (images, max_images * sizeof (*images));
    }

  im = &images[num_images++];
  memset (im, 0, sizeof (*im));
  im->kind = kind;
  im->origin = xstrdup (origin);
  im->label = xstrdup (label ? label : "");
  im->sm = sm;
  im->bits = bits;
  im->elf_class = elf_class;
  im->code_version = code_version;
  im->flags = flags;
  im->fatbin_kind = 0;		/* Set by the fatbin reader when relevant.  */
  im->declared_size = 0;
  im->data = copy;
  im->size = size;
  im->root = xstrdup (root);
  im->stem = (stem != NULL ? xstrdup (stem) : stem_of (origin));
  im->content_error = content_error;

  {
    unsigned int n = 0;

    for (i = 0; i < num_images - 1; i++)
      if (images[i].kind == kind
	  && strcmp (images[i].origin, origin) == 0)
	n++;
    im->kind_index = n + 1;
  }
}

/* Little-endian readers.  */

static unsigned int
get16 (const bfd_byte *p)
{
  return ((unsigned int) p[0] | ((unsigned int) p[1] << 8));
}

static unsigned int
get32 (const bfd_byte *p)
{
  return ((unsigned int) p[0]
	  | ((unsigned int) p[1] << 8)
	  | ((unsigned int) p[2] << 16)
	  | ((unsigned int) p[3] << 24));
}

static unsigned long long
get64 (const bfd_byte *p)
{
  return ((unsigned long long) get32 (p)
	  | ((unsigned long long) get32 (p + 4) << 32));
}

/* Fill in the cubin-specific fields of IM from its ELF header.  Returns
   false if DATA does not hold a complete ELF header.  */

static bool
parse_cubin_header (struct nv_image *im)
{
  const bfd_byte *d = im->data;
  bfd_size_type n = im->size;

  if (n < 52 || memcmp (d, "\177ELF", 4) != 0)
    return false;

  im->elf_class = d[EI_CLASS];
  if (im->elf_class != ELFCLASS32 && im->elf_class != ELFCLASS64)
    return false;

  if (im->elf_class == ELFCLASS64)
    {
      if (n < 64)
	return false;
      im->flags = get32 (d + 48);
      im->code_version = get32 (d + 20);
    }
  else
    {
      im->flags = get32 (d + 36);
      im->code_version = get32 (d + 20);
    }

  im->bits = (im->elf_class == ELFCLASS64 ? 64 : 32);
  im->sm = im->flags & EF_CUDA_SASS_MACH;
  if (im->sm == 0)
    im->sm = (im->flags & EF_CUDA_VIRTUAL_MACH) >> EF_CUDA_VIRTUAL_MACH_SHIFT;

  return true;
}

static bool
is_cubin_data (const bfd_byte *data, bfd_size_type size)
{
  if (size < 52 || memcmp (data, "\177ELF", 4) != 0)
    return false;
  if (data[EI_CLASS] != ELFCLASS32 && data[EI_CLASS] != ELFCLASS64)
    return false;
  return get16 (data + 18) == EM_CUDA;
}

/* Bytes of an in-memory BFD.  */

struct memfile
{
  const bfd_byte *data;
  bfd_size_type size;
};

static void *
mem_open (bfd *nbfd ATTRIBUTE_UNUSED, void *closure)
{
  return closure;
}

static file_ptr
mem_pread (bfd *nbfd ATTRIBUTE_UNUSED, void *stream, void *buf,
	   file_ptr nbytes, file_ptr offset)
{
  struct memfile *m = (struct memfile *) stream;

  if (offset < 0 || (bfd_size_type) offset >= m->size)
    return 0;
  if ((bfd_size_type) offset + nbytes > m->size)
    nbytes = m->size - (bfd_size_type) offset;
  memcpy (buf, m->data + offset, nbytes);
  return nbytes;
}

static int
mem_close (bfd *nbfd ATTRIBUTE_UNUSED, void *closure ATTRIBUTE_UNUSED)
{
  return 0;
}

static int
mem_stat (bfd *nbfd ATTRIBUTE_UNUSED, void *stream, struct stat *sb)
{
  memset (sb, 0, sizeof (*sb));
  sb->st_size = ((struct memfile *) stream)->size;
  return 0;
}

static int ATTRIBUTE_PRINTF_3
fprintf_styled (void *stream, enum disassembler_style style ATTRIBUTE_UNUSED,
		const char *format, ...)
{
  va_list args;
  int ret;

  va_start (args, format);
  ret = vfprintf ((FILE *) stream, format, args);
  va_end (args);
  return ret;
}

static bfd *
open_memory_bfd (const char *name, const char *target,
		 const bfd_byte *data, bfd_size_type size,
		 struct memfile *mem)
{
  bfd *abfd;

  mem->data = data;
  mem->size = size;

  abfd = bfd_openr_iovec (name, target, mem_open, mem, mem_pread,
			  mem_close, mem_stat);
  if (abfd == NULL)
    return NULL;

  if (!bfd_check_format (abfd, bfd_object))
    {
      bfd_close (abfd);
      return NULL;
    }
  return abfd;
}

static const char *
cubin_target_name (unsigned int elf_class)
{
  return elf_class == ELFCLASS64 ? "elf64-nvidia" : "elf32-nvidia";
}

/* Return true if DATA holds a plausible new-style fatbin container and
   store its total size in *TOTAL.  */

static bool
valid_fatbin (const bfd_byte *data, bfd_size_type size, bfd_size_type *total)
{
  unsigned int version, header_size;
  unsigned long long fat_size;

  if (size < 16 || get32 (data) != NVIDIA_FATBIN_MAGIC)
    return false;

  version = get16 (data + 4);
  header_size = get16 (data + 6);
  fat_size = get64 (data + 8);

  if (version != 1 || header_size < 16 || (bfd_size_type) header_size > size)
    return false;
  if (fat_size > size - 16)
    return false;
  if (total != NULL)
    *total = 16 + (bfd_size_type) fat_size;
  return true;
}


/* Collect the images of one fatbin container.  */

static void
process_fatbin_blob (const bfd_byte *data, bfd_size_type size,
		     const char *origin, const char *label,
		     const char *root, const char *stem)
{
  struct memfile mem;
  bfd *fb;
  asection *sec;

  if (!valid_fatbin (data, size, NULL))
    {
      non_fatal (_("%s: invalid fatbin container in %s"), origin, label);
      had_error = true;
      return;
    }

  fb = open_memory_bfd (origin, "nvidia-fatbin", data, size, &mem);
  if (fb == NULL)
    {
      non_fatal (_("%s: cannot read fatbin container in %s"),
		 origin, label);
      had_error = true;
      return;
    }

  for (sec = fb->sections; sec != NULL; sec = sec->next)
    {
      struct nvidia_fatbin_entry info;
      bfd_byte *buf;
      enum nv_image_kind kind;
      bfd_size_type len;
      unsigned int sm = 0, bits = 0, elf_class = 0, version = 0;
      unsigned long long flags = 0;
      struct nv_image tmp;

      if (!bfd_nvidia_fatbin_entry_info (sec, &info))
	continue;

      if (info.kind == NVIDIA_FATBIN_KIND_PTX)
	kind = NV_IMAGE_PTX;
      else if (info.kind == NVIDIA_FATBIN_KIND_ELF)
	kind = NV_IMAGE_CUBIN;
      else
	kind = NV_IMAGE_NVVM;
      sm = info.sm;
      bits = info.elf_bits;
      flags = info.flags;

      len = info.size;
      buf = xmalloc (len > 0 ? len : 1);
      if (len > 0 && !bfd_get_section_contents (fb, sec, buf, 0, len))
	{
	  /* The entry is real and stays listable, but its contents cannot
	     be decoded: either an unknown entry kind (NVVM IR, whose
	     payload is a proprietary container) or a codec we do not
	     implement.  The BFD backend has already printed the precise
	     reason (kind or codec) from fatbin_get_section_contents;
	     record that this image is listable but unusable so that
	     actions needing bytes fail closed.  Listing itself succeeds;
	     process_image() sets had_error only when an action actually
	     needs the undecodable bytes.  */
	  free (buf);
	  {
	    unsigned int before = num_images;
	    add_image (kind, origin, sec->name, sm, bits, 0, 0, flags,
		       NULL, 0, root, stem, true);
	    if (num_images > before)
	      {
		images[num_images - 1].fatbin_kind = info.kind;
		images[num_images - 1].declared_size = info.size;
	      }
	  }
	  continue;
	}

      memset (&tmp, 0, sizeof (tmp));
      tmp.data = buf;
      tmp.size = len;
      if (kind == NV_IMAGE_CUBIN && parse_cubin_header (&tmp))
	{
	  elf_class = tmp.elf_class;
	  bits = tmp.bits;
	  version = tmp.code_version;
	  if (tmp.sm != 0)
	    sm = tmp.sm;
	  flags = tmp.flags;
	}
      else if (kind == NV_IMAGE_PTX)
	{
	  /* PTX payloads are NUL terminated; the text is what counts.  */
	  bfd_byte *nul = memchr (buf, 0, len);

	  if (nul != NULL)
	    len = nul - buf;
	}

      /* The stored payload of an uncompressed image is padded to the
	 8-byte boundary.  NVIDIA's tool extracts the ELF's true length,
	 so trim to the size derived from the ELF headers; fall back to
	 the stored payload if the headers do not parse.  The flat-cubin
	 and archive paths are unaffected: they go through BFD sections,
	 which are already trimmed.  */
      if (kind == NV_IMAGE_CUBIN && info.compression == 0
	  && info.payload_offset <= size
	  && info.payload_size <= size - info.payload_offset)
	{
	  const bfd_byte *payload = data + info.payload_offset;
	  bfd_size_type plen = info.payload_size;
	  bfd_size_type elen = legacy_elf_size (payload, plen);

	  if (elen != 0 && elen <= plen)
	    plen = elen;
	  add_image (kind, origin, sec->name, sm, bits, elf_class, version,
		     flags, payload, plen, root, stem, false);
	  free (buf);
	  continue;
	}

      {
	unsigned int before = num_images;
	add_image (kind, origin, sec->name, sm, bits, elf_class, version,
		   flags, buf, len, root, stem, false);
	if (num_images > before)
	  images[num_images - 1].fatbin_kind = info.kind;
      }
      free (buf);
    }

  bfd_close (fb);
}

/* Blobs seen in the current host ELF, used to reconcile the section scan
   with the .nvFatBinSegment wrappers, which point at the same blobs.  */

struct seen_blob
{
  asection *sec;
  bfd_size_type off;
};

static struct seen_blob seen_blobs[256];
static unsigned int num_seen_blobs;

static bool
blob_was_seen (asection *sec, bfd_size_type off)
{
  unsigned int i;

  for (i = 0; i < num_seen_blobs; i++)
    if (seen_blobs[i].sec == sec && seen_blobs[i].off == off)
      return true;

  if (num_seen_blobs < sizeof (seen_blobs) / sizeof (seen_blobs[0]))
    {
      seen_blobs[num_seen_blobs].sec = sec;
      seen_blobs[num_seen_blobs].off = off;
      num_seen_blobs++;
    }
  return false;
}

/* Process a fatbin blob found in SECTION at OFF.  */

static void
process_blob_at (bfd *abfd, asection *sec, bfd_size_type off,
		 const char *origin, const char *root, const char *stem)
{
  bfd_byte *contents;
  bfd_size_type size = bfd_section_size (sec);
  bfd_size_type total;

  if (size == 0 || blob_was_seen (sec, off))
    return;

  contents = xmalloc (size);
  if (!bfd_get_section_contents (abfd, sec, contents, 0, size))
    {
      free (contents);
      return;
    }

  if (off < size && valid_fatbin (contents + off, size - off, &total))
    process_fatbin_blob (contents + off, total, origin, sec->name,
			 root, stem);

  free (contents);
}

/* Old-style CUDA fat containers (__cudaFatCudaBinary).

   The container is ordinary host data: every field is a pointer that is
   an absolute VMA in a linked file, a link-time VMA in a PIE, or zero
   plus a relocation in a relocatable object.  A cubin payload carries no
   length; it is derived from the embedded ELF headers.  See
   nvbinutils/docs/spec-legacy-fatbin.md.  */

#define LEGACY_MAGIC		0x1EE55A01U
#define LEGACY_MAX_ENTRIES	4096
#define LEGACY_MAX_STRING	(1024 * 1024)
#define LEGACY_MAX_IMAGE	(64 * 1024 * 1024)
#define LEGACY_MAX_DEPTH	8

struct legacy_seen
{
  asection *sec;
  bfd_size_type off;
};

static struct legacy_seen legacy_seen[512];
static unsigned int num_legacy_seen;

static asymbol **legacy_syms;
static long legacy_symcount;
static bool legacy_syms_loaded;

static void
legacy_reset (void)
{
  if (legacy_syms != NULL)
    free (legacy_syms);
  legacy_syms = NULL;
  legacy_symcount = 0;
  legacy_syms_loaded = false;
  num_legacy_seen = 0;
}

static void
legacy_load_syms (bfd *abfd)
{
  long bound;

  if (legacy_syms_loaded)
    return;
  legacy_syms_loaded = true;

  bound = bfd_get_symtab_upper_bound (abfd);
  if (bound <= 0)
    return;

  legacy_syms = xmalloc (bound);
  legacy_symcount = bfd_canonicalize_symtab (abfd, legacy_syms);
  if (legacy_symcount < 0)
    {
      free (legacy_syms);
      legacy_syms = NULL;
      legacy_symcount = 0;
    }
}

/* Find a relocation at OFFSET in SEC, if the object has one.  */

static bool
legacy_reloc_at (bfd *abfd, asection *sec, bfd_size_type offset,
		 asymbol **sym_out, bfd_vma *addend_out)
{
  bfd_size_type upper;
  arelent **relpp;
  long n, i;

  legacy_load_syms (abfd);
  if (legacy_syms == NULL)
    return false;

  upper = bfd_get_reloc_upper_bound (abfd, sec);
  if (upper <= 0)
    return false;

  relpp = xmalloc (upper);
  n = bfd_canonicalize_reloc (abfd, sec, relpp, legacy_syms);
  for (i = 0; i < n; i++)
    if (relpp[i]->address == offset)
      {
	*sym_out = *relpp[i]->sym_ptr_ptr;
	*addend_out = relpp[i]->addend;
	free (relpp);
	return true;
      }

  free (relpp);
  return false;
}

/* Resolve the pointer stored at OFFSET in SEC to a section with file
   contents and a section-relative offset.  */

static bool
legacy_resolve (bfd *abfd, asection *sec, bfd_size_type offset,
		asection **tsec_out, bfd_size_type *toff_out)
{
  asymbol *sym;
  bfd_vma addend;

  if (legacy_reloc_at (abfd, sec, offset, &sym, &addend))
    {
      long long value;
      asection *s;

      s = sym->section;
      value = (long long) sym->value + (long long) addend;
      if (s == NULL || (s->flags & SEC_HAS_CONTENTS) == 0
	  || value < 0
	  || (bfd_size_type) value >= bfd_section_size (s))
	return false;
      *tsec_out = s;
      *toff_out = (bfd_size_type) value;
      return true;
    }

  {
    bfd_byte b[8];
    int ptr_size = bfd_get_arch_size (abfd) / 8;
    bfd_vma value;
    asection *s;

    if (offset + ptr_size > bfd_section_size (sec))
      return false;
    if (!bfd_get_section_contents (abfd, sec, b, offset, ptr_size))
      return false;
    value = (ptr_size == 8 ? get64 (b) : get32 (b));
    if (value == 0)
      /* Relocated by the dynamic loader; there is no static target.  */
      return false;

    for (s = abfd->sections; s != NULL; s = s->next)
      if ((s->flags & SEC_HAS_CONTENTS) != 0
	  && value >= bfd_section_vma (s)
	  && value - bfd_section_vma (s) < bfd_section_size (s))
	{
	  *tsec_out = s;
	  *toff_out = value - bfd_section_vma (s);
	  return true;
	}
  }
  return false;
}

/* True if the pointer field at OFFSET in SEC is a NULL terminator (and
   not a relocated zero).  */

static bool
legacy_field_is_null (bfd *abfd, asection *sec, bfd_size_type offset)
{
  asymbol *sym;
  bfd_vma addend;
  bfd_byte b[8];
  int ptr_size = bfd_get_arch_size (abfd) / 8;

  if (legacy_reloc_at (abfd, sec, offset, &sym, &addend))
    return false;
  if (offset + ptr_size > bfd_section_size (sec)
      || !bfd_get_section_contents (abfd, sec, b, offset, ptr_size))
    return true;
  return (ptr_size == 8 ? get64 (b) : get32 (b)) == 0;
}

/* Read a NUL-terminated string addressed by the pointer at OFFSET.  */

static char *
legacy_string (bfd *abfd, asection *sec, bfd_size_type offset)
{
  asection *tsec;
  bfd_size_type toff, avail, i;
  bfd_byte *buf;
  char *result;

  if (!legacy_resolve (abfd, sec, offset, &tsec, &toff))
    return NULL;

  avail = bfd_section_size (tsec) - toff;
  if (avail > LEGACY_MAX_STRING)
    avail = LEGACY_MAX_STRING;
  if (avail == 0)
    return NULL;

  buf = xmalloc (avail);
  if (!bfd_get_section_contents (abfd, tsec, buf, toff, avail))
    {
      free (buf);
      return NULL;
    }

  for (i = 0; i < avail; i++)
    if (buf[i] == 0)
      break;
  if (i == avail)
    {
      free (buf);
      return NULL;
    }

  result = xmalloc (i + 1);
  memcpy (result, buf, i);
  result[i] = 0;
  free (buf);
  return result;
}

/* Size of an in-memory ELF image derived from its headers, or 0.  */

static bfd_size_type
legacy_elf_size (const bfd_byte *d, bfd_size_type n)
{
  bool is64;
  bfd_size_type end, phoff, shoff;
  unsigned int ehsize, phentsize, phnum, shentsize, shnum, i;

  if (n < 52 || memcmp (d, "\177ELF", 4) != 0)
    return 0;
  if (d[4] != ELFCLASS32 && d[4] != ELFCLASS64)
    return 0;

  is64 = d[4] == ELFCLASS64;
  if (is64)
    {
      if (n < 64)
	return 0;
      phoff = get64 (d + 32);
      shoff = get64 (d + 40);
      ehsize = get16 (d + 52);
      phentsize = get16 (d + 54);
      phnum = get16 (d + 56);
      shentsize = get16 (d + 58);
      shnum = get16 (d + 60);
    }
  else
    {
      phoff = get32 (d + 28);
      shoff = get32 (d + 32);
      ehsize = get16 (d + 40);
      phentsize = get16 (d + 42);
      phnum = get16 (d + 44);
      shentsize = get16 (d + 46);
      shnum = get16 (d + 48);
    }

  end = ehsize;

  if (phnum != 0 && phentsize >= (is64 ? 56U : 32U))
    {
      end = phoff + (bfd_size_type) phentsize * phnum > end
	? phoff + (bfd_size_type) phentsize * phnum : end;
      for (i = 0; i < phnum && i < LEGACY_MAX_ENTRIES; i++)
	{
	  bfd_size_type o = phoff + (bfd_size_type) i * phentsize;
	  bfd_size_type p_offset, p_filesz;

	  if (o + (is64 ? 56 : 32) > n)
	    return 0;
	  if (is64)
	    {
	      p_offset = get64 (d + o + 8);
	      p_filesz = get64 (d + o + 32);
	    }
	  else
	    {
	      p_offset = get32 (d + o + 4);
	      p_filesz = get32 (d + o + 16);
	    }
	  if (p_offset + p_filesz > end)
	    end = p_offset + p_filesz;
	}
    }

  if (shnum != 0 && shentsize >= (is64 ? 64U : 40U))
    {
      end = shoff + (bfd_size_type) shentsize * shnum > end
	? shoff + (bfd_size_type) shentsize * shnum : end;
      for (i = 0; i < shnum && i < LEGACY_MAX_ENTRIES; i++)
	{
	  bfd_size_type o = shoff + (bfd_size_type) i * shentsize;
	  unsigned int sh_type;
	  bfd_size_type sh_offset, sh_size;

	  if (o + (is64 ? 64 : 40) > n)
	    return 0;
	  sh_type = get32 (d + o + 4);
	  if (is64)
	    {
	      sh_offset = get64 (d + o + 24);
	      sh_size = get64 (d + o + 32);
	    }
	  else
	    {
	      sh_offset = get32 (d + o + 16);
	      sh_size = get32 (d + o + 20);
	    }
	  if (sh_type != SHT_NOBITS && sh_offset + sh_size > end)
	    end = sh_offset + sh_size;
	}
    }

  if (end == 0 || end > n)
    return 0;
  return end;
}

/* SM number from a profile name such as "sm_20" or "compute_13".  */

static unsigned int
legacy_profile_sm (const char *profile)
{
  const char *p = profile;
  unsigned int value = 0;
  bool seen = false;

  if (p == NULL)
    return 0;
  while (*p != 0)
    {
      if (*p >= '0' && *p <= '9')
	{
	  seen = true;
	  value = value * 10 + (*p - '0');
	  if (value > 1000)
	    return 0;
	}
      else if (seen)
	break;
      p++;
    }
  return seen ? value : 0;
}

/* Add a cubin addressed by the pointer at OFFSET in SEC.  */

static void
legacy_add_cubin (bfd *abfd, asection *sec, bfd_size_type offset,
		  const char *profile, const char *origin,
		  const char *root, const char *stem)
{
  asection *tsec;
  bfd_size_type toff, avail, size;
  bfd_byte *buf;
  struct nv_image tmp;

  if (!legacy_resolve (abfd, sec, offset, &tsec, &toff))
    {
      non_fatal (_("%s: legacy cubin pointer does not resolve"), origin);
      return;
    }

  avail = bfd_section_size (tsec) - toff;
  if (avail > LEGACY_MAX_IMAGE)
    avail = LEGACY_MAX_IMAGE;
  if (avail < 64)
    return;

  buf = xmalloc (avail);
  if (!bfd_get_section_contents (abfd, tsec, buf, toff, avail))
    {
      free (buf);
      return;
    }

  if (get16 (buf + 18) != EM_CUDA)
    {
      non_fatal (_("%s: legacy cubin is not a CUDA ELF object"), origin);
      free (buf);
      return;
    }

  size = legacy_elf_size (buf, avail);
  if (size == 0)
    {
      non_fatal (_("%s: legacy cubin has no usable ELF headers"), origin);
      free (buf);
      return;
    }

  memset (&tmp, 0, sizeof (tmp));
  tmp.data = buf;
  tmp.size = size;
  if (!parse_cubin_header (&tmp))
    {
      free (buf);
      return;
    }

  add_image (NV_IMAGE_CUBIN, origin,
	     profile != NULL ? profile : "legacy cubin",
	     tmp.sm != 0 ? tmp.sm : legacy_profile_sm (profile),
	     tmp.bits, tmp.elf_class, tmp.code_version, tmp.flags,
	     buf, size, root, stem, false);
  free (buf);
}

/* Add a PTX image addressed by the pointer at OFFSET in SEC.  */

static void
legacy_add_ptx (bfd *abfd, asection *sec, bfd_size_type offset,
		const char *profile, const char *origin,
		const char *root, const char *stem)
{
  char *text = legacy_string (abfd, sec, offset);

  if (text == NULL)
    {
      non_fatal (_("%s: legacy PTX pointer does not resolve"), origin);
      return;
    }

  add_image (NV_IMAGE_PTX, origin,
	     profile != NULL ? profile : "legacy ptx",
	     legacy_profile_sm (profile), 0, 0, 0, 0,
	     (const bfd_byte *) text, strlen (text), root, stem, false);
  free (text);
}

/* Walk an array of {name, payload} pairs terminated by a NULL payload.  */

static void
legacy_walk_array (bfd *abfd, asection *sec, bfd_size_type field_off,
		   bool is_ptx, const char *origin,
		   const char *root, const char *stem)
{
  int ptr_size = bfd_get_arch_size (abfd) / 8;
  asection *asec;
  bfd_size_type aoff;
  unsigned int i;

  if (!legacy_resolve (abfd, sec, field_off, &asec, &aoff))
    return;

  for (i = 0; i < LEGACY_MAX_ENTRIES; i++)
    {
      bfd_size_type entry = aoff + (bfd_size_type) i * 2 * ptr_size;
      char *profile;

      if (entry + 2 * ptr_size > bfd_section_size (asec))
	break;
      if (legacy_field_is_null (abfd, asec, entry + ptr_size))
	break;

      profile = legacy_string (abfd, asec, entry);
      if (is_ptx)
	legacy_add_ptx (abfd, asec, entry + ptr_size, profile, origin,
			root, stem);
      else
	legacy_add_cubin (abfd, asec, entry + ptr_size, profile, origin,
			  root, stem);
      free (profile);
    }
}

/* Report the debug file names of a v1-v3 container.  */

static void
legacy_report_debug_array (bfd *abfd, asection *sec, bfd_size_type field_off,
			   const char *origin)
{
  int ptr_size = bfd_get_arch_size (abfd) / 8;
  asection *asec;
  bfd_size_type aoff;
  unsigned int i;

  if (!legacy_resolve (abfd, sec, field_off, &asec, &aoff))
    return;

  for (i = 0; i < LEGACY_MAX_ENTRIES; i++)
    {
      bfd_size_type entry = aoff + (bfd_size_type) i * 2 * ptr_size;
      char *name;

      if (entry + 2 * ptr_size > bfd_section_size (asec))
	break;
      if (legacy_field_is_null (abfd, asec, entry + ptr_size))
	break;

      name = legacy_string (abfd, asec, entry + ptr_size);
      if (name != NULL)
	{
	  printf (_("%s: legacy debug information: %s\n"), origin, name);
	  free (name);
	}
    }
}

/* Walk a v4 linked list of {profile, payload, next, u32 size}.  */

static void
legacy_walk_v4_list (bfd *abfd, asection *sec, bfd_size_type list_off,
		     bool is_elf, const char *origin,
		     const char *root, const char *stem)
{
  int ptr_size = bfd_get_arch_size (abfd) / 8;
  asection *node_sec;
  bfd_size_type node_off;
  unsigned int i;

  if (!legacy_resolve (abfd, sec, list_off, &node_sec, &node_off))
    return;

  for (i = 0; i < LEGACY_MAX_ENTRIES; i++)
    {
      bfd_size_type field = node_off + 2 * ptr_size;
      char *profile;
      asection *next_sec;
      bfd_size_type next_off;

      if (node_off + 3 * ptr_size + 4 > bfd_section_size (node_sec))
	break;

      profile = legacy_string (abfd, node_sec, node_off);
      if (is_elf)
	{
	  bfd_byte b[4];
	  bfd_size_type size;
	  asection *esec;
	  bfd_size_type eoff;
	  bfd_byte *buf;
	  struct nv_image tmp;

	  if (!bfd_get_section_contents (abfd, node_sec, b, node_off + 3 * ptr_size, 4))
	    break;
	  size = get32 (b);
	  if (size > LEGACY_MAX_IMAGE)
	    size = 0;
	  if (size != 0
	      && legacy_resolve (abfd, node_sec, node_off + ptr_size,
				 &esec, &eoff)
	      && eoff + size <= bfd_section_size (esec))
	    {
	      buf = xmalloc (size);
	      if (bfd_get_section_contents (abfd, esec, buf, eoff, size)
		  && size >= 64
		  && get16 (buf + 18) == EM_CUDA)
		{
		  memset (&tmp, 0, sizeof (tmp));
		  tmp.data = buf;
		  tmp.size = size;
		  if (parse_cubin_header (&tmp))
		    add_image (NV_IMAGE_CUBIN, origin,
			       profile != NULL ? profile : "legacy elf",
			       tmp.sm, tmp.bits, tmp.elf_class,
			       tmp.code_version, tmp.flags, buf, size,
			       root, stem, false);
		}
	      free (buf);
	    }
	}
      else
	{
	  char *name = legacy_string (abfd, node_sec, node_off + ptr_size);

	  if (name != NULL)
	    {
	      printf (_("%s: legacy debug information: %s\n"), origin, name);
	      free (name);
	    }
	}
      free (profile);

      if (legacy_field_is_null (abfd, node_sec, field))
	break;
      if (!legacy_resolve (abfd, node_sec, field, &next_sec, &next_off))
	break;
      node_sec = next_sec;
      node_off = next_off;
    }
}

/* Process a __cudaFatCudaBinary at OFFSET in SEC.  */

static void
process_legacy_at (bfd *abfd, asection *sec, bfd_size_type off,
		   const char *origin, const char *root, const char *stem,
		   unsigned int depth)
{
  int ptr_size = bfd_get_arch_size (abfd) / 8;
  bfd_size_type size = bfd_section_size (sec);
  bfd_byte b[8];
  unsigned long long version;
  bfd_size_type need;
  unsigned int i;

  if (depth > LEGACY_MAX_DEPTH)
    return;

  for (i = 0; i < num_legacy_seen; i++)
    if (legacy_seen[i].sec == sec && legacy_seen[i].off == off)
      return;
  if (num_legacy_seen < sizeof (legacy_seen) / sizeof (legacy_seen[0]))
    {
      legacy_seen[num_legacy_seen].sec = sec;
      legacy_seen[num_legacy_seen].off = off;
      num_legacy_seen++;
    }

  if (off + 2 * ptr_size > size
      || !bfd_get_section_contents (abfd, sec, b, off + ptr_size, ptr_size))
    return;
  version = (ptr_size == 8 ? get64 (b) : get32 (b));
  if (version < 1 || version > 4)
    return;

  need = (version >= 4 ? 16U : version >= 3 ? 11U
	  : version >= 2 ? 10U : 9U) * ptr_size
    + (version == 2 ? 8 : 0);
  if (off + need > size)
    {
      non_fatal (_("%s: truncated legacy fatbin container"), origin);
      return;
    }

  legacy_walk_array (abfd, sec, off + 6 * ptr_size, true, origin, root, stem);
  legacy_walk_array (abfd, sec, off + 7 * ptr_size, false, origin, root, stem);

  if (version >= 4)
    {
      legacy_walk_v4_list (abfd, sec, off + 8 * ptr_size, false, origin,
			   root, stem);
      legacy_walk_v4_list (abfd, sec, off + 15 * ptr_size, true, origin,
			   root, stem);
    }
  else
    legacy_report_debug_array (abfd, sec, off + 8 * ptr_size, origin);

  if (version >= 3)
    {
      asection *dsec;
      bfd_size_type doff;

      if (legacy_resolve (abfd, sec, off + 13 * ptr_size, &dsec, &doff))
	process_legacy_at (abfd, dsec, doff, origin, root, stem, depth + 1);
    }
}

/* Host ELF: scan .nv_fatbin and __nv_relfatbin for containers, and use
   .nvFatBinSegment wrappers as a cross-check.  */

static void
process_host_elf (bfd *abfd, const char *origin, const char *root,
		  const char *stem)
{
  asection *sec;
  int ptr_size = (bfd_get_arch_size (abfd) == 64 ? 8 : 4);

  num_seen_blobs = 0;
  legacy_reset ();

  for (sec = abfd->sections; sec != NULL; sec = sec->next)
    {
      bfd_size_type size;
      bfd_byte *contents;
      bfd_size_type off;

      if (strcmp (sec->name, ".nv_fatbin") != 0
	  && strcmp (sec->name, "__nv_relfatbin") != 0)
	continue;

      size = bfd_section_size (sec);
      if (size < 16)
	continue;
      contents = xmalloc (size);
      if (!bfd_get_section_contents (abfd, sec, contents, 0, size))
	{
	  free (contents);
	  continue;
	}

      for (off = 0; off + 16 <= size; off += 4)
	{
	  bfd_size_type total;

	  if (get32 (contents + off) != NVIDIA_FATBIN_MAGIC)
	    continue;
	  if (!valid_fatbin (contents + off, size - off, &total))
	    continue;
	  if (!blob_was_seen (sec, off))
	    process_fatbin_blob (contents + off, total, origin, sec->name,
				 root, stem);
	  off += (total > 0 ? total - 4 : 0);
	}

      free (contents);
    }

  /* The wrappers are advisory: in relocatable objects and shared
     libraries the pointer is frequently relocated or still zero in the
     file.  Only follow one that resolves to file contents.  */
  for (sec = abfd->sections; sec != NULL; sec = sec->next)
    {
      bfd_size_type size, off;
      bfd_byte *contents;
      bfd_size_type rec_size = 8 + 2 * ptr_size;

      if (strcmp (sec->name, ".nvFatBinSegment") != 0)
	continue;

      size = bfd_section_size (sec);
      if (size < rec_size)
	continue;
      contents = xmalloc (size);
      if (!bfd_get_section_contents (abfd, sec, contents, 0, size))
	{
	  free (contents);
	  continue;
	}

      for (off = 0; off + rec_size <= size; off += rec_size)
	{
	  unsigned long long vma;
	  asection *target;

	  if (get32 (contents + off) != NVIDIA_FATBIN_WRAPPER_MAGIC)
	    continue;
	  vma = (ptr_size == 8
		 ? get64 (contents + off + 8)
		 : get32 (contents + off + 8));
	  if (vma == 0)
	    continue;

	  for (target = abfd->sections; target != NULL; target = target->next)
	    if ((target->flags & SEC_HAS_CONTENTS) != 0
		&& bfd_section_vma (target) != 0
		&& vma >= bfd_section_vma (target)
		&& vma - bfd_section_vma (target) < bfd_section_size (target))
	      {
		process_blob_at (abfd, target,
				 vma - bfd_section_vma (target), origin,
				 root, stem);
		break;
	      }
	}

      free (contents);
    }

  /* Old-style containers are plain data structures with host pointers;
     scan every section that has file contents for the magic.  */
  for (sec = abfd->sections; sec != NULL; sec = sec->next)
    {
      bfd_size_type size, off;
      bfd_byte *contents;

      if ((sec->flags & SEC_HAS_CONTENTS) == 0)
	continue;
      size = bfd_section_size (sec);
      if (size < (bfd_size_type) (2 * ptr_size))
	continue;

      contents = xmalloc (size);
      if (!bfd_get_section_contents (abfd, sec, contents, 0, size))
	{
	  free (contents);
	  continue;
	}

      for (off = 0; off + 2 * ptr_size <= size; off += ptr_size)
	if (get32 (contents + off) == LEGACY_MAGIC)
	  process_legacy_at (abfd, sec, off, origin, root, stem, 0);

      free (contents);
    }
}

/* Print the fatbin banner that precedes an image.  */

static void
print_banner (const struct nv_image *im)
{
  printf (_("Fatbin %s code:\n"),
	  im->kind == NV_IMAGE_CUBIN ? "elf"
	  : im->kind == NV_IMAGE_PTX ? "ptx"
	  : im->fatbin_kind == 8 ? "nvvm" : "unknown");
  printf ("================\n");
  if (im->sm != 0)
    printf (_("arch = sm_%u\n"), im->sm);
  if (im->code_version != 0)
    printf (_("code version = [%u,%u]\n"),
	    im->code_version / 10, im->code_version % 10);
  if (im->bits != 0)
    printf (_("compile_size = %ubit\n"), im->bits);
  if (im->kind == NV_IMAGE_NVVM)
    printf (_("kind = %u, LLVM bitcode = %llu bytes\n"),
	    im->fatbin_kind,
	    (unsigned long long) (im->declared_size != 0
				  ? im->declared_size : im->size));
  printf ("\n");
}

/* Dump section headers.  */

static void
dump_section_headers (bfd *abfd)
{
  asection *sec;
  unsigned int i;

  printf (_("Sections:\n"));
  printf (_("Idx Name                  Size      VMA               File off  Algn\n"));

  for (sec = abfd->sections, i = 0; sec != NULL; sec = sec->next, i++)
    printf ("%3u %-20s %08llx  %016llx  %08llx  %2u\n",
	    i, sec->name,
	    (unsigned long long) bfd_section_size (sec),
	    (unsigned long long) bfd_section_vma (sec),
	    (unsigned long long) sec->filepos,
	    sec->alignment_power);
}

static void
dump_symbols (bfd *abfd)
{
  asymbol **syms;
  long count, i;

  count = bfd_get_symtab_upper_bound (abfd);
  if (count <= 0)
    {
      printf (_("no symbols\n"));
      return;
    }
  syms = xmalloc (count);
  count = bfd_canonicalize_symtab (abfd, syms);

  printf (_("SYMBOL TABLE:\n"));
  for (i = 0; i < count; i++)
    {
      asymbol *sym = syms[i];
      const char *name = sym->name ? sym->name : "";

      printf ("%016llx %-5s %-6s %s\n",
	      (unsigned long long) sym->value,
	      (sym->flags & BSF_LOCAL) ? "l" :
	      (sym->flags & BSF_GLOBAL) ? "g" : " ",
	      (sym->flags & BSF_FUNCTION) ? "FUNC" :
	      (sym->flags & BSF_OBJECT) ? "OBJECT" : "NOTYPE",
	      name);
    }
  free (syms);
}

static void
dump_relocs (bfd *abfd)
{
  asection *sec;
  asymbol **syms;
  long symcount;

  symcount = bfd_get_symtab_upper_bound (abfd);
  if (symcount <= 0)
    return;
  syms = xmalloc (symcount);
  symcount = bfd_canonicalize_symtab (abfd, syms);

  for (sec = abfd->sections; sec != NULL; sec = sec->next)
    {
      arelent **relpp;
      long relcount, i;
      bfd_size_type upper;

      if ((sec->flags & SEC_RELOC) == 0)
	continue;

      upper = bfd_get_reloc_upper_bound (abfd, sec);
      if (upper <= 0)
	continue;
      relpp = xmalloc (upper);
      relcount = bfd_canonicalize_reloc (abfd, sec, relpp, syms);
      if (relcount <= 0)
	{
	  free (relpp);
	  continue;
	}

      printf (_("\nRELOCATION RECORDS FOR [%s]:\n"), sec->name);
      printf (_("OFFSET   TYPE              VALUE\n"));
      for (i = 0; i < relcount; i++)
	{
	  arelent *r = relpp[i];
	  const char *name = (r->sym_ptr_ptr != NULL && *r->sym_ptr_ptr != NULL
			      && (*r->sym_ptr_ptr)->name != NULL
			      ? (*r->sym_ptr_ptr)->name : "*unknown*");

	  printf ("%08llx %-17s %s",
		  (unsigned long long) r->address,
		  r->howto != NULL ? r->howto->name : "UNKNOWN", name);
	  if (r->addend != 0)
	    {
	      /* Print the addend the way objdump does; it matters for
		 relocatable objects, where an undefined symbol plus a
		 non-zero addend is the common case.  */
	      bfd_signed_vma addend = r->addend;
	      if (addend > 0)
		printf ("+0x%llx", (unsigned long long) addend);
	      else
		printf ("-0x%llx", (unsigned long long) -addend);
	    }
	  putchar ('\n');
	}
      free (relpp);
    }
  free (syms);
}

static void
dump_contents (bfd *abfd)
{
  asection *sec;

  for (sec = abfd->sections; sec != NULL; sec = sec->next)
    {
      bfd_size_type size = bfd_section_size (sec);
      bfd_byte *buf;
      bfd_size_type off;

      if (size == 0 || (sec->flags & SEC_HAS_CONTENTS) == 0)
	continue;
      buf = xmalloc (size);
      if (!bfd_get_section_contents (abfd, sec, buf, 0, size))
	{
	  free (buf);
	  continue;
	}

      printf (_("\nContents of section %s:\n"), sec->name);
      for (off = 0; off < size; off += 16)
	{
	  bfd_size_type i, n = size - off;
	  unsigned long long addr = bfd_section_vma (sec) + off;

	  if (n > 16)
	    n = 16;
	  printf (" %08llx ", addr);
	  for (i = 0; i < 16; i++)
	    {
	      if (i < n)
		printf ("%02x", buf[off + i]);
	      else
		printf ("  ");
	      if (i == 7)
		putchar (' ');
	    }
	  printf ("  ");
	  for (i = 0; i < n; i++)
	    {
	      unsigned char c = buf[off + i];
	      putchar (ISPRINT (c) ? c : '.');
	    }
	  putchar ('\n');
	}
      free (buf);
    }
}

/* The read callback used by the disassembler works on INFO->buffer.  */

static void
dump_sass (const struct nv_image *im)
{
  struct memfile mem;
  bfd *abfd;
  asymbol **syms;
  long symcount, i;
  disassembler_ftype disassemble_fn;
  unsigned int insn_width;

  abfd = open_memory_bfd (im->origin,
			  cubin_target_name (im->elf_class ? im->elf_class
					     : ELFCLASS32),
			  im->data, im->size, &mem);
  if (abfd == NULL)
    {
      non_fatal (_("%s: cannot open cubin"), im->origin);
      return;
    }

  disassemble_fn = disassembler (bfd_get_arch (abfd), bfd_big_endian (abfd),
				 bfd_get_mach (abfd), abfd);
  if (disassemble_fn == NULL)
    {
      non_fatal (_("%s: no disassembler for machine %s"),
		 im->origin, bfd_printable_arch_mach (bfd_get_arch (abfd), 0));
      bfd_close (abfd);
      return;
    }

  if (bfd_get_mach (abfd) >= 90)
    {
      static bool warned;

      if (!warned)
	{
	  non_fatal (_("SASS for sm_%u and newer is decoded with the "
		       "Ampere tables; output is best effort"),
		     (unsigned int) bfd_get_mach (abfd));
	  warned = true;
	}
    }

  symcount = bfd_get_symtab_upper_bound (abfd);
  syms = NULL;
  if (symcount > 0)
    {
      syms = xmalloc (symcount);
      symcount = bfd_canonicalize_symtab (abfd, syms);
    }

  insn_width = (bfd_get_mach (abfd) >= 70 ? 16 : 8);

  printf (_("code for sm_%u\n"), (unsigned int) bfd_get_mach (abfd));

  for (i = 0; i < symcount; i++)
    {
      asymbol *sym = syms[i];
      asection *sec = sym->section;
      bfd_byte *buf;
      bfd_size_type size, off;
      disassemble_info info;

      if ((sym->flags & BSF_FUNCTION) == 0
	  || sec == NULL
	  || strncmp (sec->name, ".text", 5) != 0
	  || (sec->flags & SEC_HAS_CONTENTS) == 0)
	continue;

      size = bfd_section_size (sec);
      if (size < (bfd_size_type) insn_width)
	continue;
      buf = xmalloc (size);
      if (!bfd_get_section_contents (abfd, sec, buf, 0, size))
	{
	  free (buf);
	  continue;
	}

      printf ("\tFunction : %s\n", sym->name ? sym->name : "");

      init_disassemble_info (&info, stdout,
			     (fprintf_ftype) fprintf,
			     (fprintf_styled_ftype) fprintf_styled);
      info.arch = bfd_get_arch (abfd);
      info.mach = bfd_get_mach (abfd);
      info.endian = info.display_endian = BFD_ENDIAN_LITTLE;
      info.buffer = buf;
      info.buffer_length = size;
      info.read_memory_func = buffer_read_memory;
      info.memory_error_func = perror_memory;
      info.print_address_func = generic_print_address;
      info.application_data = NULL;
      info.disassembler_options = NULL;
      info.disassembler_needs_relocs = false;

      for (off = 0; off + insn_width <= size; off += insn_width)
	{
	  int n;

	  printf ("            /*%04llx*/ ", (unsigned long long) off);
	  n = (*disassemble_fn) (off, &info);
	  if (n <= 0)
	    break;
	  printf (";\n");
	}

      free (buf);
    }

  free (syms);
  bfd_close (abfd);
}

/* Write one image to OUTPUT_DIR.  */

static void
extract_image (const struct nv_image *im)
{
  char *path;
  const char *ext;
  FILE *f;

  ext = (im->kind == NV_IMAGE_CUBIN ? "cubin"
	 : im->kind == NV_IMAGE_NVVM ? "bc" : "ptx");
  path = xmalloc (strlen (output_dir) + strlen (im->stem) + 64);
  /* Archive members use "<archive>.<member>.<n>.sm_NN.<ext>", so that
     two members with the same base name do not collide.  */
  sprintf (path, "%s/%s.%u.sm_%u.%s", output_dir, im->stem,
	   im->kind_index, im->sm, ext);

  f = fopen (path, "wb");
  if (f == NULL)
    {
      non_fatal (_("%s: cannot create %s"), program_name, path);
      free (path);
      return;
    }

  if (im->size > 0 && fwrite (im->data, 1, im->size, f) != im->size)
    non_fatal (_("%s: write error on %s"), program_name, path);
  fclose (f);
  printf (_("%s: wrote %s\n"), program_name, path);

  free (path);
}

static void
process_image (const struct nv_image *im)
{
  struct memfile mem;
  bfd *abfd;

  if (arch_filter != NULL)
    {
      unsigned int want;

      if (sscanf (arch_filter, "sm_%u", &want) == 1 && want != im->sm)
	return;
    }

  if (actions & (ACTION_LIST | ACTION_LIST_PTX))
    {
      if ((im->kind == NV_IMAGE_CUBIN && (actions & ACTION_LIST))
	  || (im->kind == NV_IMAGE_PTX && (actions & ACTION_LIST_PTX))
	  || (im->kind == NV_IMAGE_NVVM
	      && (actions & (ACTION_LIST | ACTION_LIST_PTX))))
	print_banner (im);
    }

  /* An image whose payload uses an unsupported codec is listable, but
     any action that needs its bytes fails closed.  */
  if (im->content_error
      && (actions & (ACTION_DUMP_ELF | ACTION_SECTIONS | ACTION_SYMBOLS
		     | ACTION_RELOCS | ACTION_CONTENTS | ACTION_SASS
		     | ACTION_EXTRACT | ACTION_DUMP_PTX
		     | ACTION_EXTRACT_PTX | ACTION_DUMP_NVVM)))
    {
      non_fatal (_("%s: %s: image contents are not decodable"),
		 im->origin, im->label);
      had_error = true;
      return;
    }

  if (im->kind == NV_IMAGE_NVVM)
    {
      /* The BFD backend decoded the payload to LLVM bitcode.  */
      if (actions & ACTION_DUMP_NVVM)
	extract_image (im);
      return;
    }

  if (im->kind == NV_IMAGE_PTX)
    {
      if (actions & ACTION_DUMP_PTX)
	{
	  /* Write the PTX text exactly as stored: the payload is already
	     NUL terminated and its length excludes the terminator, so no
	     newline may be appended here.  Separate consecutive images
	     with one newline, but do not add a trailing one.  */
	  if (ptx_dumped)
	    putchar ('\n');
	  if (im->size > 0)
	    fwrite (im->data, 1, im->size, stdout);
	  ptx_dumped = true;
	}
      if (actions & ACTION_EXTRACT_PTX)
	extract_image (im);
      return;
    }

  if (actions & ACTION_EXTRACT)
    extract_image (im);

  if (actions & ACTION_SASS)
    {
      dump_sass (im);
      return;
    }

  if ((actions & (ACTION_DUMP_ELF | ACTION_SECTIONS | ACTION_SYMBOLS
		  | ACTION_RELOCS | ACTION_CONTENTS)) == 0)
    return;

  abfd = open_memory_bfd (im->origin, cubin_target_name (im->elf_class),
			  im->data, im->size, &mem);
  if (abfd == NULL)
    {
      non_fatal (_("%s: cannot read cubin"), im->origin);
      return;
    }

  if (actions & ACTION_DUMP_ELF)
    {
      print_banner (im);
      printf (_("ELF header: %s\n"), bfd_get_filename (abfd));
      printf (_("  format: %s\n"), abfd->xvec->name);
      printf (_("  architecture: %s\n"),
	      bfd_printable_arch_mach (bfd_get_arch (abfd),
				       bfd_get_mach (abfd)));
      printf (_("  start address: 0x%llx\n"),
	      (unsigned long long) bfd_get_start_address (abfd));
    }

  if (actions & (ACTION_DUMP_ELF | ACTION_SECTIONS))
    dump_section_headers (abfd);

  if (actions & (ACTION_DUMP_ELF | ACTION_SYMBOLS))
    dump_symbols (abfd);

  if (actions & (ACTION_DUMP_ELF | ACTION_RELOCS))
    dump_relocs (abfd);

  if (actions & (ACTION_DUMP_ELF | ACTION_CONTENTS))
    dump_contents (abfd);

  bfd_close (abfd);
}

/* Read a whole input file.  */

static bool
read_file (const char *name, bfd_byte **data, bfd_size_type *size)
{
  FILE *f;
  long len;
  bfd_byte *buf;

  f = fopen (name, "rb");
  if (f == NULL)
    return false;
  if (fseek (f, 0, SEEK_END) != 0)
    {
      fclose (f);
      return false;
    }
  len = ftell (f);
  if (len < 0)
    {
      fclose (f);
      return false;
    }
  if (fseek (f, 0, SEEK_SET) != 0)
    {
      fclose (f);
      return false;
    }
  buf = xmalloc (len > 0 ? len : 1);
  if (len > 0 && fread (buf, 1, len, f) != (size_t) len)
    {
      free (buf);
      fclose (f);
      return false;
    }
  fclose (f);
  *data = buf;
  *size = len;
  return true;
}

/* Read the whole contents of a BFD (used for cubin members of an
   archive, where the data is not a standalone file).  */

static bool
read_bfd_bytes (bfd *abfd, bfd_byte **out, bfd_size_type *len)
{
  bfd_size_type cap = 65536, size = 0;
  bfd_byte *buf = xmalloc (cap);

  for (;;)
    {
      bfd_size_type got;

      if (size == cap)
	{
	  cap *= 2;
	  buf = xrealloc (buf, cap);
	}
      got = bfd_read (buf + size, cap - size, abfd);
      if (got == 0)
	break;
      size += got;
    }

  if (bfd_get_error () != bfd_error_no_error)
    {
      free (buf);
      return false;
    }

  *out = buf;
  *len = size;
  return true;
}

/* Process one member of a host archive.  */

static void
process_archive_member (bfd *member, const char *archive,
			const char *archive_stem)
{
  const char *mname = bfd_get_filename (member);
  const char *mbase;
  char *display;
  char *stem;

  if (mname == NULL)
    mname = "member";
  mbase = lbasename (mname);
  display = xmalloc (strlen (archive) + strlen (mname) + 3);
  sprintf (display, "%s(%s)", archive, mname);

  /* The member's full base name keeps its extension: for libdev.a the
     images are written as libdev.a.o.<n>.sm_NN.cubin and
     libdev.b.o.<n>.sm_NN.cubin.  */
  stem = xmalloc (strlen (archive_stem) + strlen (mbase) + 2);
  sprintf (stem, "%s.%s", archive_stem, mbase);

  if (!bfd_check_format (member, bfd_object))
    {
      non_fatal (_("%s: skipping non-object archive member %s"),
		 program_name, display);
      free (display);
      free (stem);
      return;
    }

  if (bfd_get_arch (member) == bfd_arch_cuda)
    {
      bfd_byte *data;
      bfd_size_type size;
      struct nv_image im;

      if (!read_bfd_bytes (member, &data, &size))
	{
	  non_fatal (_("%s: cannot read archive member %s"),
		     program_name, display);
	  had_error = true;
	}
      else
	{
	  memset (&im, 0, sizeof (im));
	  im.data = data;
	  im.size = size;
	  if (parse_cubin_header (&im))
	    add_image (NV_IMAGE_CUBIN, display, "cubin", im.sm, im.bits,
		       im.elf_class, im.code_version, im.flags, data, size,
		       archive, stem, false);
	  else
	    {
	      non_fatal (_("%s: archive member %s is not a cubin"),
			 program_name, display);
	      had_error = true;
	    }
	  free (data);
	}
    }
  else
    process_host_elf (member, display, archive, stem);

  free (display);
  free (stem);
}

/* Process a host archive: every member is either a cubin, or a host
   object with .nv_fatbin / __nv_relfatbin sections.  */

static void
process_archive (bfd *abfd, const char *name)
{
  bfd *member;
  char *archive_stem = stem_of (name);

  for (member = bfd_openr_next_archived_file (abfd, NULL);
       member != NULL;
       member = bfd_openr_next_archived_file (abfd, member))
    process_archive_member (member, name, archive_stem);

  free (archive_stem);
}

/* Classify and process one input file.  */

static bool
process_file (const char *name)
{
  bfd *abfd;
  bfd_byte *data = NULL;
  bfd_size_type size = 0;

  if (!read_file (name, &data, &size))
    {
      non_fatal (_("%s: cannot open %s"), program_name, name);
      had_error = true;
      return false;
    }

  /* A standalone fatbin or cubin does not need a host BFD.  */
  if (is_cubin_data (data, size))
    {
      struct nv_image im;

      memset (&im, 0, sizeof (im));
      im.kind = NV_IMAGE_CUBIN;
      im.origin = (char *) name;
      im.label = (char *) "cubin";
      im.data = data;
      im.size = size;
      if (parse_cubin_header (&im))
	{
	  add_image (NV_IMAGE_CUBIN, name, "cubin", im.sm, im.bits,
		     im.elf_class, im.code_version, im.flags, data, size,
		     name, NULL, false);
	  free (data);
	  return true;
	}
    }

  if (valid_fatbin (data, size, NULL))
    {
      process_fatbin_blob (data, size, name, "input", name, NULL);
      free (data);
      return true;
    }

  if (size >= 4 && get32 (data) == NVIDIA_LEGACY_FATBIN_MAGIC)
    {
      /* A bare old-style container holds host pointers whose targets are
	 only meaningful inside the host object that contained them.  */
      non_fatal (_("%s: standalone legacy fatbin has host pointer fields "
		   "and cannot be read without its host object"), name);
      had_error = true;
      free (data);
      return false;
    }

  free (data);

  abfd = bfd_openr (name, target_option);
  if (abfd == NULL)
    {
      non_fatal (_("%s: cannot open %s"), program_name, name);
      had_error = true;
      return false;
    }

  if (bfd_check_format (abfd, bfd_archive))
    {
      process_archive (abfd, name);
      bfd_close (abfd);
      return true;
    }

  if (!bfd_check_format (abfd, bfd_object))
    {
      non_fatal (_("%s: %s: file format not recognized"),
		 program_name, name);
      had_error = true;
      bfd_close (abfd);
      return false;
    }

  process_host_elf (abfd, name, name, NULL);
  bfd_close (abfd);
  return true;
}

/* Parse one --image3= argument into a write_image.  The accepted forms
   are the ones NVIDIA's fatbinary takes, plus the names we agreed with
   the CUDA frontend team:

     kind=ptx,sm=NN,file=X       a PTX image, normalised like NVIDIA does
     kind=cubin|elf,sm=NN,file=X  an ELF image, stored as it is
     kind=nvvm,sm=NN,file=X       an LLVM module, wrapped in the envelope
                                   NVIDIA's packer uses
     kind=lto,sm=NN,file=X        an LLVM module, stored verbatim

   The seed of a kind 8 image may be given with seed=VALUE; it is
   recorded in the entry header and is what a reader needs to undo the
   stream cipher.  When it is not given, the seed is derived from the
   file contents so that writing the same input twice gives the same
   container.  */

static bool
parse_write_image (const char *spec, struct write_image *out)
{
  const char *p = spec;
  char kind[32] = "";
  char file[4096] = "";
  unsigned long sm = 0;
  unsigned long seed = 0;
  bool have_sm = false;
  bool have_seed = false;

  while (*p)
    {
      const char *key = p;
      const char *eq;
      size_t keylen;
      char value[4096];
      const char *val;

      while (*p && *p != ',')
	p++;
      keylen = (size_t) (p - key);
      eq = memchr (key, '=', keylen);
      if (eq == NULL)
	{
	  non_fatal (_("%s: bad --image3 field %s"), program_name, spec);
	  return false;
	}

      keylen = (size_t) (eq - key);
      val = eq + 1;
      {
	size_t valmax = (size_t) (p - val);

	if (valmax >= sizeof (value))
	  valmax = sizeof (value) - 1;
	memcpy (value, val, valmax);
	value[valmax] = '\0';
      }

      if (keylen == 4 && memcmp (key, "kind", keylen) == 0)
	snprintf (kind, sizeof (kind), "%s", value);
      else if (keylen == 4 && memcmp (key, "file", keylen) == 0)
	snprintf (file, sizeof (file), "%s", value);
      else if (keylen == 2 && memcmp (key, "sm", 2) == 0)
	{
	  char *end;

	  sm = strtoul (value, &end, 10);
	  if (*end != '\0')
	    {
	      non_fatal (_("%s: bad sm value %s"), program_name, value);
	      return false;
	    }
	  have_sm = true;
	}
      else if (keylen == 4 && memcmp (key, "seed", 4) == 0)
	{
	  char *end;

	  seed = strtoul (value, &end, 0);
	  if (*end != '\0')
	    {
	      non_fatal (_("%s: bad seed value %s"), program_name, value);
	      return false;
	    }
	  have_seed = true;
	}
      else
	{
	  non_fatal (_("%s: unknown --image3 field %.*s"), program_name,
		     (int) keylen, key);
	  return false;
	}

      if (*p == ',')
	p++;
    }

  if (kind[0] == '\0' || file[0] == '\0' || !have_sm)
    {
      non_fatal (_("%s: --image3 needs kind=, sm= and file=: %s"),
		 program_name, spec);
      return false;
    }

  if (strcmp (kind, "ptx") == 0)
    out->kind = NVIDIA_FATBIN_KIND_PTX;
  else if (strcmp (kind, "cubin") == 0 || strcmp (kind, "elf") == 0)
    out->kind = NVIDIA_FATBIN_KIND_ELF;
  else if (strcmp (kind, "nvvm") == 0 || strcmp (kind, "lto") == 0)
    out->kind = NVIDIA_FATBIN_KIND_NVVM;
  else
    {
      non_fatal (_("%s: unknown image kind %s"), program_name, kind);
      return false;
    }

  /* The "lto" name means "store the bytes as they are", while "nvvm"
     means "wrap them the way NVIDIA's packer does".  */
  if (strcmp (kind, "lto") == 0)
    out->kind = NVIDIA_FATBIN_KIND_NVVM | 0x100;

  out->sm = (unsigned int) sm;
  out->seed = have_seed ? (unsigned int) seed : 0;
  out->file = xstrdup (file);
  out->data = NULL;
  out->size = 0;
  return true;
}

/* Read the file of one image.  */

static bool
read_write_image (struct write_image *img)
{
  FILE *fh;
  long size;
  bfd_byte *buf;

  fh = fopen (img->file, "rb");
  if (fh == NULL)
    {
      non_fatal (_("%s: cannot open %s"), program_name, img->file);
      return false;
    }
  if (fseek (fh, 0, SEEK_END) != 0)
    {
      fclose (fh);
      non_fatal (_("%s: cannot read %s"), program_name, img->file);
      return false;
    }
  size = ftell (fh);
  if (size < 0)
    {
      fclose (fh);
      non_fatal (_("%s: cannot read %s"), program_name, img->file);
      return false;
    }
  rewind (fh);
  buf = (bfd_byte *) xmalloc (size ? (size_t) size : 1);
  if (size > 0 && fread (buf, 1, (size_t) size, fh) != (size_t) size)
    {
      fclose (fh);
      free (buf);
      non_fatal (_("%s: cannot read %s"), program_name, img->file);
      return false;
    }
  fclose (fh);

  img->data = buf;
  img->size = (bfd_size_type) size;
  return true;
}

/* Write the container described by the --image3 arguments.  */

static bool
write_fatbin (void)
{
  struct bfd_nvidia_fatbin_image *imgs;
  bfd_byte **payloads = NULL;
  bfd_byte *out = NULL;
  bfd_size_type out_size = 0;
  unsigned int i;
  bool ok = true;

  imgs = (struct bfd_nvidia_fatbin_image *)
    xcalloc (num_write_images ? num_write_images : 1,
	     sizeof (struct bfd_nvidia_fatbin_image));
  payloads = (bfd_byte **) xcalloc (num_write_images ? num_write_images : 1,
				    sizeof (bfd_byte *));
  if (imgs == NULL || payloads == NULL)
    return false;

  for (i = 0; i < num_write_images; i++)
    {
      struct write_image *w = &write_images[i];
      unsigned int kind = w->kind & 0xff;

      if (!read_write_image (w))
	{
	  ok = false;
	  break;
	}

      /* The seed of a kind 8 image is derived from the contents when
	 the caller did not give one, so that the same input always
	 produces the same container.  */
      if (kind == NVIDIA_FATBIN_KIND_NVVM && w->seed == 0)
	{
	  unsigned int h = 0xc3f28492u;
	  bfd_size_type k;

	  for (k = 0; k < w->size; k++)
	    h = (h << 5) - h + w->data[k];
	  w->seed = h;
	}

      imgs[i].kind = kind;
      imgs[i].sm = w->sm;
      imgs[i].seed = w->seed;
      imgs[i].data = w->data;
      imgs[i].size = w->size;
      imgs[i].name = w->file;
      imgs[i].payload_slot = &payloads[i];
    }

  if (ok)
    {
      /* The writer needs a BFD only for diagnostics and for the
	 allocator, so a scratch one is enough.  It needs a real file:
	 bfd_openw opens the name it is given.  */
      char tmpl[] = "/tmp/cuobjdump-fatbin-XXXXXX";
      int fd = mkstemp (tmpl);
      bfd *abfd;

      if (fd < 0)
	{
	  non_fatal (_("%s: cannot create a temporary file"), program_name);
	  ok = false;
	  abfd = NULL;
	}
      else
	{
	  close (fd);
	  abfd = bfd_openw (tmpl, 0);
	  unlink (tmpl);
	}

      if (abfd == NULL)
	{
	  non_fatal (_("%s: cannot create a BFD for writing"), program_name);
	  ok = false;
	}
      else
	{
	  /* A kind 8 image named "lto" is stored verbatim; one named
	     "nvvm" gets the envelope and the cipher.  */
	  bool encoding = true;
	  unsigned int k;

	  for (k = 0; k < num_write_images; k++)
	    if ((write_images[k].kind & 0x100) != 0)
	      encoding = false;

	  ok = bfd_nvidia_fatbin_write (abfd, imgs, num_write_images, true,
					 encoding, &out, &out_size);
	  bfd_close (abfd);
	}
    }

  if (ok && out != NULL)
    {
      FILE *fh = fopen (write_output_name, "wb");

      if (fh == NULL)
	{
	  non_fatal (_("%s: cannot create %s"), program_name,
		     write_output_name);
	  ok = false;
	}
      else
	{
	  if (fwrite (out, 1, (size_t) out_size, fh) != (size_t) out_size)
	    {
	      non_fatal (_("%s: cannot write %s"), program_name,
			 write_output_name);
	      ok = false;
	    }
	  fclose (fh);
	}
    }

  if (out != NULL)
    free (out);
  for (i = 0; i < num_write_images; i++)
    {
      free (write_images[i].file);
      free (write_images[i].data);
    }
  free (write_images);
  write_images = NULL;
  num_write_images = 0;
  free (imgs);
  free (payloads);
  return ok;
}

static void
usage (FILE *stream, int status)
{
  fprintf (stream, _("Usage: %s [option(s)] file(s)\n"), program_name);
  fprintf (stream, _("Display and extract information from NVIDIA cubin and "
		     "fatbin files\n"));
  fprintf (stream, _(" The options are:\n\
  -l, --list-elf            List embedded ELF (cubin) images\n\
  -f, --dump-elf            Dump the ELF information of each image\n\
  -h, --section-headers     Dump section headers\n\
  -t, --symbols             Dump the symbol table\n\
  -r, --reloc               Dump relocations\n\
  -s, --full-contents       Dump section contents\n\
  -x, --extract-elf         Extract cubin images to files\n\
      --dump-cubin          Extract cubin images to files\n\
      --dump-ptx            Print PTX images\n\
      --list-ptx            List PTX images\n\
      --extract-ptx         Extract PTX images to files\n\
      --dump-nvvm           Extract NVVM IR (LTO) images to files\n\
      --sass                Disassemble SASS code\n\
      --write-fatbin        Write a fatbin container from --image3 images\n\
      --image3=SPEC         Image to store: kind=ptx|cubin|nvvm|lto,sm=NN,\n\
                            file=PATH[,seed=VALUE]\n\
      --output-fatbin=FILE  Where --write-fatbin writes the container\n\
  -a, --arch=sm_NN          Restrict to images for one SM version\n\
  -o, --output=DIR          Directory for extracted files (default: .)\n\
  -b, --target=BFDNAME      Specify the input object format\n\
      --legacy-fatbin       Accepted for compatibility; legacy containers\n\
                            are always scanned\n\
  -V, --version             Display the program version\n\
  -H, --help                Display this information\n"));
  fprintf (stream, _("\nReport bugs to <%s>.\n"), REPORT_BUGS_TO);
  exit (status);
}

int
main (int argc, char **argv)
{
  int c;
  static struct option long_options[] =
  {
    {"list-elf", no_argument, 0, 'l'},
    {"dump-elf", no_argument, 0, 'f'},
    {"section-headers", no_argument, 0, 'h'},
    {"symbols", no_argument, 0, 't'},
    {"syms", no_argument, 0, 't'},
    {"reloc", no_argument, 0, 'r'},
    {"full-contents", no_argument, 0, 's'},
    {"extract-elf", no_argument, 0, 'x'},
    {"dump-cubin", no_argument, 0, 1001},
    {"dump-ptx", no_argument, 0, 1002},
    {"list-ptx", no_argument, 0, 1003},
    {"extract-ptx", no_argument, 0, 1004},
    {"dump-nvvm", no_argument, 0, 1007},
    {"sass", no_argument, 0, 1005},
    {"write-fatbin", no_argument, 0, 1008},
    {"image3", required_argument, 0, 1009},
    {"output-fatbin", required_argument, 0, 1010},
    {"arch", required_argument, 0, 'a'},
    {"gpu-architecture", required_argument, 0, 'a'},
    {"output", required_argument, 0, 'o'},
    {"target", required_argument, 0, 'b'},
    {"legacy-fatbin", no_argument, 0, 1006},
    {"version", no_argument, 0, 'V'},
    {"help", no_argument, 0, 'H'},
    {0, no_argument, 0, 0}
  };

  program_name = argv[0];
  xmalloc_set_program_name (program_name);
  bfd_set_error_program_name (program_name);

  bfd_init ();
  set_default_bfd_target ();

  /* NVIDIA's tool spells some long options with a single dash.  Accept
     those spellings by rewriting the few exact tokens before getopt.  */
  {
    static const struct { const char *from; const char *to; } aliases[] =
      {
	{ "-sass", "--sass" },
	{ "-lelf", "--list-elf" },
	{ "-lptx", "--list-ptx" },
	{ "-xelf", "--extract-elf" },
	{ "-xptx", "--extract-ptx" },
	{ "-elf", "--dump-elf" },
	{ "-ptx", "--dump-ptx" },
	{ "-cubin", "--dump-cubin" },
      };
    int i, j;

    for (i = 1; i < argc; i++)
      for (j = 0; j < (int) (sizeof (aliases) / sizeof (aliases[0])); j++)
	if (strcmp (argv[i], aliases[j].from) == 0)
	  {
	    argv[i] = (char *) aliases[j].to;
	    break;
	  }
  }

  while ((c = getopt_long (argc, argv, "lfhtrsxa:o:b:VH", long_options,
			   (int *) 0)) != EOF)
    {
      switch (c)
	{
	case 'l':
	  actions |= ACTION_LIST;
	  break;
	case 'f':
	  actions |= ACTION_DUMP_ELF;
	  break;
	case 'h':
	  actions |= ACTION_SECTIONS;
	  break;
	case 't':
	  actions |= ACTION_SYMBOLS;
	  break;
	case 'r':
	  actions |= ACTION_RELOCS;
	  break;
	case 's':
	  actions |= ACTION_CONTENTS;
	  break;
	case 'x':
	  actions |= ACTION_EXTRACT;
	  break;
	case 1001:
	  actions |= ACTION_EXTRACT;
	  break;
	case 1002:
	  actions |= ACTION_DUMP_PTX;
	  break;
	case 1003:
	  actions |= ACTION_LIST_PTX;
	  break;
	case 1004:
	  actions |= ACTION_EXTRACT_PTX;
	  break;
	case 1005:
	  actions |= ACTION_SASS;
	  break;
	case 1007:
	  actions |= ACTION_DUMP_NVVM;
	  break;
	case 1008:
	  actions |= ACTION_WRITE_FATBIN;
	  break;
	case 1009:
	  {
	    struct write_image *img;

	    write_images = (struct write_image *)
	      xrealloc (write_images, (num_write_images + 1) * sizeof (*img));
	    img = &write_images[num_write_images++];
	    memset (img, 0, sizeof (*img));
	    if (! parse_write_image (optarg, img))
	      {
		had_error = true;
		num_write_images--;
		usage (stderr, 1);
	      }
	  }
	  break;
	case 1010:
	  write_output_name = optarg;
	  break;
	case 'a':
	  arch_filter = optarg;
	  break;
	case 'o':
	  output_dir = optarg;
	  break;
	case 'b':
	  target_option = optarg;
	  break;
	case 1006:
	  /* Legacy containers are always scanned; the option is accepted
	     for compatibility with earlier revisions.  */
	  break;
	case 'V':
	  print_version ("cuobjdump");
	  exit (0);
	case 'H':
	  usage (stdout, 0);
	  break;
	default:
	  usage (stderr, 1);
	  break;
	}
    }

  if (actions & ACTION_WRITE_FATBIN)
    {
      if (num_write_images == 0)
	{
	  non_fatal (_("%s: --write-fatbin needs at least one --image3"),
		     program_name);
	  return 1;
	}
      if (! write_fatbin ())
	had_error = true;
      return had_error ? 2 : 0;
    }

  if (optind >= argc)
    usage (stderr, 1);

  if (bfd_find_target ("nvidia-fatbin", NULL) == NULL
      || bfd_find_target ("elf64-nvidia", NULL) == NULL)
    {
      non_fatal (_("%s: this binutils was built without NVIDIA format "
		   "support"), program_name);
      return 1;
    }

  /* With no action, list what the input contains.  */
  if (actions == 0)
    actions = ACTION_LIST | ACTION_LIST_PTX;

  while (optind < argc)
    if (! process_file (argv[optind++]))
      had_error = true;

  {
    unsigned int i;

    for (i = 0; i < num_images; i++)
      process_image (&images[i]);

    for (i = 0; i < num_images; i++)
      {
	free (images[i].origin);
	free (images[i].label);
	free (images[i].data);
	free (images[i].root);
	free (images[i].stem);
      }
    free (images);
  }

  return had_error ? 2 : 0;
}
