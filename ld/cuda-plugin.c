/* CUDA device LTO plugin for the GNU linker.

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
   along with this program; if not, see <https://www.gnu.org/licenses/>.  */

/* This plugin performs the device half of a CUDA LTO link:

     - an input object that carries a kind 8 image (NVVM IR, the
       container produced by `cicc -olto`) is CLAIMED by the plugin,
       so that its host code is linked exactly once;
     - the kind 8 payload of every claimed object is extracted into a
       temporary file, so that the device linker helper can be run
       over the whole set;
     - after all symbols have been read, the helper is invoked once,
       producing a host object that carries the merged device image;
     - the .nv_fatbin of each claimed object is rewritten with that
       merged image and the rewritten copies are handed back to the
       linker with add_input_file.

   The plugin API cannot be used to read the sections: the
   ld_plugin_get_input_section_* calls only work on a file that has
   already been claimed, and the decision whether to claim has to be
   made first.  We therefore read the ELF section headers ourselves.

   The plugin is completely passive when no input carries a kind 8
   image: it claims nothing, runs no helper and adds no files.  */

#include <stdbool.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "plugin-api.h"

/* From the fatbin format: the magic that starts a container and the
   kind of the NVVM/LTO image.  */
#define CUDA_FATBIN_MAGIC	0xBA55ED50u
#define CUDA_FATBIN_KIND_NVVM	8u
#define CUDA_FATBIN_KIND_PTX	1u
#define CUDA_FATBIN_ZSTD	0x8000u

/* Options given with -plugin-opt.  */
static char *cuda_plugin_archs = NULL;
static char *cuda_plugin_helper = NULL;

/* One claimed object.  */
struct cuda_claimed
{
  struct cuda_claimed *next;
  char *path;			/* the original object.  */
  char *rewritten;		/* the copy we hand back.  */
  char *module;			/* extracted kind 8 payload.  */
};

/* The claimed objects, in claim order.  */
static struct cuda_claimed *cuda_claimed_list;
static struct cuda_claimed **cuda_claimed_tail = &cuda_claimed_list;

/* Temporary files we must remove in the cleanup handler.  */
static char **cuda_temp_files;
static size_t cuda_temp_count;
static size_t cuda_temp_alloced;

/* The tv entries we need.  */
static ld_plugin_message tv_message;
static ld_plugin_register_claim_file tv_register_claim_file;
static ld_plugin_register_all_symbols_read tv_register_all_symbols_read;
static ld_plugin_register_cleanup tv_register_cleanup;
static ld_plugin_add_input_file tv_add_input_file;

/* Diagnostics go through the linker's message channel.  */
#define TV_MESSAGE(flag, ...) \
  do { if (tv_message) (*tv_message) (flag, "cuda plugin: " __VA_ARGS__); } while (0)

/* ------------------------------------------------------------------ */
/* Allocation helpers.  The plugin is a standalone module and ld does not
   export libiberty, so we cannot use xmalloc and friends.  */

static void *
cuda_malloc (size_t n)
{
  void *p = malloc (n ? n : 1);

  if (p == NULL)
    abort ();
  return p;
}

static void *
cuda_calloc (size_t n, size_t size)
{
  void *p = calloc (n ? n : 1, size ? size : 1);

  if (p == NULL)
    abort ();
  return p;
}

static void *
cuda_realloc (void *old, size_t n)
{
  void *p = realloc (old, n ? n : 1);

  if (p == NULL)
    abort ();
  return p;
}

static char *
cuda_strdup (const char *s)
{
  size_t n = strlen (s) + 1;
  char *p = cuda_malloc (n);

  memcpy (p, s, n);
  return p;
}

/* A growable list of strings, used to compare sets of device stubs.  */
struct cuda_strlist
{
  char **names;
  size_t count;
  size_t alloced;
};

static void
cuda_strlist_init (struct cuda_strlist *l)
{
  l->names = NULL;
  l->count = 0;
  l->alloced = 0;
}

static void
cuda_strlist_add (struct cuda_strlist *l, const char *name)
{
  if (l->count == l->alloced)
    {
      size_t n = l->alloced ? l->alloced * 2 : 16;
      char **p = cuda_realloc (l->names, n * sizeof *p);

      l->names = p;
      l->alloced = n;
    }
  l->names[l->count++] = cuda_strdup (name);
}

static bool
cuda_strlist_has (const struct cuda_strlist *l, const char *name)
{
  size_t i;

  for (i = 0; i < l->count; i++)
    if (strcmp (l->names[i], name) == 0)
      return true;
  return false;
}

/* How often NAME occurs in L.  */
static size_t
cuda_strlist_count (const struct cuda_strlist *l, const char *name)
{
  size_t i, n = 0;

  for (i = 0; i < l->count; i++)
    if (strcmp (l->names[i], name) == 0)
      n++;
  return n;
}

static void
cuda_strlist_free (struct cuda_strlist *l)
{
  size_t i;

  for (i = 0; i < l->count; i++)
    free (l->names[i]);
  free (l->names);
  cuda_strlist_init (l);
}

static char *
cuda_asprintf (const char *fmt, ...)
{
  va_list ap;
  int n;
  char *buf;

  va_start (ap, fmt);
  n = vsnprintf (NULL, 0, fmt, ap);
  va_end (ap);
  if (n < 0)
    abort ();
  buf = cuda_malloc ((size_t) n + 1);
  va_start (ap, fmt);
  vsnprintf (buf, (size_t) n + 1, fmt, ap);
  va_end (ap);
  return buf;
}

/* ------------------------------------------------------------------ */
/* Minimal ELF reader: section headers only.  */

/* Section header of a 64-bit ELF.  We only need the fields that the
   plugin uses, so that the code works for both classes.  */
struct cuda_elf_sect
{
  uint32_t name;
  uint32_t type;
  uint64_t flags;
  uint64_t offset;
  uint64_t size;
  uint32_t link;
  uint32_t info;
  uint64_t addralign;
  uint64_t entsize;
};

struct cuda_elf_info
{
  int is64;
  uint64_t shoff;
  uint16_t shentsize;
  uint16_t shnum;
  uint16_t shstrndx;
  uint64_t ehsize;
};

static uint16_t
cuda_get16 (const unsigned char *p)
{
  return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

static uint32_t
cuda_get32 (const unsigned char *p)
{
  return (uint32_t) p[0] | ((uint32_t) p[1] << 8)
	 | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

static uint64_t
cuda_get64 (const unsigned char *p)
{
  return (uint64_t) cuda_get32 (p)
	 | ((uint64_t) cuda_get32 (p + 4) << 32);
}
/* zstd, resolved at run time so the plugin does not need libzstd at link
   time.  A kind 8 payload is compressed by the producer (flags 0x8000), and
   the helper expects plain LLVM bitcode, so the plugin must expand it.  */
typedef size_t (*cuda_zstd_decompress_fn) (void *, size_t, const void *, size_t);

static bool
cuda_zstd_expand (const unsigned char *src, size_t src_size,
		  size_t expected, unsigned char **out, size_t *out_size)
{
  static cuda_zstd_decompress_fn decompress;
  static bool tried;
  void *handle;
  unsigned char *buf;
  size_t n;

  if (!tried)
    {
      tried = true;
      handle = dlopen ("libzstd.so.1", RTLD_LAZY);
      if (handle == NULL)
	handle = dlopen ("libzstd.so", RTLD_LAZY);
      if (handle != NULL)
	decompress = (cuda_zstd_decompress_fn)
	  dlsym (handle, "ZSTD_decompress");
    }
  if (decompress == NULL)
    return false;

  if (expected == 0)
    return false;
  buf = (unsigned char *) malloc (expected);
  if (buf == NULL)
    return false;
  n = decompress (buf, expected, src, src_size);
  if (n == 0 || n > expected)
    {
      free (buf);
      return false;
    }
  *out = buf;
  *out_size = n;
  return true;
}

/* Extract the payload of a kind 1 (PTX) entry from the raw fatbin
   container the helper wrote with --image-out.  Returns a malloc'd
   buffer, or NULL when the container has no such entry.  */
static unsigned char *
cuda_take_ptx_image (const unsigned char *data, size_t size, size_t *out_size)
{
  uint64_t off = 16;
  uint64_t end;
  unsigned char *out;

  if (size < 16 || cuda_get32 (data) != CUDA_FATBIN_MAGIC)
    return NULL;

  end = 16 + cuda_get64 (data + 8);
  if (end > size)
    end = size;

  while (off + 16 <= end)
    {
      uint32_t kind = cuda_get16 (data + off);
      uint32_t hsize = cuda_get32 (data + off + 4);
      uint32_t psize = cuda_get32 (data + off + 8);
      uint32_t csize = cuda_get32 (data + off + 16);
      uint64_t usize = cuda_get64 (data + off + 64);
      uint64_t flags = cuda_get64 (data + off + 40);
      const unsigned char *pay;

      if (kind == 0)
	break;
      if (hsize < 0x40 || off + hsize + psize > size)
	break;

      if (kind == CUDA_FATBIN_KIND_PTX)
	{
	  pay = data + off + hsize;
	  if (flags & CUDA_FATBIN_ZSTD)
	    {
	      /* The helper stores the image uncompressed; if it did
		 compress it, we cannot expand it here without libzstd.  */
	      free (NULL);
	      return NULL;
	    }
	  if (csize != 0 && csize < psize)
	    psize = csize;
	  out = (unsigned char *) malloc (psize ? psize : 1);
	  memcpy (out, pay, psize);
	  *out_size = psize;
	  (void) usize;
	  return out;
	}
      off += hsize + psize;
    }
  return NULL;
}


/* Read the ELF header of DATA (SIZE bytes).  Returns false when the
   data is not an ELF file we understand.  */
static bool
cuda_elf_info (const unsigned char *data, size_t size,
	       struct cuda_elf_info *info)
{
  if (size < 64 || data[0] != 0x7f || data[1] != 'E' || data[2] != 'L'
      || data[3] != 'F')
    return false;

  memset (info, 0, sizeof *info);
  info->is64 = data[4] == 2;
  if (data[4] != 1 && data[4] != 2)
    return false;

  if (info->is64)
    {
      info->ehsize = cuda_get16 (data + 52);
      info->shoff = cuda_get64 (data + 40);
      info->shentsize = cuda_get16 (data + 58);
      info->shnum = cuda_get16 (data + 60);
      info->shstrndx = cuda_get16 (data + 62);
    }
  else
    {
      info->ehsize = cuda_get16 (data + 40);
      info->shoff = cuda_get32 (data + 32);
      info->shentsize = cuda_get16 (data + 46);
      info->shnum = cuda_get16 (data + 48);
      info->shstrndx = cuda_get16 (data + 50);
    }

  if (info->shoff == 0 || info->shnum == 0 || info->shentsize == 0)
    return false;
  if (info->shoff + (uint64_t) info->shnum * info->shentsize > size)
    return false;
  return true;
}

/* Read section header number N.  */
static bool
cuda_elf_sect (const unsigned char *data, size_t size,
		const struct cuda_elf_info *info, unsigned int n,
		struct cuda_elf_sect *out)
{
  const unsigned char *p = data + info->shoff + (uint64_t) n * info->shentsize;

  if (info->shoff + (uint64_t) (n + 1) * info->shentsize > size)
    return false;

  if (info->is64)
    {
      out->name = cuda_get32 (p);
      out->type = cuda_get32 (p + 4);
      out->flags = cuda_get64 (p + 8);
      out->offset = cuda_get64 (p + 24);
      out->size = cuda_get64 (p + 32);
      out->link = cuda_get32 (p + 40);
      out->info = cuda_get32 (p + 44);
      out->addralign = cuda_get64 (p + 48);
      out->entsize = cuda_get64 (p + 56);
    }
  else
    {
      out->name = cuda_get32 (p);
      out->type = cuda_get32 (p + 4);
      out->flags = cuda_get32 (p + 8);
      out->offset = cuda_get32 (p + 12);
      out->size = cuda_get32 (p + 16);
      out->link = cuda_get32 (p + 20);
      out->info = cuda_get32 (p + 24);
      out->addralign = cuda_get32 (p + 28);
      out->entsize = cuda_get32 (p + 32);
    }
  return true;
}

/* Get the name of section N.  */
static char *
cuda_elf_sect_name (const unsigned char *data, size_t size,
		    const struct cuda_elf_info *info, unsigned int n,
		    const struct cuda_elf_sect *sect)
{
  struct cuda_elf_sect strtab;
  uint64_t base;

  if (info->shstrndx >= info->shnum
      || !cuda_elf_sect (data, size, info, info->shstrndx, &strtab))
    return NULL;
  base = strtab.offset;
  if (base + strtab.size > size || sect->name >= strtab.size)
    return NULL;
  return cuda_strdup ((const char *) (data + base + sect->name));
}

/* ------------------------------------------------------------------ */
/* Fatbin scanning.  */

/* One entry of a fatbin container.  */
struct cuda_fatbin_entry
{
  uint32_t kind;
  uint32_t sm;
  uint64_t flags;
  uint64_t payload_offset;	/* relative to the container.  */
  uint64_t payload_size;
  uint64_t compressed_size;
  uint64_t uncompressed_size;
  uint64_t header_offset;	/* relative to the container.  */
};

/* Scan the container at DATA for a kind 8 entry.  Returns false when
   there is none.  */
static bool
cuda_find_nvvm (const unsigned char *data, size_t size,
		struct cuda_fatbin_entry *out)
{
  uint64_t off = 16;
  uint64_t end;

  if (size < 16 || cuda_get32 (data) != CUDA_FATBIN_MAGIC)
    return false;

  end = 16 + cuda_get64 (data + 8);
  if (end > size)
    end = size;

  while (off + 16 <= end)
    {
      /* Entry header: u16 kind, u16 version, u32 header_size,
	 u32 payload_size, u32 unused, u32 compressed_size, u32 unused,
	 u32 ptx_version, u32 sm, u32 bit_width, u32 unused,
	 u64 flags, u64 unused, u64 uncompressed_size.  */
      uint32_t kind = cuda_get16 (data + off);
      uint32_t hsize = cuda_get32 (data + off + 4);
      uint32_t psize = cuda_get32 (data + off + 8);
      uint32_t csize = cuda_get32 (data + off + 16);

      if (kind == 0)
	break;
      if (hsize < 0x40 || off + hsize + psize > size)
	break;

      if (kind == CUDA_FATBIN_KIND_NVVM)
	{
	  out->kind = kind;
	  out->sm = cuda_get32 (data + off + 28);
	  out->flags = cuda_get64 (data + off + 40);
	  out->header_offset = off;
	  out->payload_offset = off + hsize;
	  out->payload_size = psize;
	  out->compressed_size = csize;
	  out->uncompressed_size = cuda_get64 (data + off + 56);
	  return true;
	}
      off += hsize + psize;
    }
  return false;
}

/* ------------------------------------------------------------------ */
/* Temporary files.  */

static char *
cuda_temp_file (const char *tag)
{
  const char *tmpdir = getenv ("TMPDIR");
  char *path;

  if (tmpdir == NULL || tmpdir[0] == '\0')
    tmpdir = "/tmp";

  path = cuda_asprintf ("%s/ld-cuda-%s-%ld-XXXXXX", tmpdir, tag,
		    (long) getpid ());
  {
    int fd = mkstemp (path);
    if (fd < 0)
      {
	TV_MESSAGE (LDPL_INFO, "cannot create a temporary file: %s\n",
		    path);
	free (path);
	return NULL;
      }
    close (fd);
  }

  if (cuda_temp_count == cuda_temp_alloced)
    {
      cuda_temp_alloced = cuda_temp_alloced ? cuda_temp_alloced * 2 : 16;
      cuda_temp_files = cuda_realloc (cuda_temp_files,
				  cuda_temp_alloced * sizeof *cuda_temp_files);
    }
  cuda_temp_files[cuda_temp_count++] = path;
  return path;
}

static void
cuda_remove_temp_files (void)
{
  size_t i;

  for (i = 0; i < cuda_temp_count; i++)
    {
      if (cuda_temp_files[i] != NULL)
	{
	  unlink (cuda_temp_files[i]);
	  free (cuda_temp_files[i]);
	  cuda_temp_files[i] = NULL;
	}
    }
  cuda_temp_count = 0;
}

/* ------------------------------------------------------------------ */
/* Reading and rewriting an object.  */

/* Read the whole file PATH.  */
static unsigned char *
cuda_read_file (const char *path, size_t *size_out)
{
  FILE *f = fopen (path, "rb");
  long len;
  unsigned char *data;

  if (f == NULL)
    return NULL;
  if (fseek (f, 0, SEEK_END) != 0)
    {
      fclose (f);
      return NULL;
    }
  len = ftell (f);
  if (len < 0 || fseek (f, 0, SEEK_SET) != 0)
    {
      fclose (f);
      return NULL;
    }
  data = cuda_malloc ((size_t) len ? (size_t) len : 1);
  if (len > 0 && fread (data, 1, (size_t) len, f) != (size_t) len)
    {
      free (data);
      fclose (f);
      return NULL;
    }
  fclose (f);
  *size_out = (size_t) len;
  return data;
}

static bool
cuda_write_file (const char *path, const unsigned char *data, size_t size)
{
  FILE *f = fopen (path, "wb");
  size_t n;

  if (f == NULL)
    return false;
  n = size ? fwrite (data, 1, (size_t) size, f) : 0;
  if (fclose (f) != 0)
    return false;
  return n == (size_t) size;
}

/* Find the section named NAME in DATA.  */
static bool
cuda_find_section (const unsigned char *data, size_t size,
		   const char *name, struct cuda_elf_sect *out)
{
  struct cuda_elf_info info;
  unsigned int i;

  if (!cuda_elf_info (data, size, &info))
    return false;

  for (i = 0; i < info.shnum; i++)
    {
      struct cuda_elf_sect sect;
      char *sname;

      if (!cuda_elf_sect (data, size, &info, i, &sect))
	return false;
      sname = cuda_elf_sect_name (data, size, &info, i, &sect);
      if (sname == NULL)
	continue;
      if (strcmp (sname, name) == 0)
	{
	  free (sname);
	  *out = sect;
	  return true;
	}
      free (sname);
    }
  return false;
}

/* Collect the device stub symbols defined in DATA.  A device stub is a
   symbol whose mangled name contains "__device_stub__"; the frontend
   helper registers one kernel per stub, so every stub we find must be
   accounted for by the helper.  Uses the ELF reader above: the symbol
   table is the .symtab section and its sh_link gives the string
   table.  */
static bool
cuda_collect_stubs (const unsigned char *data, size_t size,
		    struct cuda_strlist *out)
{
  struct cuda_elf_info info;
  struct cuda_elf_sect symtab, strtab;
  uint64_t entsize, n, i;

  if (!cuda_elf_info (data, size, &info))
    return false;
  if (!cuda_find_section (data, size, ".symtab", &symtab))
    return true;		/* no symbol table: nothing to check.  */
  if (!cuda_elf_sect (data, size, &info, symtab.link, &strtab))
    return false;
  if (symtab.offset + symtab.size > size
      || strtab.offset + strtab.size > size)
    return false;

  entsize = symtab.entsize ? symtab.entsize : (info.is64 ? 24 : 16);
  if (entsize < (info.is64 ? 24 : 16))
    return false;

  n = symtab.size / entsize;
  for (i = 0; i < n; i++)
    {
      const unsigned char *p = data + symtab.offset + i * entsize;
      uint32_t nameoff = cuda_get32 (p);
      const char *name;

      if (nameoff == 0 || nameoff >= strtab.size)
	continue;
      name = (const char *) (data + strtab.offset + nameoff);
      if (strstr (name, "__device_stub__") == NULL)
	continue;
      cuda_strlist_add (out, name);
    }
  return true;
}

/* The fatbin containers of an object live in .nv_fatbin (one
   container) or __nv_relfatbin (per-TU containers).  Return the name of
   the section that holds them, or NULL.  */
static const char *
cuda_fatbin_section_name (const unsigned char *data, size_t size)
{
  static const char * const names[] = { ".nv_fatbin", "__nv_relfatbin" };
  size_t i;

  for (i = 0; i < sizeof names / sizeof names[0]; i++)
    {
      struct cuda_elf_sect sect;

      if (cuda_find_section (data, size, names[i], &sect))
	return names[i];
    }
  return NULL;
}

/* Return the file offset of the section header of section NAME, or 0.  */
static uint64_t
cuda_sect_header_offset (const unsigned char *data, size_t size,
			 const char *name)
{
  struct cuda_elf_info info;
  unsigned int i;

  if (!cuda_elf_info (data, size, &info))
    return 0;

  for (i = 0; i < info.shnum; i++)
    {
      struct cuda_elf_sect sect;
      char *sname;

      if (!cuda_elf_sect (data, size, &info, i, &sect))
	return 0;
      sname = cuda_elf_sect_name (data, size, &info, i, &sect);
      if (sname == NULL)
	continue;
      if (strcmp (sname, name) == 0)
	{
	  free (sname);
	  return info.shoff + (uint64_t) i * info.shentsize;
	}
      free (sname);
    }
  return 0;
}

/* Set the size of the section whose header is at OFFSET.  */
static bool
cuda_set_sect_size (unsigned char *data, size_t size,
		    uint64_t offset, uint64_t new_size)
{
  struct cuda_elf_info info;

  if (!cuda_elf_info (data, size, &info))
    return false;
  if (offset + info.shentsize > size)
    return false;

  if (info.is64)
    {
      if (offset + 40 > size)
	return false;
      data[offset + 32] = (unsigned char) (new_size & 0xff);
      data[offset + 33] = (unsigned char) ((new_size >> 8) & 0xff);
      data[offset + 34] = (unsigned char) ((new_size >> 16) & 0xff);
      data[offset + 35] = (unsigned char) ((new_size >> 24) & 0xff);
      data[offset + 36] = (unsigned char) ((new_size >> 32) & 0xff);
      data[offset + 37] = (unsigned char) ((new_size >> 40) & 0xff);
      data[offset + 38] = (unsigned char) ((new_size >> 48) & 0xff);
      data[offset + 39] = (unsigned char) ((new_size >> 56) & 0xff);
    }
  else
    {
      if (offset + 20 > size)
	return false;
      data[offset + 16] = (unsigned char) (new_size & 0xff);
      data[offset + 17] = (unsigned char) ((new_size >> 8) & 0xff);
      data[offset + 18] = (unsigned char) ((new_size >> 16) & 0xff);
      data[offset + 19] = (unsigned char) ((new_size >> 24) & 0xff);
    }
  return true;
}

/* ------------------------------------------------------------------ */
/* The plugin hooks.  */

/* Parse one -plugin-opt argument.  Returns true when it was ours.  */
static bool
cuda_parse_option (const char *arg)
{
  if (strncmp (arg, "arch=", 5) == 0)
    {
      free (cuda_plugin_archs);
      cuda_plugin_archs = cuda_strdup (arg + 5);
      return true;
    }
  if (strncmp (arg, "device-link=", 12) == 0)
    {
      free (cuda_plugin_helper);
      cuda_plugin_helper = cuda_strdup (arg + 12);
      return true;
    }
  return false;
}

/* Claim an object that carries a kind 8 image, and extract its
   payload.  */
static enum ld_plugin_status
cuda_claim_file (const struct ld_plugin_input_file *file, int *claimed)
{
  unsigned char *data;
  size_t size;
  struct cuda_elf_info info;
  struct cuda_elf_sect sect;
  const char *sectname;
  struct cuda_fatbin_entry entry;
  struct cuda_claimed *cl;
  char *module;

  *claimed = 0;

  data = cuda_read_file (file->name, &size);
  if (data == NULL)
    return LDPS_OK;

  if (!cuda_elf_info (data, size, &info))
    {
      free (data);
      return LDPS_OK;
    }

  sectname = cuda_fatbin_section_name (data, size);
  if (sectname == NULL)
    {
      free (data);
      return LDPS_OK;
    }

  if (!cuda_find_section (data, size, sectname, &sect)
      || sect.offset + sect.size > size)
    {
      free (data);
      return LDPS_OK;
    }

  if (!cuda_find_nvvm (data + sect.offset, sect.size, &entry))
    {
      /* A fatbin without a kind 8 image is none of our business.  */
      free (data);
      return LDPS_OK;
    }

  /* Extract the stored payload: the obfuscated, compressed stream.  */
  module = cuda_temp_file ("mod");
  if (module == NULL)
    {
      free (data);
      return LDPS_ERR;
    }

  /* A kind 8 payload is compressed by the producer (flags 0x8000 for
     zstd); the helper expects plain LLVM bitcode, so expand it here.  The
     plugin is the one that knows the container format, and the helper
     should not have to.  */
  {
    const unsigned char *stored = data + sect.offset + entry.payload_offset;
    size_t stored_size = entry.compressed_size
      ? entry.compressed_size : entry.payload_size;
    unsigned char *plain = NULL;
    size_t plain_size = 0;
    bool ok;

    /* Expand only when the entry says the payload is compressed AND
       records the uncompressed size.  A producer that sets the zstd flag
       but no size (the test stub does) is taken at its word: the bytes are
       passed through unchanged, which is what such a helper expects.  */
    /* Only a payload that really starts with the zstd frame magic is
       compressed.  The flag alone is not enough: an entry produced by
       cicc carries the LTO marker and an obfuscated stream, and expanding
       that as zstd would corrupt it.  */
    if ((entry.flags & 0x8000) != 0 && entry.uncompressed_size != 0
	&& stored_size >= 4 && stored[0] == 0x28 && stored[1] == 0xb5
	&& stored[2] == 0x2f && stored[3] == 0xfd)
      {
	if (!cuda_zstd_expand (stored, stored_size, entry.uncompressed_size,
			       &plain, &plain_size))
	  {
	    TV_MESSAGE (LDPL_INFO,
			"cannot expand the compressed module of %s: the "
			"payload is zstd but it does not decode\n", file->name);
	    free (data);
	    return LDPS_ERR;
	  }
	ok = cuda_write_file (module, plain, plain_size);
	free (plain);
      }
    else
      ok = cuda_write_file (module, stored, entry.payload_size);

    if (!ok)
      {
	TV_MESSAGE (LDPL_INFO, "cannot write the extracted module\n");
	free (data);
	return LDPS_ERR;
      }
  }

  free (data);

  cl = cuda_calloc (1, sizeof *cl);
  cl->path = cuda_strdup (file->name);
  cl->module = module;
  *cuda_claimed_tail = cl;
  cuda_claimed_tail = &cl->next;

  /* We claim the file: its host code must be linked exactly once, and
     the image inside it is replaced by the merged one later.  */
  *claimed = 1;
  /* TV_MESSAGE goes through ld's own formatter, which does not know the
     "ll" length modifier, so the size is printed as a plain long.  */
  TV_MESSAGE (LDPL_INFO, "claimed %s: kind 8 image, %lu byte payload\n",
	      file->name, (unsigned long) entry.payload_size);
  return LDPS_OK;
}

/* Run ARGV, waiting for it to finish.  Returns NULL on success and a
   message when the program could not be started.  */
static const char *
cuda_run (char **argv, int *status, const char *stdout_path)
{
  pid_t pid = fork ();

  if (pid < 0)
    return "cannot fork";
  if (pid == 0)
    {
      /* The helper prints its machine-readable report on stdout; capture
	 it so that we can check it, and leave stderr alone so that its
	 diagnostics reach the user immediately.  */
      if (stdout_path != NULL)
	{
	  int fd = open (stdout_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);

	  if (fd < 0)
	    _exit (127);
	  if (dup2 (fd, STDOUT_FILENO) < 0)
	    _exit (127);
	  if (fd != STDOUT_FILENO)
	    close (fd);
	}
      execvp (argv[0], argv);
      _exit (127);
    }
  while (waitpid (pid, status, 0) < 0)
    if (errno != EINTR)
      return "cannot wait for the child";
  return NULL;
}

/* The helper reports the kernels it registered on lines of the form

     cuda-lto-registration: <stub_symbol> <kernel_mangled>

   and the stubs it could not pair with a kernel on lines of the form

     cuda-lto-unmatched: <stub_symbol>

   Everything else it prints is diagnostic output, which we pass on to
   the user.  */
#define CUDA_LTO_REGISTRATION "cuda-lto-registration:"
#define CUDA_LTO_UNMATCHED "cuda-lto-unmatched:"

/* Parse the helper's captured stdout.  Return false only when the file
   cannot be read.  */
static bool
cuda_parse_helper_report (const char *path,
			   struct cuda_strlist *registered,
			   struct cuda_strlist *unmatched)
{
  FILE *f = fopen (path, "r");
  char line[4096];

  if (f == NULL)
    return false;

  while (fgets (line, sizeof line, f) != NULL)
    {
      size_t len = strlen (line);
      char *p = line;
      char *end;

      while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r'))
	line[--len] = '\0';

      if (strncmp (p, CUDA_LTO_REGISTRATION,
		   sizeof CUDA_LTO_REGISTRATION - 1) == 0)
	{
	  p += sizeof CUDA_LTO_REGISTRATION - 1;
	  while (*p == ' ' || *p == '\t')
	    p++;
	  end = p;
	  while (*end != '\0' && *end != ' ' && *end != '\t')
	    end++;
	  if (end == p)
	    continue;
	  *end = '\0';
	  cuda_strlist_add (registered, p);
	}
      else if (strncmp (p, CUDA_LTO_UNMATCHED,
			  sizeof CUDA_LTO_UNMATCHED - 1) == 0)
	{
	  p += sizeof CUDA_LTO_UNMATCHED - 1;
	  while (*p == ' ' || *p == '\t')
	    p++;
	  end = p;
	  while (*end != '\0' && *end != ' ' && *end != '\t')
	    end++;
	  if (end == p)
	    continue;
	  *end = '\0';
	  cuda_strlist_add (unmatched, p);
	}
      else if (len > 0)
	fprintf (stderr, "%s\n", p);
    }
  fclose (f);
  return true;
}

/* Check that the helper accounted for every device stub defined in the
   claimed objects.  A stub that was not registered would never be
   found by the runtime, and the host call to it fails at run time, so
   every discrepancy is a link error here.  */
static bool
cuda_verify_stubs (const struct cuda_strlist *found,
		   const struct cuda_strlist *registered,
		   const struct cuda_strlist *unmatched)
{
  struct cuda_strlist reported, duplicates;
  size_t i;
  bool ok = true;

  cuda_strlist_init (&reported);
  cuda_strlist_init (&duplicates);

  /* Every stub the helper mentions must be one we found.  */
  for (i = 0; i < registered->count; i++)
    if (!cuda_strlist_has (found, registered->names[i]))
      {
	TV_MESSAGE (LDPL_INFO,
		    "the device link helper registered device stub `%s', "
		    "which is not defined in the claimed objects\n",
		    registered->names[i]);
	ok = false;
      }
  for (i = 0; i < unmatched->count; i++)
    if (!cuda_strlist_has (found, unmatched->names[i]))
      {
	TV_MESSAGE (LDPL_INFO,
		    "the device link helper reported device stub `%s', "
		    "which is not defined in the claimed objects\n",
		    unmatched->names[i]);
	ok = false;
      }

  /* Every stub we found must have been mentioned.  */
  for (i = 0; i < found->count; i++)
    if (!cuda_strlist_has (registered, found->names[i])
	&& !cuda_strlist_has (unmatched, found->names[i]))
      {
	TV_MESSAGE (LDPL_INFO,
		    "the device link helper did not report device stub `%s'\n",
		    found->names[i]);
	ok = false;
      }

  /* The same stub registered twice would register its kernel twice.  */
  for (i = 0; i < registered->count; i++)
    {
      if (cuda_strlist_count (registered, registered->names[i]) > 1
	  && !cuda_strlist_has (&duplicates, registered->names[i]))
	{
	  cuda_strlist_add (&duplicates, registered->names[i]);
	  TV_MESSAGE (LDPL_INFO,
		      "device stub `%s' is registered more than once\n",
		      registered->names[i]);
	  ok = false;
	}
    }

  /* A stub without a kernel would never be registered.  */
  for (i = 0; i < unmatched->count; i++)
    {
      TV_MESSAGE (LDPL_INFO,
		  "device stub `%s' has no matching kernel in the merged "
		  "module\n", unmatched->names[i]);
      ok = false;
    }

  /* Belt and braces: the sets must have the same size.  */
  if (registered->count + unmatched->count != found->count)
    {
      TV_MESSAGE (LDPL_INFO,
		  "the device link helper reported %lu device stubs, but the "
		  "claimed objects define %lu\n",
		  (unsigned long) (registered->count + unmatched->count),
		  (unsigned long) found->count);
      ok = false;
    }

  cuda_strlist_free (&reported);
  cuda_strlist_free (&duplicates);
  return ok;
}

/* Run the device link helper over the collected modules.  */
static enum ld_plugin_status
cuda_all_symbols_read (void)
{
  struct cuda_claimed *cl;
  size_t n_modules = 0;
  char **argv;
  size_t argc = 0;
  char *reg_obj;
  char *report_obj;
  char *image_obj;
  char *helper;
  int status = 0;
  const char *msg;

  if (cuda_claimed_list == NULL)
    {
      /* No kind 8 input: the plugin does nothing at all.  */
      return LDPS_OK;
    }

  if (cuda_plugin_helper == NULL || cuda_plugin_helper[0] == '\0')
    {
      TV_MESSAGE (LDPL_INFO,
		  "a kind 8 image was found but no device link helper was "
		  "given; use -plugin-opt=device-link=PATH\n");
      return LDPS_ERR;
    }

  for (cl = cuda_claimed_list; cl != NULL; cl = cl->next)
    n_modules++;
  if (n_modules == 0)
    return LDPS_OK;

  helper = cuda_strdup (cuda_plugin_helper);

  /* argv: helper --arch=... --module=M1 --module=M2 --object=O1 --object=O2 -o reg.o

     The modules are the extracted per-TU IR payloads and the objects are
     the original host objects, which the helper reads itself to learn
     the stub and registration symbol names.  The two lists are explicit
     and in a stable order, matched pairwise by position; the plugin
     chooses the temp file names, so no extension based guessing is
     involved.  */
  argc = 0;
  argv = cuda_calloc (2 * n_modules + 8, sizeof *argv);
  argv[argc++] = helper;
  if (cuda_plugin_archs != NULL && cuda_plugin_archs[0] != '\0')
    {
      argv[argc] = cuda_asprintf ("--arch=%s", cuda_plugin_archs);
      argc++;
    }
  reg_obj = cuda_temp_file ("reg");
  if (reg_obj == NULL)
    {
      free (argv);
      free (helper);
      return LDPS_ERR;
    }
  /* The helper writes the merged device image to its own file and leaves
     the registration object without one.  A helper that does not know
     the option still works: we then take the image out of reg.o.  */
  image_obj = cuda_temp_file ("merged");
  if (image_obj == NULL)
    {
      free (argv);
      free (helper);
      return LDPS_ERR;
    }
  /* The frontend helper takes --image-out=FILE as one argument.  */
  argv[argc] = cuda_asprintf ("--image-out=%s", image_obj);
  argc++;
  argv[argc++] = "-o";
  argv[argc++] = reg_obj;
  /* One --module= per extracted payload and one --object= per claimed
     object, matched pairwise by position.  */
  for (cl = cuda_claimed_list; cl != NULL; cl = cl->next)
    {
      argv[argc] = cuda_asprintf ("--module=%s", cl->module);
      argc++;
    }
  for (cl = cuda_claimed_list; cl != NULL; cl = cl->next)
    {
      argv[argc] = cuda_asprintf ("--object=%s", cl->path);
      argc++;
    }
  argv[argc] = NULL;

  /* Collect the device stubs defined in the claimed objects before we
     run the helper: every one of them must be accounted for.  */
  {
    struct cuda_strlist found;
    bool ok = true;

    cuda_strlist_init (&found);
    for (cl = cuda_claimed_list; cl != NULL; cl = cl->next)
      {
	unsigned char *data;
	size_t size;

	data = cuda_read_file (cl->path, &size);
	if (data == NULL)
	  {
	    TV_MESSAGE (LDPL_INFO, "cannot read %s\n", cl->path);
	    cuda_strlist_free (&found);
	    free (argv);
	    free (helper);
	    return LDPS_ERR;
	  }
	if (!cuda_collect_stubs (data, size, &found))
	  {
	    TV_MESSAGE (LDPL_INFO,
			"cannot read the symbol table of %s\n", cl->path);
	    free (data);
	    cuda_strlist_free (&found);
	    free (argv);
	    free (helper);
	    return LDPS_ERR;
	  }
	free (data);
      }

    /* Capture the helper's report.  */
    report_obj = cuda_temp_file ("report");
    if (report_obj == NULL)
      {
	cuda_strlist_free (&found);
	free (argv);
	free (helper);
	return LDPS_ERR;
      }

    /* Run the helper.  We cannot use pex_one: the plugin is a standalone
       module and ld does not export libiberty.  */
    msg = cuda_run (argv, &status, report_obj);
    if (msg != NULL || !WIFEXITED (status) || WEXITSTATUS (status) != 0)
      {
	/* Check the exit status first: a helper that died before printing
	   leaves an empty report, which must not be read as "everything
	   matched".  */
	TV_MESSAGE (LDPL_INFO, "device link helper `%s' failed: %s\n", helper,
		    msg != NULL ? msg : "non-zero exit status");
	cuda_strlist_free (&found);
	free (argv);
	free (helper);
	return LDPS_ERR;
      }
    free (argv);
    free (helper);

    /* Now check that every device stub was accounted for.  */
    {
      struct cuda_strlist registered, unmatched;

      cuda_strlist_init (&registered);
      cuda_strlist_init (&unmatched);
      if (!cuda_parse_helper_report (report_obj, &registered, &unmatched))
	TV_MESSAGE (LDPL_INFO,
		    "cannot read the report of the device link helper\n");
      else
	ok = cuda_verify_stubs (&found, &registered, &unmatched);
      cuda_strlist_free (&registered);
      cuda_strlist_free (&unmatched);
    }
    cuda_strlist_free (&found);
    if (!ok)
      return LDPS_ERR;
  }

  /* The merged image lives in the helper's --image-out file; a helper
     that does not know the option still works, because then the image
     is embedded in its output object.  Either way exactly one image
     ends up in the claimed objects.  */
  {
    unsigned char *regdata;
    unsigned char *imgdata = NULL;
    size_t regsize;
    size_t imgsize = 0;
    struct cuda_elf_sect regsect;
    const char *regname;

    imgdata = cuda_read_file (image_obj, &imgsize);
    if (imgdata != NULL && imgsize > 0)
      {
	/* The helper writes the merged image as a fatbin container, which
	   is what the .nv_fatbin section must hold.  When the helper
	   instead puts it inside its output object, the file is an ELF
	   and we take the section from it.  */
	if (cuda_get32 (imgdata) == CUDA_FATBIN_MAGIC)
	  regname = NULL;		/* a raw container: use it as is */
	else
	  {
	    regname = cuda_fatbin_section_name (imgdata, imgsize);
	    if (regname == NULL
		|| !cuda_find_section (imgdata, imgsize, regname, &regsect)
		|| regsect.offset + regsect.size > imgsize)
	      {
		TV_MESSAGE (LDPL_INFO,
			    "the device link helper produced no device image\n");
		free (imgdata);
			return LDPS_ERR;
	      }
	  }
      }
    else
      {
	/* The helper put the image inside its output object.  */
	free (imgdata);
	regdata = cuda_read_file (reg_obj, &regsize);
	if (regdata == NULL)
	  {
	    return LDPS_ERR;
	  }
	imgdata = regdata;
	imgsize = regsize;
	regname = cuda_fatbin_section_name (imgdata, imgsize);
	if (regname == NULL
	    || !cuda_find_section (imgdata, imgsize, regname, &regsect)
	    || regsect.offset + regsect.size > imgsize)
	  {
	    TV_MESSAGE (LDPL_INFO,
			"the device link helper produced no device image\n");
	    free (imgdata);
	    return LDPS_ERR;
	  }
      }

    /* Rewrite the .nv_fatbin of every claimed object with the merged
       image and hand the rewritten copies back to the linker.  */
    for (cl = cuda_claimed_list; cl != NULL; cl = cl->next)
      {
	unsigned char *data;
	size_t size;
	struct cuda_elf_sect sect;
	const char *sect_name = NULL;
	uint64_t off;
	char *out;

	data = cuda_read_file (cl->path, &size);
	if (data == NULL)
	  {
	    free (imgdata);
	    return LDPS_ERR;
	  }
	/* The section we rewrite is the fatbin section of this object.  */
	sect_name = cuda_fatbin_section_name (data, size);
	if (sect_name == NULL)
	  {
	    free (data);
	    free (imgdata);
	    return LDPS_ERR;
	  }
	if (!cuda_find_section (data, size, sect_name, &sect)
	    || sect.offset + sect.size > size)
	  {
	    free (data);
	    free (imgdata);
	    return LDPS_ERR;
	  }

	out = cuda_temp_file ("obj");
	if (out == NULL)
	  {
	    free (data);
	    free (imgdata);
	    return LDPS_ERR;
	  }

	/* Replace the fatbin section contents.  The section size stays
	   the same, so the rest of the object needs no fixup; when the
	   merged image does not fit we cannot rewrite in place and say
	   so.  */
	if (imgsize > sect.size)
	  {
	    TV_MESSAGE (LDPL_INFO,
			"the merged device image (%lu bytes) does not fit "
			"into %s of %s (%lu bytes)\n",
			(unsigned long) imgsize, sect_name, cl->path,
			(unsigned long) sect.size);
	    free (data);
	    free (imgdata);
	    return LDPS_ERR;
	  }

	memcpy (data + sect.offset, imgdata + (regname ? regsect.offset : 0), imgsize);
	/* Zero the tail so that the old image cannot be read back.  */
	memset (data + sect.offset + imgsize, 0,
		sect.size - imgsize);

	/* Update the section header's size, in place.  */
	off = cuda_sect_header_offset (data, size, sect_name);
	if (off != 0)
	  cuda_set_sect_size (data, size, off, imgsize);

	if (!cuda_write_file (out, data, size))
	  {
	    free (data);
	    free (imgdata);
	    return LDPS_ERR;
	  }
	free (data);
	cl->rewritten = out;
      }
    free (imgdata);
    /* image_obj belongs to the temp-file registry: cuda_remove_temp_files()
       unlinks and frees it, so we must not free it here.  */
  }

  /* Hand the rewritten objects to the linker, then the registration
     object: the stubs it refers to stay defined in the claimed objects.  */
  for (cl = cuda_claimed_list; cl != NULL; cl = cl->next)
    if (cl->rewritten != NULL)
      {
	int r = (*tv_add_input_file) (cl->rewritten);
	if (r != 0)
	  {
	    TV_MESSAGE (LDPL_INFO, "cannot add %s to the link\n",
			cl->rewritten);
	    return LDPS_ERR;
	  }
      }

  {
    int r = (*tv_add_input_file) (reg_obj);
    if (r != 0)
      {
	TV_MESSAGE (LDPL_INFO, "cannot add %s to the link\n", reg_obj);
	return LDPS_ERR;
      }
  }

  return LDPS_OK;
}

static enum ld_plugin_status
cuda_cleanup (void)
{
  cuda_remove_temp_files ();
  return LDPS_OK;
}

/* ------------------------------------------------------------------ */
/* Entry point.  */

enum ld_plugin_status
onload (struct ld_plugin_tv *tv)
{
  if (tv == NULL)
    return LDPS_ERR;

  while (tv->tv_tag != LDPT_NULL)
    {
      switch (tv->tv_tag)
	{
	case LDPT_MESSAGE:
	  tv_message = tv->tv_u.tv_message;
	  break;
	case LDPT_OPTION:
	  cuda_parse_option (tv->tv_u.tv_string);
	  break;
	case LDPT_REGISTER_CLAIM_FILE_HOOK:
	  tv_register_claim_file = tv->tv_u.tv_register_claim_file;
	  break;
	case LDPT_REGISTER_ALL_SYMBOLS_READ_HOOK:
	  tv_register_all_symbols_read = tv->tv_u.tv_register_all_symbols_read;
	  break;
	case LDPT_REGISTER_CLEANUP_HOOK:
	  tv_register_cleanup = tv->tv_u.tv_register_cleanup;
	  break;
	case LDPT_ADD_INPUT_FILE:
	  tv_add_input_file = tv->tv_u.tv_add_input_file;
	  break;
	default:
	  break;
	}
      tv++;
    }

  if (tv_register_claim_file && tv_register_all_symbols_read
      && tv_register_cleanup && tv_add_input_file)
    {
      (*tv_register_claim_file) (cuda_claim_file);
      (*tv_register_all_symbols_read) (cuda_all_symbols_read);
      (*tv_register_cleanup) (cuda_cleanup);
    }
  else
    {
      TV_MESSAGE (LDPL_INFO,
		  "the linker does not provide the required plugin hooks\n");
      return LDPS_ERR;
    }

  return LDPS_OK;
}
