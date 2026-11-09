/* BFD back-end for NVIDIA fatbin containers.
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

/* A fatbin is a position-independent container of cubins (ELF) and PTX
   text images, used by CUDA toolchains.  It is read-only: this backend
   exposes one BFD section per image, with the stored payload
   decompressed in bfd_get_section_contents.  Recursion into the
   contained cubins is left to the consumer (cuobjdump).  */

#include "sysdep.h"
#include <zlib.h>
#include "bfd.h"
#include "libbfd.h"
#include "nvidia-fatbin.h"
#include "cuda-nvvm.h"

#define FATBIN_MAGIC		0xBA55ED50U
#define FATBIN_VERSION		1
#define FATBIN_BASE_HEADER_SIZE	16
#define FATBIN_MIN_ENTRY_HEADER	64
#define FATBIN_MAX_ENTRIES	4096
#define FATBIN_MAX_IMAGE_SIZE	(1024 * 1024 * 1024)

struct fatbin_entry
{
  struct nvidia_fatbin_entry info;
  asection *sec;
  bfd_byte *decoded;
};

struct fatbin_tdata
{
  unsigned long magic;
  unsigned int nentries;
  struct fatbin_entry *entries;
};

#define FATBIN_TDATA_MAGIC 0x46425444UL	/* "FBTD".  */

/* Read exactly SIZE bytes at OFF, or fail.  */

static bool
fatbin_read_at (bfd *abfd, file_ptr off, void *buf, bfd_size_type size)
{
  if (bfd_seek (abfd, off, SEEK_SET) != 0)
    return false;
  return bfd_read (buf, size, abfd) == size;
}

/* Compute the size of an ELF image that is stored with trailing
   padding, and its ELF class.  AVAIL bounds the readable bytes.  */

static bfd_size_type
fatbin_elf_size (bfd *abfd, file_ptr off, bfd_size_type avail, int *bits)
{
  bfd_byte eh[64];
  bfd_size_type want = avail < sizeof (eh) ? avail : sizeof (eh);
  unsigned int shentsize, shnum;
  bfd_size_type shoff, end;

  *bits = 0;
  if (want < 52 || !fatbin_read_at (abfd, off, eh, want))
    return avail;
  if (eh[0] != 0x7f || eh[1] != 'E' || eh[2] != 'L' || eh[3] != 'F')
    return avail;

  if (eh[4] == 1)
    {
      *bits = 32;
      if (want < 52)
	return avail;
      shoff = bfd_getl32 (eh + 32);
      shentsize = bfd_getl16 (eh + 46);
      shnum = bfd_getl16 (eh + 48);
    }
  else if (eh[4] == 2)
    {
      *bits = 64;
      if (want < 64)
	return avail;
      shoff = bfd_getl64 (eh + 40);
      shentsize = bfd_getl16 (eh + 58);
      shnum = bfd_getl16 (eh + 60);
    }
  else
    return avail;

  /* Extended numbering: the real count is in sh_size of section 0.  */
  if (shnum == 0 && shoff != 0 && shentsize >= 24)
    {
      bfd_byte sh[24];
      if (fatbin_read_at (abfd, off + shoff, sh, sizeof (sh)))
	shnum = (*bits == 64 ? bfd_getl64 (sh + 32) : bfd_getl32 (sh + 20));
    }

  if (shoff == 0 || shentsize == 0 || shnum == 0)
    return avail;

  end = shoff + (bfd_size_type) shentsize * shnum;
  if (end > avail || end < shoff)
    return avail;

  return end;
}

/* Raw LZ4 block decompression (no frame header).  Returns the number of
   bytes written, or (bfd_size_type) -1 on malformed input.  */

static bfd_size_type
fatbin_lz4_decompress (const bfd_byte *src, bfd_size_type src_len,
		       bfd_byte *dst, bfd_size_type dst_len)
{
  bfd_size_type si = 0, di = 0;

  while (si < src_len)
    {
      unsigned int token = src[si++];
      bfd_size_type litlen = token >> 4;
      bfd_size_type matchlen;

      if (litlen == 15)
	{
	  unsigned int b;
	  do
	    {
	      if (si >= src_len)
		return (bfd_size_type) -1;
	      b = src[si++];
	      litlen += b;
	    }
	  while (b == 255);
	}

      if (litlen > src_len - si || litlen > dst_len - di)
	return (bfd_size_type) -1;
      memcpy (dst + di, src + si, (size_t) litlen);
      si += litlen;
      di += litlen;

      if (si >= src_len)
	break;

      if (si + 2 > src_len)
	return (bfd_size_type) -1;
      {
	unsigned int offset = src[si] | ((unsigned int) src[si + 1] << 8);
	bfd_size_type start;
	si += 2;
	if (offset == 0 || offset > di)
	  return (bfd_size_type) -1;
	start = di - offset;

	matchlen = token & 0xf;
	if (matchlen == 15)
	  {
	    unsigned int b;
	    do
	      {
		if (si >= src_len)
		  return (bfd_size_type) -1;
		b = src[si++];
		matchlen += b;
	      }
	    while (b == 255);
	  }
	matchlen += 4;
	if (matchlen > dst_len - di)
	  return (bfd_size_type) -1;

	while (matchlen-- > 0)
	  dst[di++] = dst[start++];
      }
    }

  return di;
}

/* Raw deflate decompression (no zlib header, windowBits -15).  Returns
   the number of bytes written, or (bfd_size_type) -1 on malformed
   input.  */

static bfd_size_type
fatbin_inflate (const bfd_byte *src, bfd_size_type src_len,
		bfd_byte *dst, bfd_size_type dst_len)
{
  z_stream stream;
  int status;

  memset (&stream, 0, sizeof (stream));
  if (src_len > (bfd_size_type) ((uInt) -1)
      || dst_len > (bfd_size_type) ((uInt) -1))
    return (bfd_size_type) -1;

  stream.next_in = (Bytef *) src;
  stream.avail_in = (uInt) src_len;
  stream.next_out = dst;
  stream.avail_out = (uInt) dst_len;

  status = inflateInit2 (&stream, -15);
  if (status != Z_OK)
    return (bfd_size_type) -1;

  status = inflate (&stream, Z_FINISH);
  inflateEnd (&stream);

  if (status != Z_STREAM_END || stream.total_out != dst_len)
    return (bfd_size_type) -1;

  return (bfd_size_type) stream.total_out;
}

/* Name of a compression codec, for diagnostics.  */

static const char *
fatbin_compression_name (unsigned int compression)
{
  switch (compression)
    {
    case NVIDIA_FATBIN_DEFLATE: return "deflate";
    case NVIDIA_FATBIN_LZ4: return "lz4";
    case NVIDIA_FATBIN_ZSTD: return "zstd";
    default: return "unknown";
    }
}

/* Return the entry that owns SEC, or NULL.  */

static struct fatbin_entry *
fatbin_entry_for_section (bfd *abfd, sec_ptr sec)
{
  struct fatbin_tdata *tdata = (struct fatbin_tdata *) abfd->tdata.any;
  unsigned int i;

  if (tdata == NULL || tdata->magic != FATBIN_TDATA_MAGIC)
    return NULL;

  for (i = 0; i < tdata->nentries; i++)
    if (tdata->entries[i].sec == sec)
      return &tdata->entries[i];

  return NULL;
}

/* Human-readable name of an entry kind, for diagnostics.  */

static const char *
fatbin_kind_name (unsigned int kind)
{
  switch (kind)
    {
    case NVIDIA_FATBIN_KIND_PTX:  return "PTX";
    case NVIDIA_FATBIN_KIND_ELF:  return "ELF";
    case NVIDIA_FATBIN_KIND_NVVM: return "NVVM IR";
    default:			  return "unknown";
    }
}

static bool
fatbin_get_section_contents (bfd *abfd, sec_ptr section, void *location,
			     file_ptr offset, bfd_size_type count)
{
  struct fatbin_entry *entry;
  bfd_size_type size = section->size;

  entry = fatbin_entry_for_section (abfd, section);
  if (entry == NULL)
    {
      bfd_set_error (bfd_error_bad_value);
      return false;
    }

  if (!NVIDIA_FATBIN_KIND_KNOWN (entry->info.kind))
    {
      /* Listing is supported for every kind; decoding is not, so never
	 hand back stored bytes as if they were the image.  */
      _bfd_error_handler (_("%pB: fatbin entry kind %u (%s) is not "
			    "decodable; its payload is not PTX or ELF "
			    "(no decoder for this kind)"),
			  abfd, entry->info.kind,
			  fatbin_kind_name (entry->info.kind));
      bfd_set_error (bfd_error_bad_value);
      return false;
    }

  if ((bfd_size_type) offset > size || count > size - (bfd_size_type) offset)
    {
      bfd_set_error (bfd_error_bad_value);
      return false;
    }

  if (count == 0)
    return true;

  /* NVVM IR is decoded eagerly into entry->decoded.  Returning the
     stored bytes instead would hand the caller an opaque payload; a
     NULL image means the decoder already reported why it failed.  */
  if (entry->info.kind == NVIDIA_FATBIN_KIND_NVVM && entry->decoded == NULL)
    {
      bfd_set_error (bfd_error_bad_value);
      return false;
    }

  if (entry->info.compression == 0)
    return fatbin_read_at (abfd, entry->info.payload_offset + offset,
			   location, count);

  if (entry->decoded == NULL)
    {
      bfd_byte *compressed;
      bfd_size_type got;

      if (entry->info.compression != NVIDIA_FATBIN_LZ4
	  && entry->info.compression != NVIDIA_FATBIN_DEFLATE
	  && entry->info.compression != NVIDIA_FATBIN_ZSTD)
	{
	  _bfd_error_handler (_("%pB: unsupported fatbin compression %s"),
			      abfd,
			      fatbin_compression_name (entry->info.compression));
	  bfd_set_error (bfd_error_bad_value);
	  return false;
	}

      if (entry->info.uncompressed_size == 0
	  || entry->info.uncompressed_size > FATBIN_MAX_IMAGE_SIZE)
	{
	  bfd_set_error (bfd_error_bad_value);
	  return false;
	}

      compressed = bfd_alloc (abfd, entry->info.payload_size);
      if (compressed == NULL)
	return false;
      if (!fatbin_read_at (abfd, entry->info.payload_offset, compressed,
			   entry->info.payload_size))
	{
	  bfd_set_error (bfd_error_file_truncated);
	  return false;
	}

      entry->decoded = bfd_alloc (abfd, entry->info.uncompressed_size);
      if (entry->decoded == NULL)
	return false;

      if (entry->info.compression == NVIDIA_FATBIN_LZ4)
	got = fatbin_lz4_decompress (compressed,
				     entry->info.compressed_size,
				     entry->decoded,
				     entry->info.uncompressed_size);
      else if (entry->info.compression == NVIDIA_FATBIN_ZSTD)
	got = bfd_cuda_nvvm_zstd_decompress (compressed,
					     entry->info.compressed_size,
					     entry->decoded,
					     entry->info.uncompressed_size);
      else
	got = fatbin_inflate (compressed,
			      entry->info.compressed_size,
			      entry->decoded,
			      entry->info.uncompressed_size);
      if (got != entry->info.uncompressed_size)
	{
	  _bfd_error_handler (_("%pB: corrupt %s payload in fatbin image"),
			      abfd,
			      fatbin_compression_name (entry->info.compression));
	  entry->decoded = NULL;
	  bfd_set_error (bfd_error_bad_value);
	  return false;
	}
    }

  memcpy (location, entry->decoded + offset, (size_t) count);
  return true;
}

/* Validate and enumerate the container.  Returns the number of entries
   or (unsigned int) -1 on a malformed container.  */

static unsigned int
fatbin_count_entries (bfd *abfd, bfd_size_type header_size,
		      bfd_size_type total)
{
  bfd_size_type pos = header_size;
  unsigned int count = 0;

  while (pos + FATBIN_MIN_ENTRY_HEADER <= total)
    {
      bfd_byte eh[FATBIN_MIN_ENTRY_HEADER];
      unsigned int kind, hsize;
      bfd_size_type psize;

      if (!fatbin_read_at (abfd, pos, eh, sizeof (eh)))
	return (unsigned int) -1;

      kind = bfd_getl16 (eh);
      hsize = bfd_getl32 (eh + 4);
      psize = bfd_getl32 (eh + 8);

      if (kind == 0)
	break;
      /* Every nonzero kind is a real entry.  Unknown kinds (NVVM IR
	 today) must still be counted and listed: dropping them here
	 would silently truncate the container and hide every following
	 image.  Their payloads are reported as undecodable when read.  */
      if (hsize < FATBIN_MIN_ENTRY_HEADER)
	return (unsigned int) -1;
      if (pos + hsize > total)
	return (unsigned int) -1;
      if (psize > total - (pos + hsize))
	return (unsigned int) -1;

      if (++count > FATBIN_MAX_ENTRIES)
	return (unsigned int) -1;

      pos = pos + hsize + psize;
    }

  return count;
}

static bfd_cleanup
fatbin_object_p (bfd *abfd)
{
  bfd_byte hdr[FATBIN_BASE_HEADER_SIZE];
  bfd_size_type header_size, fat_size, total, file_size;
  struct fatbin_tdata *tdata;
  unsigned int nentries, i;

  if (!fatbin_read_at (abfd, 0, hdr, sizeof (hdr)))
    {
      bfd_set_error (bfd_error_wrong_format);
      return NULL;
    }

  if (bfd_getl32 (hdr) != FATBIN_MAGIC
      || bfd_getl16 (hdr + 4) != FATBIN_VERSION)
    {
      bfd_set_error (bfd_error_wrong_format);
      return NULL;
    }

  header_size = bfd_getl16 (hdr + 6);
  fat_size = bfd_getl64 (hdr + 8);
  file_size = bfd_get_size (abfd);

  if (header_size < FATBIN_BASE_HEADER_SIZE || fat_size > file_size)
    {
      bfd_set_error (bfd_error_file_truncated);
      return NULL;
    }

  total = FATBIN_BASE_HEADER_SIZE + fat_size;
  if (total > file_size || total < fat_size)
    {
      bfd_set_error (bfd_error_file_truncated);
      return NULL;
    }

  nentries = fatbin_count_entries (abfd, header_size, total);
  if (nentries == (unsigned int) -1)
    {
      bfd_set_error (bfd_error_file_truncated);
      return NULL;
    }

  tdata = bfd_alloc (abfd, sizeof (*tdata));
  if (tdata == NULL)
    return NULL;
  tdata->magic = FATBIN_TDATA_MAGIC;
  tdata->nentries = nentries;
  tdata->entries = NULL;
  abfd->tdata.any = tdata;

  if (nentries != 0)
    {
      tdata->entries = bfd_alloc (abfd,
				  (bfd_size_type) nentries * sizeof (*tdata->entries));
      if (tdata->entries == NULL)
	return NULL;
      memset (tdata->entries, 0,
	      (size_t) nentries * sizeof (*tdata->entries));
    }

  {
    bfd_size_type pos = header_size;

    for (i = 0; i < nentries; i++)
      {
	bfd_byte eh[FATBIN_MIN_ENTRY_HEADER];
	unsigned int kind, hsize, sm, bits = 0, compression;
	unsigned long long flags;
	bfd_size_type psize, csize, usize, logical, avail;
	file_ptr payload;
	asection *sec;
	bfd_byte *decoded = NULL;
	char name[64];
	size_t namelen;

	if (!fatbin_read_at (abfd, pos, eh, sizeof (eh)))
	  {
	    bfd_set_error (bfd_error_file_truncated);
	    return NULL;
	  }

	kind = bfd_getl16 (eh);
	hsize = bfd_getl32 (eh + 4);
	psize = bfd_getl32 (eh + 8);
	csize = bfd_getl32 (eh + 16);
	sm = bfd_getl32 (eh + 28);
	flags = bfd_getl64 (eh + 40);
	usize = bfd_getl64 (eh + 56);
	payload = pos + hsize;
	avail = psize;

	if (kind == NVIDIA_FATBIN_KIND_ELF)
	  logical = fatbin_elf_size (abfd, payload, avail, &bits);
	else if (kind == NVIDIA_FATBIN_KIND_PTX)
	  {
	    bfd_byte *text = bfd_alloc (abfd, psize);
	    if (text == NULL)
	      return NULL;
	    if (!fatbin_read_at (abfd, payload, text, psize))
	      {
		bfd_set_error (bfd_error_file_truncated);
		return NULL;
	      }
	    logical = strnlen ((char *) text, (size_t) psize);
	  }
	else
	  logical = psize;

	compression = (unsigned int) (flags & NVIDIA_FATBIN_COMP_MASK);
	if (!NVIDIA_FATBIN_KIND_KNOWN (kind))
	  {
	    /* The payload format of an unknown kind is not understood, so
	       its flags must not be interpreted as a known codec: the NVVM
	       entries carry 0x18011, whose 0x8000 bit would otherwise be
	       reported as zstd.  The entry stays listable and reading its
	       contents fails closed with the kind in the message.  */
	    compression = 0;
	    logical = psize;
	  }
	else if (compression != 0 && usize != 0)
	  {
	    if (usize > FATBIN_MAX_IMAGE_SIZE || csize > psize)
	      {
		bfd_set_error (bfd_error_bad_value);
		return NULL;
	      }
	    logical = usize;
	  }
	else
	  compression = 0;

	/* Decompress the image eagerly.  The section contents are the
	   decompressed image, which lets objdump -s and bfd_openr_iovec
	   see a real cubin/PTX file, and a compressed ELF entry hides
	   its ELF class until decoded.

	   A kind 8 entry is NOT handled here: its payload is zstd and then
	   a stream cipher, so it has to be unwrapped in the order the
	   format defines (see the NVVM block below).  */
	if (compression != 0 && csize != 0 && usize != 0
	    && kind != NVIDIA_FATBIN_KIND_NVVM)
	  {
	    bfd_byte *cbuf = bfd_alloc (abfd, csize);
	    bfd_byte *dbuf = bfd_alloc (abfd, usize);

	    if (cbuf == NULL || dbuf == NULL)
	      return NULL;
	    if (!fatbin_read_at (abfd, payload, cbuf, csize))
	      {
		bfd_set_error (bfd_error_file_truncated);
		return NULL;
	      }
	    if (compression == NVIDIA_FATBIN_LZ4
		&& fatbin_lz4_decompress (cbuf, csize, dbuf, usize) == usize)
	      decoded = dbuf;
	    else if (compression == NVIDIA_FATBIN_DEFLATE
		     && fatbin_inflate (cbuf, csize, dbuf, usize) == usize)
	      decoded = dbuf;
	    else if (compression == NVIDIA_FATBIN_ZSTD
		     && bfd_cuda_nvvm_zstd_decompress (cbuf, csize, dbuf,
						     usize) == usize)
	      decoded = dbuf;
	    else if (compression != NVIDIA_FATBIN_LZ4
		     && compression != NVIDIA_FATBIN_DEFLATE
		     && compression != NVIDIA_FATBIN_ZSTD)
	      /* An unknown codec: the entry stays visible in objdump -h and
		 cuobjdump -l, but its contents cannot be read.  */
	      decoded = NULL;
	    else
	      {
		_bfd_error_handler (_("%pB: corrupt %s payload in fatbin image"),
				    abfd, fatbin_compression_name (compression));
		bfd_set_error (bfd_error_bad_value);
		return NULL;
	      }
	  }

	/* NVVM IR is compressed and then passed through a byte cipher.
	   Undo both layers here so the section carries plain LLVM
	   bitcode, which is what readers (and the LTO pipeline) want.
	   The logical size changes: the bitcode is shorter than the
	   envelope that carries it.  */
	if (kind == NVIDIA_FATBIN_KIND_NVVM)
	  {
	    bfd_byte *nvbuf;
	    bfd_byte *bc = NULL;
	    bfd_size_type bc_size = 0;
	    bfd_size_type nvsize = csize != 0 ? csize : usize;

	    nvbuf = bfd_alloc (abfd, nvsize);
	    if (nvbuf == NULL)
	      return NULL;
	    if (!fatbin_read_at (abfd, payload, nvbuf, nvsize))
	      {
		bfd_set_error (bfd_error_file_truncated);
		return NULL;
	      }
	    bool ok = false;

	    if (csize == 0)
	      /* --compress-mode=none stores the IR unwrapped.  */
	      ok = ((bc = (bfd_byte *) bfd_cuda_nvvm_find_bitcode
		     (nvbuf, nvsize, &bc_size)) != NULL);
	    else if (hsize < 0x34)
	      _bfd_error_handler
		(_("%pB: kind 8 entry header is too short to hold the "
		   "cipher seed"), abfd);
	    else
	      {
		/* The cipher seed is per compile and recorded in the
		   entry header at +0x30; it is not a property of the
		   format, so it must be read rather than assumed.  */
		bfd_byte raw[4];
		unsigned int seed;

		if (!fatbin_read_at (abfd, pos + 0x30, raw, sizeof (raw)))
		  ok = false;
		else
		  {
		    seed = bfd_getl32 (raw);
		    ok = bfd_cuda_nvvm_decode (abfd, nvbuf, nvsize, usize,
					       seed, &bc, &bc_size);
		  }
	      }

	    if (ok)
	      {
		decoded = bc;
		logical = bc_size;
	      }
	    else
	      decoded = NULL;
	  }

	if (kind == NVIDIA_FATBIN_KIND_ELF && bits == 0 && decoded != NULL
	    && usize >= 6
	    && decoded[0] == 0x7f && decoded[1] == 'E'
	    && decoded[2] == 'L' && decoded[3] == 'F')
	  bits = decoded[4] == 2 ? 64 : 32;

	if (kind == NVIDIA_FATBIN_KIND_ELF && bits != 0)
	  namelen = snprintf (name, sizeof (name), ".cubin.sm_%u.elf%u",
			      sm, bits);
	else if (kind == NVIDIA_FATBIN_KIND_PTX)
	  namelen = snprintf (name, sizeof (name), ".ptx.sm_%u", sm);
	else if (kind == NVIDIA_FATBIN_KIND_NVVM)
	  namelen = snprintf (name, sizeof (name), ".nvvm.sm_%u", sm);
	else
	  namelen = snprintf (name, sizeof (name), ".kind%u.image.%u",
			      kind, i);

	if (namelen >= sizeof (name))
	  return NULL;

	{
	  char *secname = bfd_alloc (abfd, (bfd_size_type) namelen + 1);

	  if (secname == NULL)
	    return NULL;
	  memcpy (secname, name, namelen + 1);
	  sec = bfd_make_section_anyway (abfd, secname);
	}
	if (sec == NULL)
	  return NULL;
	if (!bfd_set_section_size (sec, logical)
	    || !bfd_set_section_flags (sec,
				       SEC_HAS_CONTENTS | SEC_READONLY
				       | SEC_DATA))
	  return NULL;
	sec->filepos = payload;
	sec->alignment_power = 3;

	if (decoded != NULL)
	  {
	    sec->contents = decoded;
	    sec->flags |= SEC_IN_MEMORY;
	  }
	/* Do not set SEC_IN_MEMORY when the payload could not be decoded.
	   bfd_get_section_contents() short-circuits on SEC_IN_MEMORY with
	   NULL contents (bfd/section.c), so the reader would see a generic
	   invalid-operation error instead of the codec- or kind-specific
	   message that fatbin_get_section_contents() produces.  The
	   section keeps its logical size, so the limit check passes and
	   the target's reader is reached.  */

	tdata->entries[i].info.kind = kind;
	tdata->entries[i].info.sm = sm;
	tdata->entries[i].info.elf_bits = bits;
	tdata->entries[i].info.compression = compression;
	tdata->entries[i].info.flags = flags;
	tdata->entries[i].info.payload_offset = payload;
	tdata->entries[i].info.payload_size = psize;
	tdata->entries[i].info.compressed_size = csize;
	tdata->entries[i].info.uncompressed_size = usize;
	tdata->entries[i].info.size = logical;
	tdata->entries[i].sec = sec;
	tdata->entries[i].decoded = decoded;

	pos = payload + psize;
      }
  }

  abfd->flags |= EXEC_P;
  abfd->start_address = 0;

  return _bfd_no_cleanup;
}

/* Allocate empty private data; used when a BFD is created rather than
   read.  Writing is not supported.  */

static bool
fatbin_set_arch_mach (bfd *abfd, enum bfd_architecture arch,
		      unsigned long mach)
{
  return bfd_default_set_arch_mach (abfd, arch, mach);
}

static bool
fatbin_set_section_contents (bfd *abfd ATTRIBUTE_UNUSED,
			     sec_ptr section ATTRIBUTE_UNUSED,
			     const void *location ATTRIBUTE_UNUSED,
			     file_ptr offset ATTRIBUTE_UNUSED,
			     bfd_size_type count ATTRIBUTE_UNUSED)
{
  bfd_set_error (bfd_error_invalid_operation);
  return false;
}

static bool
fatbin_mkobject (bfd *abfd)
{
  struct fatbin_tdata *tdata;

  tdata = bfd_alloc (abfd, sizeof (*tdata));
  if (tdata == NULL)
    return false;
  tdata->magic = FATBIN_TDATA_MAGIC;
  tdata->nentries = 0;
  tdata->entries = NULL;
  abfd->tdata.any = tdata;
  return true;
}

bool
bfd_nvidia_fatbin_entry_info (asection *sec, struct nvidia_fatbin_entry *out)
{
  struct fatbin_entry *entry;

  if (sec == NULL || sec->owner == NULL)
    return false;

  entry = fatbin_entry_for_section (sec->owner, sec);
  if (entry == NULL)
    return false;

  *out = entry->info;
  return true;
}

const bfd_target fatbin_vec =
{
  "nvidia-fatbin",		/* Name.  */
  bfd_target_unknown_flavour,
  BFD_ENDIAN_LITTLE,		/* Target byte order.  */
  BFD_ENDIAN_LITTLE,		/* Target headers byte order.  */
  EXEC_P,			/* Object flags.  */
  SEC_HAS_CONTENTS | SEC_READONLY | SEC_DATA,	/* Section flags.  */
  0,				/* Leading underscore.  */
  ' ',				/* AR_pad_char.  */
  16,				/* AR_max_namelen.  */
  0,				/* Match priority.  */
  TARGET_KEEP_UNUSED_SECTION_SYMBOLS,
  false,			/* Merge sections.  */

  bfd_getl64, bfd_getl_signed_64, bfd_putl64,
  bfd_getl32, bfd_getl_signed_32, bfd_putl32,
  bfd_getl16, bfd_getl_signed_16, bfd_putl16,	/* Data.  */
  bfd_getl64, bfd_getl_signed_64, bfd_putl64,
  bfd_getl32, bfd_getl_signed_32, bfd_putl32,
  bfd_getl16, bfd_getl_signed_16, bfd_putl16,	/* Hdrs.  */

  {
    _bfd_dummy_target,
    fatbin_object_p,		/* bfd_check_format.  */
    _bfd_dummy_target,
    _bfd_dummy_target,
  },
  {
    _bfd_bool_bfd_false_error,
    fatbin_mkobject,		/* bfd_set_format.  */
    _bfd_bool_bfd_false_error,
    _bfd_bool_bfd_false_error,
  },
  {
    _bfd_bool_bfd_false_error,	/* bfd_write_contents.  */
    _bfd_bool_bfd_false_error,
    _bfd_bool_bfd_false_error,
    _bfd_bool_bfd_false_error,
  },

  _bfd_generic_close_and_cleanup,
  _bfd_generic_bfd_free_cached_info,
  _bfd_generic_new_section_hook,
  fatbin_get_section_contents,

  BFD_JUMP_TABLE_COPY (_bfd_generic),
  BFD_JUMP_TABLE_CORE (_bfd_nocore),
  BFD_JUMP_TABLE_ARCHIVE (_bfd_noarchive),
  BFD_JUMP_TABLE_SYMBOLS (_bfd_nosymbols),
  BFD_JUMP_TABLE_RELOCS (_bfd_norelocs),
  BFD_JUMP_TABLE_WRITE (fatbin),
  BFD_JUMP_TABLE_LINK (_bfd_nolink),
  BFD_JUMP_TABLE_DYNAMIC (_bfd_nodynamic),

  NULL,

  NULL
};
