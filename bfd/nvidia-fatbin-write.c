/* Writing NVIDIA fatbin containers.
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
   Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston,
   MA 02110-1301, USA.  */

/* A fatbin is a container of images: PTX text, ELF cubins and NVVM IR.
   This file builds such containers; the reader is in nvidia-fatbin.c.

   The container layout (little endian) is:

     header  { u32 magic = 0xBA55ED50, u16 version = 1,
               u16 header_size = 16, u64 fat_size }
     entry   { u16 kind, u16 version = 0x0101, u32 header_size = 80,
               u32 payload_size, u32 unknown0, u32 compressed_size,
               u32 unknown1 = 64, u32 ptx_version, u32 sm,
               u32 bit_width, u32 unknown3, u64 flags, u64 unknown5,
               u64 uncompressed_size, u64 unknown6 = 0x48, 8 reserved }
     payload  the stored bytes, zero-padded to a multiple of 8

   `fat_size` counts the bytes after the 16-byte container header.  */

#include "sysdep.h"
#include "bfd.h"
#include "libbfd.h"
#include "nvidia-fatbin.h"
#include "cuda-nvvm.h"

#define FATBIN_W_MAGIC		0xBA55ED50U
#define FATBIN_W_VERSION	1
#define FATBIN_W_HEADER_SIZE	16
#define FATBIN_W_ENTRY_SIZE	80

/* Flags of the entry header.  Bit 0 marks a 64-bit host, bit 4 Linux,
   and the compression bits say which codec the payload uses.  The LTO
   marker (bit 16) is set on the kind 8 entries NVIDIA's packer writes.  */

#define FATBIN_W_FLAG_64BIT	0x0001ULL
#define FATBIN_W_FLAG_LINUX	0x0010ULL
#define FATBIN_W_FLAG_LTO	0x10000ULL
#define FATBIN_W_FLAG_ZSTD	0x8000ULL

/* The version word NVIDIA records in a kind 8 entry.  It is the PTX
   version the module was compiled for.  */

#define FATBIN_W_NVVM_PTX_VERSION 0x00010043U

/* Write a little endian 16/32/64-bit value.  */

static void
fatbin_put16 (bfd_byte *p, unsigned int v)
{
  p[0] = (bfd_byte) (v & 0xff);
  p[1] = (bfd_byte) ((v >> 8) & 0xff);
}

static void
fatbin_put32 (bfd_byte *p, unsigned long v)
{
  p[0] = (bfd_byte) (v & 0xff);
  p[1] = (bfd_byte) ((v >> 8) & 0xff);
  p[2] = (bfd_byte) ((v >> 16) & 0xff);
  p[3] = (bfd_byte) ((v >> 24) & 0xff);
}

static void
fatbin_put64 (bfd_byte *p, unsigned long long v)
{
  fatbin_put32 (p, (unsigned long) (v & 0xffffffffU));
  fatbin_put32 (p + 4, (unsigned long) ((v >> 32) & 0xffffffffU));
}

/* Normalise PTX the way NVIDIA's packer does.

   The rules were derived by comparing our output with the system
   fatbinary, byte for byte:

     - the .version line is kept in the text, and its value is recorded
       in the entry header as well;
     - a comment starts at "//" and runs to the end of the line, but
       only outside a double-quoted string;
     - leading whitespace is dropped, and a run of spaces or tabs
       outside a string becomes a single space;
     - the text is NUL terminated.

   A file without a .version is refused, like the system tool.

   The normalised text is written to *OUT, which the caller frees, and
   its length to *OUT_SIZE.  The version word is stored in *VERSION.  */

bool
bfd_nvidia_fatbin_normalise_ptx (const char *text, bfd_size_type text_size,
				  bfd_byte **out, bfd_size_type *out_size,
				  unsigned int *version)
{
  bfd_byte *buf;
  bfd_size_type pos = 0;
  bfd_size_type i = 0;
  unsigned int vers = 0;
  bool in_string = false;
  bool have_version = false;

  *out = NULL;
  *out_size = 0;

  /* The result is never longer than the input plus the terminator.  */
  buf = (bfd_byte *) bfd_malloc (text_size + 1);
  if (buf == NULL)
    return false;

  while (i < text_size)
    {
      bfd_size_type line_start = i;
      bfd_size_type line_end;

      /* Find the end of this line.  */
      line_end = i;
      while (line_end < text_size && text[line_end] != '\n')
	line_end++;

      /* Look for a .version directive on this line.  Only the first
	 one counts, and only outside a string.  */
      if (!have_version)
	{
	  bfd_size_type k;

	  for (k = line_start; k + 1 < line_end; k++)
	    if (text[k] == '.' && strncmp (text + k, ".version", 8) == 0)
	      {
		unsigned long major = 0, minor = 0;

		if (sscanf (text + k + 8, " %lu.%lu", &major, &minor) == 2)
		  {
		    vers = (unsigned int) ((major << 16) | (minor & 0xffff));
		    have_version = true;
		  }
		break;
	      }
	}

      /* Copy the line, stripping the comment and collapsing the
	 whitespace.  The leading whitespace goes away entirely: a
	 tab-indented statement becomes a flush-left one.  */
      {
	bfd_size_type k = line_start;

	while (k < line_end
	       && (text[k] == ' ' || text[k] == '\t'))
	  k++;

	while (k < line_end)
	  {
	    char c = text[k];

	    if (c == '"')
	      {
		in_string = !in_string;
		buf[pos++] = (bfd_byte) c;
		k++;
	      }
	    else if (!in_string && c == '/' && k + 1 < line_end
		     && text[k + 1] == '/')
	      break;
	    else if (!in_string && (c == ' ' || c == '\t'))
	      {
		/* One space for a run of blanks.  */
		buf[pos++] = ' ';
		while (k + 1 < line_end
		       && (text[k + 1] == ' ' || text[k + 1] == '\t'))
		  k++;
		k++;
	      }
	    else
	      {
		buf[pos++] = (bfd_byte) c;
		k++;
	      }
	  }

	/* The newline itself is kept.  */
	if (line_end < text_size)
	  buf[pos++] = '\n';
      }

      i = line_end + 1;
    }

  if (!have_version)
    {
      free (buf);
      return false;
    }

  buf[pos++] = '\0';
  *out = buf;
  *out_size = pos;
  if (version != NULL)
    *version = vers;
  return true;
}

/* Build one entry of a container.  PAYLOAD and PAYLOAD_SIZE are the
   stored bytes, COMPRESSED_SIZE the number of them that are real (0
   when the image is stored raw), and UNCOMPRESSED_SIZE the size of the
   image before compression.  Returns the number of bytes written to BUF,
   which must have room for FATBIN_W_ENTRY_SIZE + padded payload.  */

static bfd_size_type
fatbin_build_entry (bfd_byte *buf, unsigned int kind, unsigned int sm,
		    unsigned int ptx_version, const bfd_byte *payload,
		    bfd_size_type payload_size, bfd_size_type compressed_size,
		    bfd_size_type uncompressed_size, unsigned long long flags,
		    unsigned int seed)
{
  bfd_size_type psize = (payload_size + 7) & ~(bfd_size_type) 7;
  bfd_byte *e = buf;

  fatbin_put16 (e + 0, kind);
  fatbin_put16 (e + 2, 0x0101);
  fatbin_put32 (e + 4, FATBIN_W_ENTRY_SIZE);
  fatbin_put32 (e + 8, (unsigned long) psize);
  fatbin_put32 (e + 12, 0);
  fatbin_put32 (e + 16, (unsigned long) compressed_size);
  fatbin_put32 (e + 20, 64);	/* u1: the bit width of the target.  */
  fatbin_put32 (e + 24, ptx_version);
  fatbin_put32 (e + 28, sm);
  fatbin_put32 (e + 32, 0);
  fatbin_put32 (e + 36, 0);
  fatbin_put64 (e + 40, flags);
  /* The cipher seed of a kind 8 entry is recorded at +0x30, which is where
     a reader looks for it.  Do not confuse this with the envelope's own
     +0x28: that one is zeroed inside the compressed payload, while here
     +0x28 is the flags field written just above.  */
  fatbin_put64 (e + 48, 0);
  fatbin_put32 (e + 0x30, seed);
  fatbin_put64 (e + 56, (unsigned long long) uncompressed_size);
  fatbin_put64 (e + 64, 0x48);
  memset (e + 72, 0, 8);

  memcpy (e + FATBIN_W_ENTRY_SIZE, payload, payload_size);
  if (psize > payload_size)
    memset (e + FATBIN_W_ENTRY_SIZE + payload_size, 0, psize - payload_size);

  return FATBIN_W_ENTRY_SIZE + psize;
}

/* Write a container holding the given images.

   IMAGES holds NIMAGES descriptors; each names the kind, the target
   architecture and the bytes to store.  For a kind 1 image the text is
   normalised as NVIDIA's packer does; for a kind 8 image the bytes are
   either stored as they are (when ENCODING is false) or wrapped in the
   TLV envelope, compressed and obfuscated (when it is true).

   The result is written to *OUT, which the caller frees, and its length
   to *OUT_SIZE.  Returns false on failure with a diagnostic issued.  */

bool
bfd_nvidia_fatbin_write (bfd *abfd,
			  struct bfd_nvidia_fatbin_image *images,
			  unsigned int nimages, bool is_64, bool encoding,
			  bfd_byte **out, bfd_size_type *out_size)
{
  bfd_byte *buf = NULL;
  bfd_size_type total = 0;
  bfd_size_type pos;
  unsigned int i;
  bool ok = true;

  /* The payload of each entry is built first: its size is not known
     before the image has been normalised and compressed, and the
     container has to be sized from the payloads, not from the inputs.  */
  for (i = 0; i < nimages; i++)
    {
      struct bfd_nvidia_fatbin_image *img = &images[i];
      bfd_byte **payloads = img->payload_slot;

      /* Every entry records the host it was built for.  */
      img->flags = FATBIN_W_FLAG_LINUX;
      if (is_64)
	img->flags |= FATBIN_W_FLAG_64BIT;

      switch (img->kind)
	{
	case NVIDIA_FATBIN_KIND_PTX:
	  {
	    bfd_byte *text = NULL;
	    bfd_size_type text_size = 0;
	    unsigned int version = 0;

	    if (!bfd_nvidia_fatbin_normalise_ptx
		((const char *) img->data, img->size, &text, &text_size,
		 &version))
	      {
		_bfd_error_handler
		  (_("%pB: %s: cannot find a .version directive; the "
		     "system fatbinary refuses such PTX as well"),
		   abfd, img->name ? img->name : "PTX image");
		bfd_set_error (bfd_error_bad_value);
		return false;
	      }

	    /* NVIDIA's packer compresses the PTX with zstd and records
	       the codec in the flags.  */
	    {
	      bfd_size_type bound = bfd_cuda_nvvm_zstd_compress_bound (text_size);
	      bfd_byte *zst;

	      if (bound == 0)
		{
		  _bfd_error_handler
		    (_("%pB: cannot encode PTX: libzstd is not available"),
		     abfd);
		  bfd_set_error (bfd_error_missing_dso);
		  free (text);
		  return false;
		}
	      zst = (bfd_byte *) bfd_malloc (bound);
	      if (zst == NULL)
		{
		  free (text);
		  return false;
		}
	      /* Level 5 is what the system fatbinary uses.  Measured on a
		 4350-byte PTX: only level 5 reproduces NVIDIA's payload byte
		 for byte; levels 1-4 and 6-19 each give a different stream
		 and a different size.  */
	      img->compressed_size = bfd_cuda_nvvm_zstd_compress (text, text_size,
								zst, bound, 5);
	      if (img->compressed_size == (bfd_size_type) -1)
		{
		  _bfd_error_handler (_("%pB: cannot compress PTX"), abfd);
		  bfd_set_error (bfd_error_bad_value);
		  free (zst);
		  free (text);
		  return false;
		}
	      *payloads = zst;
	      img->payload_size = img->compressed_size;
	      img->uncompressed_size = text_size;
	      img->ptx_version = version;
	      img->flags |= FATBIN_W_FLAG_ZSTD;
	      free (text);
	    }
	    break;
	  }

	case NVIDIA_FATBIN_KIND_NVVM:
	  if (encoding)
	    {
	      /* Wrap the module in the envelope, compress it and pass the
		 result through the stream cipher.  */
	      bfd_byte *stored = NULL;
	      bfd_size_type stored_size = 0;

	      if (!bfd_cuda_nvvm_encode (abfd, img->data, img->size,
					  img->seed, 5, &stored, &stored_size,
					  NULL))
		return false;
	      *payloads = stored;
	      img->payload_size = stored_size;
	      img->compressed_size = stored_size;
	      /* The uncompressed size is the size of the stream that
		 comes out of zstd: the envelope plus the module, not
		 the module alone.  */
	      img->uncompressed_size = BFD_CUDA_NVVM_ENVELOPE_SIZE + img->size;
	      img->flags |= FATBIN_W_FLAG_LTO | FATBIN_W_FLAG_ZSTD;
	      img->ptx_version = FATBIN_W_NVVM_PTX_VERSION;
	    }
	  else
	    {
	      /* Store the bytes as they are.  */
	      *payloads = (bfd_byte *) img->data;
	      img->payload_size = img->size;
	      img->compressed_size = 0;
	      img->uncompressed_size = img->size;
	      img->flags |= FATBIN_W_FLAG_LTO;
	      img->ptx_version = FATBIN_W_NVVM_PTX_VERSION;
	    }
	  break;

	case NVIDIA_FATBIN_KIND_ELF:
	  *payloads = (bfd_byte *) img->data;
	  img->payload_size = img->size;
	  img->compressed_size = 0;
	  img->uncompressed_size = img->size;
	  break;

	default:
	  _bfd_error_handler (_("%pB: cannot write a fatbin image of "
				"kind %u"), abfd, img->kind);
	  bfd_set_error (bfd_error_bad_value);
	  return false;
	}
    }

  /* Now the container can be sized.  */
  for (i = 0; i < nimages; i++)
    {
      bfd_size_type psize = (images[i].payload_size + 7)
			   & ~(bfd_size_type) 7;

      total += FATBIN_W_ENTRY_SIZE + psize;
    }

  buf = (bfd_byte *) bfd_malloc (FATBIN_W_HEADER_SIZE + total);
  if (buf == NULL)
    {
      ok = false;
      goto done;
    }

  pos = FATBIN_W_HEADER_SIZE;
  for (i = 0; i < nimages; i++)
    {
      const struct bfd_nvidia_fatbin_image *img = &images[i];

      pos += fatbin_build_entry (buf + pos, img->kind, img->sm,
				 img->ptx_version, *img->payload_slot,
				 img->payload_size, img->compressed_size,
				 img->uncompressed_size, img->flags, img->seed);
    }

  fatbin_put32 (buf, FATBIN_W_MAGIC);
  fatbin_put16 (buf + 4, FATBIN_W_VERSION);
  fatbin_put16 (buf + 6, FATBIN_W_HEADER_SIZE);
  fatbin_put64 (buf + 8, (unsigned long long) total);

  *out = buf;
  *out_size = FATBIN_W_HEADER_SIZE + total;

 done:
  for (i = 0; i < nimages; i++)
    {
      bfd_byte *payload = *images[i].payload_slot;

      /* Only the buffer this function allocated with bfd_malloc is
	 released here.  The NVVM payload comes from bfd_alloc, whose
	 memory belongs to ABFD and is freed when the BFD is closed, and
	 a payload that points into the caller's image is not ours at
	 all.  */
      if (images[i].kind == NVIDIA_FATBIN_KIND_PTX && payload != NULL)
	free (payload);
      *images[i].payload_slot = NULL;
    }
  return ok;
}
