/* NVVM IR (LTO) payload decoding for the NVIDIA fatbin target.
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

/* A fatbin entry of kind 8 holds NVVM IR, the input of the CUDA LTO
   pipeline.  Three layers stack up:

     stored = cipher ( zstd ( envelope ( bitcode ) ) )

   The cipher and the envelope are produced by cicc; the zstd layer is
   added by the fatbin packer.  All three are reversible with the keys
   and constants below, which come from disassembling CUDA 13.5
   fatbinary and from diffing the encoder against the decoder; see
   nvbinutils/docs/spec-nvvm-container.md for the derivation and the
   evidence.

   The cipher is byte-oriented and length preserving, which is why the
   stored payload can never be fed to a standard decompressor.  Its
   state is a 32-bit LCG whose output is folded into a running byte
   through a 256-byte substitution box.  */

#include "sysdep.h"
#ifdef HAVE_ZSTD
#include <zstd.h>
#else
#include <dlfcn.h>
#endif
#include "bfd.h"
#include "libbfd.h"
#include "cuda-nvvm.h"

/* Magic of the TLV envelope cicc wraps around the module.  */

#define NVVM_ENVELOPE_MAGIC	0x7F4E43EDu

/* Magic of an LLVM bitcode module, and the version field that must
   follow it.  */

static const unsigned char nvvm_bitcode_magic[4] =
  { 'B', 'C', 0xC0, 0xDE };

/* LCG parameters of the obfuscator (fatbinary 0x211D0).  */

#define NVVM_LCG_MUL	0x41C64E6Du
#define NVVM_LCG_ADD	0x3039u

/* Largest IR image we are willing to allocate.  */

#define NVVM_MAX_IMAGE	(1024 * 1024 * 1024)

/* Substitution boxes.  The decoder uses the box that appears at
   fatbinary .rodata 0x1286A0; the encoder box at 0x1287A0 is kept for
   symmetry and for the round-trip test suite.  Both are 256-byte
   permutations.  They are data, not code: without them no invariant of
   the format can be recovered, and they are reproduced here verbatim so
   that decoding needs nothing from NVIDIA's binaries.  */

static const unsigned char nvidia_nvvm_sbox_dec[256] =
{
#include "cuda-nvvm-sbox-dec.inc"
};

/* The cipher's running byte starts at the complement of the seed's low
   byte.  It is derived, never stored, so this rule lives in one place.  */

unsigned int
bfd_cuda_nvvm_cl_from_seed (unsigned int seed)
{
  return (~seed) & 0xff;
}

/* Invert the post-zstd stream cipher.  The forward transform folds each
   plaintext byte into a running value CL (CL ^= SBOX[b ^ key]; out =
   CL), so the original byte follows from a pair of consecutive CL
   values; SBOX_DEC is exactly that inverse permutation.  */

void
bfd_cuda_nvvm_deobfuscate (const bfd_byte *in, bfd_size_type size,
			   unsigned int seed, unsigned int cl0, bfd_byte *out)
{
  unsigned int slot = seed;
  unsigned int state = 0;
  unsigned int counter = 1;
  unsigned int cl = cl0 & 0xff;
  bfd_size_type i;

  for (i = 0; i < size; i++)
    {
      unsigned int c = in[i];
      unsigned int key;

      counter -= 1;
      if (counter == 0)
	{
	  slot = slot * NVVM_LCG_MUL + NVVM_LCG_ADD;
	  state = slot;
	  counter = 4;
	}
      else
	state >>= 8;

      key = state & 0xff;
      out[i] = (bfd_byte) (nvidia_nvvm_sbox_dec[(c ^ cl) & 0xff] ^ key);
      cl = c;
    }
}

/* Decompress a zstd frame.  Returns the number of bytes produced, or
   (bfd_size_type) -1 on failure.

   zstd is optional in binutils: when the tree is configured with it the
   calls go straight to libzstd.  Otherwise the library is looked up at
   run time, because the payloads we decode here come from a CUDA
   toolkit that always ships libzstd.so.1 — but a machine without it
   must still get a diagnostic rather than a link error or a crash.  */

#if !defined (HAVE_ZSTD)
typedef size_t (*nvvm_zstd_decompress_fn) (void *, size_t,
					   const void *, size_t);
typedef unsigned (*nvvm_zstd_iserror_fn) (size_t);

static nvvm_zstd_decompress_fn nvvm_zstd_dc;
static nvvm_zstd_iserror_fn nvvm_zstd_ie;
static bool nvvm_zstd_looked;

static void
nvvm_zstd_load (void)
{
  void *handle;

  if (nvvm_zstd_looked)
    return;
  nvvm_zstd_looked = true;

  handle = dlopen ("libzstd.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (handle == NULL)
    handle = dlopen ("libzstd.so", RTLD_LAZY | RTLD_LOCAL);
  if (handle == NULL)
    return;

  nvvm_zstd_dc = (nvvm_zstd_decompress_fn) dlsym (handle, "ZSTD_decompress");
  nvvm_zstd_ie = (nvvm_zstd_iserror_fn) dlsym (handle, "ZSTD_isError");
  if (nvvm_zstd_dc == NULL || nvvm_zstd_ie == NULL)
    {
      nvvm_zstd_dc = NULL;
      nvvm_zstd_ie = NULL;
    }
}
#endif

static bfd_size_type
nvvm_zstd_decompress (const bfd_byte *src, bfd_size_type src_size,
		      bfd_byte *dst, bfd_size_type dst_size)
{
#ifdef HAVE_ZSTD
  size_t got;

  got = ZSTD_decompress (dst, (size_t) dst_size, src, (size_t) src_size);
  if (ZSTD_isError (got))
    return (bfd_size_type) -1;
  return (bfd_size_type) got;
#else
  size_t got;

  nvvm_zstd_load ();
  if (nvvm_zstd_dc == NULL)
    return (bfd_size_type) -1;

  got = nvvm_zstd_dc (dst, (size_t) dst_size, src, (size_t) src_size);
  if (nvvm_zstd_ie (got))
    return (bfd_size_type) -1;
  return (bfd_size_type) got;
#endif
}

/* Validate the TLV envelope that surrounds the module and return a
   pointer to the first byte of bitcode inside IMAGE, or NULL.

   The envelope is not needed to find the module in practice, because
   the bitcode magic scan below is unambiguous; validating it anyway
   keeps a corrupt or reformatted payload from being mistaken for one
   we understand.  */

const bfd_byte *
bfd_cuda_nvvm_find_bitcode (const bfd_byte *image, bfd_size_type size,
			    bfd_size_type *bc_size)
{
  bfd_size_type i;

  /* A module must be large enough for the magic and the version.  */
  if (size < 8)
    return NULL;

  for (i = 0; i + 8 <= size; i++)
    {
      unsigned int version;

      if (memcmp (image + i, nvvm_bitcode_magic, 4) != 0)
	continue;

      /* The bitcode version follows the magic.  Every LLVM release
	 this format has ever carried is below 1<<24, so a zero or a
	 wildly large value means we matched noise inside some other
	 part of the image.  */
      version = (bfd_getl32 (image + i + 4));
      if (version == 0 || version >= (1u << 24))
	continue;

      *bc_size = size - i;
      return image + i;
    }

  return NULL;
}

bool
bfd_cuda_nvvm_decode (bfd *abfd, const bfd_byte *stored,
		      bfd_size_type stored_size, bfd_size_type expected_size,
		      unsigned int seed, bfd_byte **bitcode_out,
		      bfd_size_type *bitcode_size_out)
{
  bfd_byte *plain = NULL;
  bfd_size_type plain_size;
  bfd_byte *cipher = NULL;
  const bfd_byte *bc;
  bfd_size_type bc_size = 0;

  *bitcode_out = NULL;
  *bitcode_size_out = 0;

  if (stored == NULL || stored_size < 8)
    {
      bfd_set_error (bfd_error_bad_value);
      return false;
    }

  if (expected_size > NVVM_MAX_IMAGE)
    {
      _bfd_error_handler
	(_("%pB: NVVM IR image of %llu bytes is implausibly large"),
	 abfd, (unsigned long long) expected_size);
      bfd_set_error (bfd_error_bad_value);
      return false;
    }

  /* Undo the cipher first: the result must be a zstd frame.  The seed
     is read from the entry header by the caller, so a mismatch means
     the seed field or the payload is damaged, not that the format
     moved; the check below turns that into a diagnostic instead of a
     decompressor error.  Note that zstd frames here carry no checksum,
     so this catches structural damage (including every wrong seed,
     because the cipher chains through the whole stream) but not a
     single flipped byte in the middle of the payload.  */
  cipher = bfd_alloc (abfd, stored_size);
  if (cipher == NULL)
    return false;
  bfd_cuda_nvvm_deobfuscate (stored, stored_size, seed,
			     bfd_cuda_nvvm_cl_from_seed (seed), cipher);

  if (!(cipher[0] == 0x28 && cipher[1] == 0xB5
	&& cipher[2] == 0x2F && cipher[3] == 0xFD))
    {
      _bfd_error_handler
	(_("%pB: NVVM IR payload does not decode with the seed recorded "
	   "in the entry header (%#x): the result is not a zstd frame.  "
	   "The seed field or the payload is corrupt"),
	 abfd, seed);
      bfd_set_error (bfd_error_bad_value);
      return false;
    }

  plain_size = expected_size != 0 ? expected_size : stored_size * 8;
  if (plain_size == 0 || plain_size > NVVM_MAX_IMAGE)
    {
      bfd_set_error (bfd_error_bad_value);
      return false;
    }

  plain = bfd_alloc (abfd, plain_size);
  if (plain == NULL)
    return false;

  plain_size = nvvm_zstd_decompress (cipher, stored_size, plain, plain_size);
  if (plain_size == (bfd_size_type) -1)
    {
      _bfd_error_handler
	(_("%pB: corrupt zstd stream in NVVM IR payload"), abfd);
      bfd_set_error (bfd_error_bad_value);
      return false;
    }

  if (expected_size != 0 && plain_size != expected_size)
    {
      _bfd_error_handler
	(_("%pB: NVVM IR decompressed to %llu bytes, entry promised %llu"),
	 abfd, (unsigned long long) plain_size,
	 (unsigned long long) expected_size);
      bfd_set_error (bfd_error_bad_value);
      return false;
    }

  /* A payload that is not wrapped in the TLV envelope is still usable
     when it already is bitcode, which is what --compress-mode=none
     produces.  */
  if (!(plain_size >= 4 && bfd_getl32 (plain) == NVVM_ENVELOPE_MAGIC))
    {
      bc = bfd_cuda_nvvm_find_bitcode (plain, plain_size, &bc_size);
      if (bc == NULL)
	{
	  _bfd_error_handler
	    (_("%pB: NVVM IR payload contains no LLVM bitcode"), abfd);
	  bfd_set_error (bfd_error_bad_value);
	  return false;
	}
      *bitcode_out = (bfd_byte *) bc;
      *bitcode_size_out = bc_size;
      return true;
    }

  bc = bfd_cuda_nvvm_find_bitcode (plain, plain_size, &bc_size);
  if (bc == NULL)
    {
      _bfd_error_handler
	(_("%pB: NVVM IR envelope contains no LLVM bitcode"), abfd);
      bfd_set_error (bfd_error_bad_value);
      return false;
    }

  *bitcode_out = (bfd_byte *) bc;
  *bitcode_size_out = bc_size;
  return true;
}
