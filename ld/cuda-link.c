/* CUDA device linker: input handling.

   See cuda-link.h for what the three entry points do and why they
   exist.  Everything here works on the generic ELF machinery: a fatbin
   container is expanded into its kind 2 images, each of which is an
   ordinary ELF cubin that the linker already knows how to read.  */

#include "sysdep.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "bfd.h"
#include "bfdlink.h"
#include "libiberty.h"
#include "filenames.h"
#include "safe-ctype.h"
#include "obstack.h"
#include "ctf-api.h"
#include "ld.h"
#include "ldmain.h"
#include "ldexp.h"
#include "ldlang.h"
#include "ldmisc.h"
#include "ldctor.h"
#include "ldfile.h"
#include "ldemul.h"
#include "nvidia-fatbin.h"
#include "cuda-link.h"

/* The fatbin BFD target.  Declared here rather than included from
   bfd/ because ld does not link against the BFD internals.  */

extern const bfd_target fatbin_vec;

/* Write the bytes of a fatbin image into a temporary file and return its
   name, or NULL on failure.  The caller owns the returned string.  */

static char *
cuda_link_write_temp (const bfd_byte *data, bfd_size_type size,
		      const char *what)
{
  char *name;
  FILE *fh;
  int fd;

  /* mkstemp needs a template that ends in at least six X's; it makes
     the file itself, so there is no window in which it could be
     created twice.  */
  name = (char *) xmalloc (PATH_MAX);
  if (name == NULL)
    return NULL;
  if (PATH_MAX < 32)
    {
      free (name);
      return NULL;
    }
  /* The template must be NUL terminated and end in at least six X's:
     mkstemp writes the generated name over them.  */
  strcpy (name, "/tmp/cudalinkXXXXXX");
  fd = mkstemp (name);
  if (fd < 0)
    {
      free (name);
      return NULL;
    }
  fh = fdopen (fd, "wb");
  if (fh == NULL)
    {
      close (fd);
      unlink (name);
      free (name);
      return NULL;
    }
  if (size > 0 && fwrite (data, 1, size, fh) != size)
    {
      fclose (fh);
      unlink (name);
      free (name);
      return NULL;
    }
  fclose (fh);
  (void) what;
  return name;
}

/* Remember a temporary file so that it survives until the link ends.
   The files are removed when the linker exits.  */

static void
cuda_link_keep_temp (char *name)
{
  static char **temps = NULL;
  static size_t ntemps = 0;
  static size_t allocated = 0;

  if (ntemps == allocated)
    {
      size_t want = allocated ? allocated * 2 : 8;
      char **grown = (char **) realloc (temps, want * sizeof (char *));
      if (grown == NULL)
	return;
      temps = grown;
      allocated = want;
    }
  temps[ntemps++] = name;
}



/* Read SIZE bytes at OFFSET from the file NAME.  Returns a buffer the
   caller must free with free(), or NULL on failure.  */

static bfd_byte *
cuda_link_read_at (const char *name, bfd_size_type offset, bfd_size_type size)
{
  bfd_byte *buf;
  FILE *fh;

  fh = fopen (name, "rb");
  if (fh == NULL)
    return NULL;

  buf = (bfd_byte *) malloc (size ? size : 1);
  if (buf == NULL)
    {
      fclose (fh);
      return NULL;
    }

  if (size != 0
      && (fseek (fh, (long) offset, SEEK_SET) != 0
	  || fread (buf, 1, size, fh) != size))
    {
      free (buf);
      fclose (fh);
      return NULL;
    }

  fclose (fh);
  return buf;
}



/* Expand a fatbin container given as an input file.

   The container holds ELF cubins; the linker cannot use the container
   itself because it has no symbol table.  Extract the ELF image that
   matches the target architecture to a temporary file and replace the
   container's BFD with it, so that the linker treats it as an ordinary
   device input.

   A container usually holds one image per architecture.  The image for
   the architecture being linked is the one that belongs in the output;
   when no architecture is known yet the first ELF image is used.

   Returns true when the file was a fatbin and was handled; false when
   it was something else and the caller should carry on.  */

bool
cuda_link_expand_fatbin_input (lang_input_statement_type *entry)
{
  bfd *abfd;
  asection *sec;
  const char *secname;
  bfd_byte *data = NULL;
  bfd_size_type size = 0;
  unsigned int want_sm = 0;
  char *tmp;
  bfd *cub;

  if (entry == NULL || entry->the_bfd == NULL)
    return false;

  abfd = entry->the_bfd;
  if (strcmp (bfd_get_target (abfd), "nvidia-fatbin") != 0)
    return false;

  /* The extracted images are ordinary cubins; a temporary file must
     never be mistaken for a container.  */
  if (strncmp (entry->filename, "/tmp/cudalink", 13) == 0)
    return false;

  /* The architecture the link is for: the first device input that has
     one.  */
  {
    bfd *in;

    for (in = link_info.input_bfds; in != NULL; in = in->link.next)
      if (bfd_get_arch (in) == bfd_arch_cuda && bfd_get_mach (in) != 0)
	{
	  want_sm = (unsigned int) bfd_get_mach (in);
	  break;
	}
  }

  for (sec = abfd->sections; sec != NULL; sec = sec->next)
    {
      struct nvidia_fatbin_entry info;

      /* The fatbin target names the ELF images ".cubin.sm_NN.elfNN".  */
      secname = bfd_section_name (sec);
      if (secname == NULL || strncmp (secname, ".cubin.", 7) != 0)
	continue;

      memset (&info, 0, sizeof (info));
      if (!bfd_nvidia_fatbin_entry_info (sec, &info))
	continue;

      /* Skip the images for other architectures.  */
      if (want_sm != 0 && info.sm != 0 && info.sm != want_sm)
	continue;

      size = info.size != 0 ? info.size : sec->size;
      data = cuda_link_read_at (entry->filename, info.payload_offset, size);
      if (data == NULL)
	continue;
      break;
    }

  if (data == NULL)
    {
      einfo (_("%P: %s: fatbin container has no ELF (kind 2) device "
	       "image for the target architecture\n"), entry->filename);
      config.make_executable = false;
      return true;
    }

  tmp = cuda_link_write_temp (data, size, entry->filename);
  free (data);
  if (tmp == NULL)
    {
      einfo (_("%P: %s: cannot write a temporary file for the device "
	       "image\n"), entry->filename);
      config.make_executable = false;
      return true;
    }

  /* The temporary file lives as long as the link.  */
  cuda_link_keep_temp (tmp);

  /* Replace the container with the extracted cubin: the linker then
     opens it as an ordinary device input.  */
  cub = bfd_openr (tmp, NULL);
  if (cub == NULL || !bfd_check_format (cub, bfd_object))
    {
      einfo (_("%P: %s: the extracted device image is not a valid "
	       "object\n"), entry->filename);
      if (cub != NULL)
	bfd_close (cub);
      config.make_executable = false;
      return true;
    }

  bfd_close (entry->the_bfd);
  entry->the_bfd = cub;

  /* Return false: the container has been replaced by the cubin, and the
     normal path must go on to add its symbols.  Returning true would
     tell the linker that the file was handled and skip it entirely.  */
  return false;
}

/* Check that every device input targets the same architecture.

   The architecture is the SASS machine number from e_flags, exposed by
   BFD as bfd_get_mach().  nvlink rejects a mix:

       nvlink fatal : Input file 'a.1.sm_80.cubin' arch does not match
       target 'sm_90'

   We do the same: a cubin is loaded for exactly one ABI.  */

bool
cuda_link_check_architectures (void)
{
  bfd *abfd;
  unsigned long target_mach = 0;
  const char *target_name = NULL;

  for (abfd = link_info.input_bfds; abfd != NULL; abfd = abfd->link.next)
    {
      unsigned long mach;

      if (bfd_get_arch (abfd) != bfd_arch_cuda)
	continue;

      mach = bfd_get_mach (abfd);
      if (mach == 0)
	/* No architecture recorded: nothing to conflict with.  */
	continue;

      if (target_mach == 0)
	{
	  target_mach = mach;
	  target_name = abfd->filename;
	  continue;
	}

      if (mach == target_mach)
	continue;

      einfo (_("%P: %s: architecture sm_%lu does not match target "
	       "sm_%lu (%s)\n"),
	     abfd->filename, mach, target_mach,
	     target_name != NULL ? target_name : "the first input");
      config.make_executable = false;
      return false;
    }

  return true;
}
