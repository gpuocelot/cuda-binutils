/* CUDA device linker: input handling.

   Three things the device linker needs that the generic ELF linker does
   not provide:

   1. A fatbin container (or an object embedding one) is a valid link
      input.  Its kind 2 images are ELF cubins and become device inputs.

   2. The architecture of every input must agree.  The CUDA runtime
      loads one ABI per cubin, so a link that mixes architectures cannot
      produce a valid output.  NVIDIA's nvlink rejects such a link; we
      match that.

   3. An archive whose members are never selected must not be silently
      ignored: the device code it holds would be missing from the output
      with no diagnostic.

   These live in their own file so that the emulation script only has to
   call the entry points.  */

#ifndef CUDA_LINK_H
#define CUDA_LINK_H

#include "bfd.h"
#include "bfdlink.h"

/* Expand a fatbin container given as an input file into its kind 2
   (ELF cubin) images and add them as ordinary inputs.

   ENTRY is the input statement for the container.  Returns true when the
   file was a fatbin and was handled; false when it was something else
   and the caller should continue with the normal path.  On failure the
   link is marked as failed (config.make_executable is cleared).  */

extern bool cuda_link_expand_fatbin_input (lang_input_statement_type *entry);

/* Check that every device input targets the same architecture.

   The architecture is the SASS machine number recorded in e_flags, which
   BFD exposes through bfd_get_mach().  Inputs that carry no architecture
   (mach 0) are ignored: an object with no .text cannot conflict.

   On a mismatch the link is failed with a diagnostic naming both
   architectures, matching nvlink's behaviour:

       nvlink fatal : Input file 'a.1.sm_80.cubin' arch does not match
       target 'sm_90'

   Returns true when the architectures agree.  */

extern bool cuda_link_check_architectures (void);

#endif /* CUDA_LINK_H */
