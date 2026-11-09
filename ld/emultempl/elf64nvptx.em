# NVIDIA CUDA cubin emulation, target-specific options.
#
# A device cubin keeps its relocations: the driver applies them at load
# time, so a final link must not patch instruction fields.  The generic
# linker only preserves relocation sections with --emit-relocs; make that
# the default here.  --apply-cuda-relocs restores the conventional eager
# behaviour for experiments.

fragment <<EOF

#include "lto-engine.h"
#include "lto-output.h"
#include "cuda-link.h"

/* Defined below; the hooks that call them come first in this file.  */
static void cuda_run_lto (void);

extern void bfd_cuda_set_apply_relocs (bool);
extern bool bfd_cuda_get_apply_relocs (void);

/* nvlink removes functions that no kernel can reach, so a final cubin
   does the same by default; --no-cuda-dce keeps every input function.
   Relocatable links (ld -r) never prune: every function may be
   referenced by another object.  */
static bool cuda_dce = true;

/* LTO: binutils owns the container, never the optimiser.  Bitcode
   modules are handed to an external engine (libNVVM through a shim, or
   llvm-link + llc) and the result is a PTX file.  Nothing from LLVM or
   libNVVM is linked into ld.  */

static enum lto_engine_kind cuda_lto_kind = LTO_ENGINE_AUTO;
static const char *cuda_lto_path = NULL;
static const char *cuda_lto_output = NULL;
static char **cuda_lto_modules = NULL;
static size_t cuda_lto_nmodules = 0;
static size_t cuda_lto_alloc = 0;

/* What the engine's PTX becomes.  The default is a fatbin kind=1
   container for the driver to JIT: it needs no external assembler and
   our own writer produces it.  --lto-image=cubin assembles the PTX
   with ptxas instead and links the resulting cubin.  */
static enum lto_output_kind cuda_lto_image = LTO_OUTPUT_PTX;
static const char *cuda_lto_ptxas = NULL;
static unsigned int cuda_lto_sm = 0;
/* The device image file, removed when the link is done.  */
static char *cuda_lto_image_file = NULL;

static void
cuda_lto_add_module (const char *name)
{
  if (cuda_lto_nmodules == cuda_lto_alloc)
    {
      size_t want = cuda_lto_alloc ? cuda_lto_alloc * 2 : 8;
      char **grown = xrealloc (cuda_lto_modules, want * sizeof (char *));
      cuda_lto_modules = grown;
      cuda_lto_alloc = want;
    }
  cuda_lto_modules[cuda_lto_nmodules++] = xstrdup (name);
}

/* elf.em defines this inside the block that is skipped when AFTER_OPEN is
   overridden.  Plugins are irrelevant for a cubin, but the entry must
   exist.  */

static void
gld${EMULATION_NAME}_before_plugin_all_symbols_read (void)
{
  ldelf_before_plugin_all_symbols_read (0, 0, 0, 0, ${ELFSIZE}, "${prefix}");
}

static void
gld${EMULATION_NAME}_before_parse (void)
{
  ldfile_set_output_arch ("${OUTPUT_ARCH}", bfd_arch_${ARCH});
  input_flags.dynamic = ${DYNAMIC_LINK-true};
  config.has_shared = `if test -n "$GENERATE_SHLIB_SCRIPT" ; then echo true ; else echo false ; fi`;
  config.separate_code = `if test "x${SEPARATE_CODE}" = xyes ; then echo true ; else echo false ; fi`;
}

/* A device archive pulls a member only to satisfy an undefined
   reference, but kernels are definitions, not references: a library of
   cubins would contribute nothing and the link would silently produce an
   empty object.  Detect that and fail with an actionable message.  */

static bool
cuda_archive_has_device_code (bfd *archive)
{
  bfd *member;
  bool found = false;

  for (member = bfd_openr_next_archived_file (archive, NULL);
       member != NULL;
       member = bfd_openr_next_archived_file (archive, member))
    {
      asection *sec;

      if (!bfd_check_format (member, bfd_object)
	  || bfd_get_arch (member) != bfd_arch_cuda)
	continue;
      for (sec = member->sections; sec != NULL; sec = sec->next)
	if (sec->size > 0
	    && strncmp (bfd_section_name (sec), ".text", 5) == 0)
	  {
	    found = true;
	    break;
	  }
      if (found)
	break;
    }
  return found;
}

static void
cuda_check_archive_input (lang_input_statement_type *s)
{
  bfd *archive = s->the_bfd;
  bfd *member;
  bfd *probe;
  bool pulled = false;

  if (archive == NULL || bfd_get_format (archive) != bfd_archive)
    return;
  /* An explicit --whole-archive link pulls everything, so nothing is
     lost and there is nothing to report.  */
  if (s->flags.whole_archive)
    return;
  for (member = link_info.input_bfds; member != NULL;
       member = member->link.next)
    if (member->my_archive == archive
	&& bfd_get_arch (member) == bfd_arch_cuda)
      {
	pulled = true;
	break;
      }
  if (pulled)
    return;

  probe = bfd_openr (s->filename, NULL);
  if (probe == NULL)
    return;
  if (bfd_check_format (probe, bfd_archive)
      && cuda_archive_has_device_code (probe))
    {
      einfo (_("%P: %s: archive contains CUDA device code but no member was "
	       "selected; use --whole-archive or pass the cubins directly\n"),
	     s->filename);
      /* Do not leave a silently empty cubin behind.  */
      config.make_executable = false;
    }
  bfd_close (probe);
}

static void
cuda_check_archives (void)
{
  lang_for_each_input_file (cuda_check_archive_input);
}

/* Decide after all inputs are open: preserving relocations only makes
   sense for a CUDA-only link.  A host object in the same link must not
   be dragged into the CUDA relocation model.  */

/* A fatbin container is a valid device input: its kind 2 images are
   ELF cubins and become ordinary inputs.  Without this the linker
   tries to add symbols from the container itself and fails with
   "error adding symbols: invalid operation".  */

static bool
gld${EMULATION_NAME}_recognized_file (lang_input_statement_type *entry)
{
  if (cuda_link_expand_fatbin_input (entry))
    return true;
  return false;
}

static void
gld${EMULATION_NAME}_after_open (void)
{
  bfd *abfd;
  bool all_cuda = true;
  bool user_emit = link_info.emitrelocations;

  after_open_default ();

  for (abfd = link_info.input_bfds; abfd != NULL; abfd = abfd->link.next)
    if (bfd_get_arch (abfd) != bfd_arch_cuda)
      {
	all_cuda = false;
	break;
      }

  link_info.emitrelocations
    = user_emit || (all_cuda && !bfd_cuda_get_apply_relocs ());

  cuda_check_archives ();

  /* Every device input must target the same architecture: a cubin is
     loaded for exactly one ABI.  nvlink rejects a mix outright.  */
  cuda_link_check_architectures ();

  /* The LTO engine runs here, not later: the device image it produces
     has to be added as an input before the sections are sized.  */
  cuda_run_lto ();
}

/* After the symbol table and relocations are known, drop functions that
   no kernel can reach.  This is nvlink's default; --no-cuda-dce keeps
   every input function.  */

extern bool bfd_cuda64_prune_unreachable (struct bfd_link_info *);
extern bool bfd_cuda64_prepare_debug_frame (struct bfd_link_info *);

/* Run the external LTO engine over the collected bitcode modules.

   This is the orchestration half of LTO: given N modules, produce one
   PTX file or fail.  Wiring the PTX back into the cubin is the output
   stage and lives elsewhere.  A relocatable link keeps its modules
   untouched, because LTO is a whole-program step that belongs to the
   final link.  */

/* Remove the device image file when the linker is done with it.  */

static void
cuda_lto_remove_image (void)
{
  if (cuda_lto_image_file != NULL)
    {
      unlink (cuda_lto_image_file);
      free (cuda_lto_image_file);
      cuda_lto_image_file = NULL;
    }
}

/* Turn the engine's PTX into a device image and put it in the link.

   The image is added as an ordinary input object, so the linker merges
   it like any other device code: with the PTX path the container is a
   fatbin kind=1 image for the driver to JIT, and with the cubin path
   ptxas has already produced a cubin to link.  */

static void
cuda_emit_device_image (const char *ptx_path)
{
  char *err = NULL;
  char *image;
  bool ok;
  const char *arch;
  char archbuf[32];

  /* The arch for the container and for ptxas.  It comes from the
     --lto-arch option when given; otherwise it defaults to sm_90.  It is
     NOT derived from the input objects -- the device linker rejects a mix
     of architectures, but that check happens elsewhere and does not pick
     the architecture for the LTO image.  */
  if (cuda_lto_sm == 0)
    cuda_lto_sm = 90;

  snprintf (archbuf, sizeof archbuf, "sm_%u", cuda_lto_sm);
  arch = archbuf;

  image = make_temp_file ("ltimg");
  if (image == NULL)
    {
      einfo (_("%P: LTO: cannot create a temporary file for the device "
	       "image\n"));
      config.make_executable = false;
      return;
    }

  /* The writer needs a BFD to allocate from; the output BFD is not
     necessarily open yet, so use the first input object, or the output
     when there is one.  */
  {
    bfd *alloc_bfd = link_info.output_bfd;

    if (alloc_bfd == NULL)
      alloc_bfd = link_info.input_bfds;
    if (alloc_bfd == NULL)
      {
	einfo (_("%P: LTO: no BFD to allocate the device image from\n"));
	config.make_executable = false;
	free (image);
	return;
      }
    ok = lto_output_build (alloc_bfd, cuda_lto_image, ptx_path,
			    cuda_lto_sm, arch, cuda_lto_ptxas, image, &err);
  }
  if (!ok)
    {
      einfo (_("%P: LTO: %s\n"), err != NULL ? err
	     : "cannot build the device image");
      free (err);
      config.make_executable = false;
      unlink (image);
      free (image);
      return;
    }

  /* A cubin is a device object: it is linked like any other one.  A PTX
     container is not — a device cubin carries SASS, not PTX — so it is
     written out for the host side to embed in its own fatbin, and the
     link itself is left without device code.  */
  if (cuda_lto_image == LTO_OUTPUT_CUBIN)
    {
      lang_input_statement_type *entry;

      entry = lang_add_input_file (image, lang_input_file_is_file_enum,
				   NULL);
      if (entry == NULL)
	{
	  einfo (_("%P: LTO: cannot add the device image to the link\n"));
	  config.make_executable = false;
	  unlink (image);
	  free (image);
	  return;
	}
      einfo (_("%P: LTO: device image (cubin) added to the link\n"));
    }
  else
    einfo (_("%P: LTO: device image (PTX container) written to %s; "
	     "it is not linked into a device cubin\n"), image);

  cuda_lto_image_file = image;

  /* The file is removed when the linker exits: it must outlive this
     function, because the linker opens its inputs later.  */
  xatexit (cuda_lto_remove_image);
}

static void
cuda_run_lto (void)
{
  struct lto_engine *engine;
  char *err = NULL;
  char *out;
  bool ok;

  if (cuda_lto_nmodules == 0)
    return;

  if (bfd_link_relocatable (&link_info))
    {
      einfo (_("%P: LTO: %lu module(s) left as bitcode in a relocatable link\n"),
	     (unsigned long) cuda_lto_nmodules);
      return;
    }

  if (cuda_lto_kind == LTO_ENGINE_NONE)
    {
      einfo (_("%P: warning: --lto-engine=none but %lu LTO module(s) were "
	       "given; they are not compiled\n"),
	     (unsigned long) cuda_lto_nmodules);
      return;
    }

  engine = lto_engine_create (cuda_lto_kind, cuda_lto_path, &err);
  if (engine == NULL)
    {
      einfo (_("%P: LTO: %s\n"), err != NULL ? err : "no engine");
      free (err);
      /* Never drop LTO inputs silently.  */
      config.make_executable = false;
      return;
    }

  out = cuda_lto_output != NULL
	? xstrdup (cuda_lto_output)
	: make_temp_file ("ltop");

  ok = lto_engine_compile (engine, cuda_lto_modules, cuda_lto_nmodules,
			   out, &err);
  if (!ok)
    {
      einfo (_("%P: LTO: %s\n"), err != NULL ? err : "compilation failed");
      free (err);
      config.make_executable = false;
    }
  else
    {
      einfo (_("%P: LTO: %s (%s) compiled %lu module(s) to %s\n"),
	     lto_engine_name (engine), lto_engine_version (engine),
	     (unsigned long) cuda_lto_nmodules, out);

      /* The PTX is now a device image.  Put it in the link so the output
	 carries device code.  */
      cuda_emit_device_image (out);
    }

  lto_engine_destroy (engine);
  free (out);
}

static void
gld${EMULATION_NAME}_after_check_relocs (void)
{
  /* LTO ran in after_open: the device image has to be an input before
     the sections are sized, and a relocatable link must report that it
     is keeping the modules as bitcode, not ignore them.  */
  if (bfd_link_relocatable (&link_info))
    return;
  if (cuda_dce)
    bfd_cuda64_prune_unreachable (&link_info);
  /* nvlink keeps .debug_frame and bakes one relocation per retained
     function.  Do this for every final link, with or without DCE.  */
  bfd_cuda64_prepare_debug_frame (&link_info);
}

EOF
LDEMUL_BEFORE_PARSE=gld"${EMULATION_NAME}"_before_parse
LDEMUL_AFTER_OPEN=gld"${EMULATION_NAME}"_after_open
LDEMUL_RECOGNIZED_FILE=gld"${EMULATION_NAME}"_recognized_file
LDEMUL_AFTER_CHECK_RELOCS=gld"${EMULATION_NAME}"_after_check_relocs

PARSE_AND_LIST_LONGOPTS=${PARSE_AND_LIST_LONGOPTS}'
  { "apply-cuda-relocs", no_argument, NULL, OPTION_APPLY_CUDA_RELOCS },
  { "cuda-dce", no_argument, NULL, OPTION_CUDA_DCE },
  { "no-cuda-dce", no_argument, NULL, OPTION_NO_CUDA_DCE },
  { "lto-engine", required_argument, NULL, OPTION_LTO_ENGINE },
  { "lto-engine-path", required_argument, NULL, OPTION_LTO_ENGINE_PATH },
  { "lto-module", required_argument, NULL, OPTION_LTO_MODULE },
  { "lto-output", required_argument, NULL, OPTION_LTO_OUTPUT },
  { "lto-image", required_argument, NULL, OPTION_LTO_IMAGE },
  { "lto-ptxas", required_argument, NULL, OPTION_LTO_PTXAS },
  { "lto-arch", required_argument, NULL, OPTION_LTO_ARCH },
'

PARSE_AND_LIST_OPTIONS=${PARSE_AND_LIST_OPTIONS}'
  fprintf (file, _("\
  --apply-cuda-relocs         apply CUDA relocations eagerly and omit\n\
                              relocation sections (diagnostics)\n\
  --cuda-dce                  drop functions unreachable from kernels\n\
  --no-cuda-dce               keep functions unreachable from kernels\n\
  --lto-engine={auto,nvvm,llvm,none}\n\
                              external engine used to compile LTO modules\n\
  --lto-engine-path=DIR       where to look for the engine programs\n\
  --lto-module=FILE           LLVM bitcode module to compile (repeatable)\n\
  --lto-output=FILE           write the PTX result here\n\
  --lto-image={ptx,cubin}     what the engine PTX becomes: a fatbin kind 1\n\
                              container for the driver to JIT (default), or a\n\
                              cubin assembled with ptxas\n\
  --lto-ptxas=PROGRAM         ptxas to use for --lto-image=cubin\n\
                              (default: searched on PATH)\n\
  --lto-arch=sm_NN            target architecture of the device image\n"));
'

PARSE_AND_LIST_ARGS_CASES=${PARSE_AND_LIST_ARGS_CASES}'
    case OPTION_APPLY_CUDA_RELOCS:
      bfd_cuda_set_apply_relocs (true);
      break;
    case OPTION_CUDA_DCE:
      cuda_dce = true;
      break;
    case OPTION_NO_CUDA_DCE:
      cuda_dce = false;
      break;
    case OPTION_LTO_ENGINE:
      if (!lto_engine_kind_from_string (optarg, &cuda_lto_kind))
	einfo (_("%P: unrecognised --lto-engine value `%s` (expected auto, "
		 "nvvm, llvm or none)\n"), optarg);
      break;
    case OPTION_LTO_IMAGE:
      if (strcmp (optarg, "ptx") == 0)
	cuda_lto_image = LTO_OUTPUT_PTX;
      else if (strcmp (optarg, "cubin") == 0)
	cuda_lto_image = LTO_OUTPUT_CUBIN;
      else
	einfo (_("%P: unrecognised --lto-image value `%s` (expected ptx or "
		 "cubin)\n"), optarg);
      break;
    case OPTION_LTO_PTXAS:
      cuda_lto_ptxas = optarg;
      break;
    case OPTION_LTO_ARCH:
      if (strncmp (optarg, "sm_", 3) == 0)
	cuda_lto_sm = (unsigned int) strtoul (optarg + 3, NULL, 10);
      else
	einfo (_("%P: unrecognised --lto-arch value `%s` (expected sm_NN)\n"),
	       optarg);
      break;
    case OPTION_LTO_ENGINE_PATH:
      cuda_lto_path = optarg;
      break;
    case OPTION_LTO_MODULE:
      cuda_lto_add_module (optarg);
      break;
    case OPTION_LTO_OUTPUT:
      cuda_lto_output = optarg;
      break;
'
