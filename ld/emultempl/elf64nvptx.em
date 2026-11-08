# NVIDIA CUDA cubin emulation, target-specific options.
#
# A device cubin keeps its relocations: the driver applies them at load
# time, so a final link must not patch instruction fields.  The generic
# linker only preserves relocation sections with --emit-relocs; make that
# the default here.  --apply-cuda-relocs restores the conventional eager
# behaviour for experiments.

fragment <<EOF

#include "lto-engine.h"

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
}

/* After the symbol table and relocations are known, drop functions that
   no kernel can reach.  This is nvlink's default; --no-cuda-dce keeps
   every input function.  */

extern bool bfd_cuda64_prune_unreachable (struct bfd_link_info *);
extern bool bfd_cuda_prepare_debug_frame (struct bfd_link_info *);

/* Run the external LTO engine over the collected bitcode modules.

   This is the orchestration half of LTO: given N modules, produce one
   PTX file or fail.  Wiring the PTX back into the cubin is the output
   stage and lives elsewhere.  A relocatable link keeps its modules
   untouched, because LTO is a whole-program step that belongs to the
   final link.  */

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
    einfo (_("%P: LTO: %s (%s) compiled %lu module(s) to %s\n"),
	   lto_engine_name (engine), lto_engine_version (engine),
	   (unsigned long) cuda_lto_nmodules, out);

  lto_engine_destroy (engine);
  free (out);
}

static void
gld${EMULATION_NAME}_after_check_relocs (void)
{
  /* LTO runs before the relocatable early return: a relocatable link must
     report that it is keeping the modules as bitcode, not ignore them.  */
  cuda_run_lto ();
  if (bfd_link_relocatable (&link_info))
    return;
  if (cuda_dce)
    bfd_cuda64_prune_unreachable (&link_info);
  /* nvlink keeps .debug_frame and bakes one relocation per retained
     function.  Do this for every final link, with or without DCE.  */
  bfd_cuda_prepare_debug_frame (&link_info);
}

EOF
LDEMUL_BEFORE_PARSE=gld"${EMULATION_NAME}"_before_parse
LDEMUL_AFTER_OPEN=gld"${EMULATION_NAME}"_after_open
LDEMUL_AFTER_CHECK_RELOCS=gld"${EMULATION_NAME}"_after_check_relocs

PARSE_AND_LIST_LONGOPTS=${PARSE_AND_LIST_LONGOPTS}'
  { "apply-cuda-relocs", no_argument, NULL, OPTION_APPLY_CUDA_RELOCS },
  { "cuda-dce", no_argument, NULL, OPTION_CUDA_DCE },
  { "no-cuda-dce", no_argument, NULL, OPTION_NO_CUDA_DCE },
  { "lto-engine", required_argument, NULL, OPTION_LTO_ENGINE },
  { "lto-engine-path", required_argument, NULL, OPTION_LTO_ENGINE_PATH },
  { "lto-module", required_argument, NULL, OPTION_LTO_MODULE },
  { "lto-output", required_argument, NULL, OPTION_LTO_OUTPUT },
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
  --lto-output=FILE           write the PTX result here\n"));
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
