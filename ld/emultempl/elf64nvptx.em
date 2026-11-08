# NVIDIA CUDA cubin emulation, target-specific options.
#
# A device cubin keeps its relocations: the driver applies them at load
# time, so a final link must not patch instruction fields.  The generic
# linker only preserves relocation sections with --emit-relocs; make that
# the default here.  --apply-cuda-relocs restores the conventional eager
# behaviour for experiments.

fragment <<EOF

extern void bfd_cuda_set_apply_relocs (bool);
extern bool bfd_cuda_get_apply_relocs (void);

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

/* Decide after all inputs are open: preserving relocations only makes
   sense for a CUDA-only link.  A host object in the same link must not
   be dragged into the CUDA relocation model.  */

static void
gld${EMULATION_NAME}_after_open (void)
{
  bfd *abfd;
  bool all_cuda = true;

  after_open_default ();

  for (abfd = link_info.input_bfds; abfd != NULL; abfd = abfd->link.next)
    if (bfd_get_arch (abfd) != bfd_arch_cuda)
      {
	all_cuda = false;
	break;
      }

  link_info.emitrelocations = all_cuda && !bfd_cuda_get_apply_relocs ();
}

EOF
LDEMUL_BEFORE_PARSE=gld"${EMULATION_NAME}"_before_parse
LDEMUL_AFTER_OPEN=gld"${EMULATION_NAME}"_after_open

PARSE_AND_LIST_LONGOPTS=${PARSE_AND_LIST_LONGOPTS}'
  { "apply-cuda-relocs", no_argument, NULL, OPTION_APPLY_CUDA_RELOCS },
'

PARSE_AND_LIST_OPTIONS=${PARSE_AND_LIST_OPTIONS}'
  fprintf (file, _("\
  --apply-cuda-relocs         apply CUDA relocations eagerly and omit\n\
                              relocation sections (diagnostics)\n"));
'

PARSE_AND_LIST_ARGS_CASES=${PARSE_AND_LIST_ARGS_CASES}'
    case OPTION_APPLY_CUDA_RELOCS:
      bfd_cuda_set_apply_relocs (true);
      break;
'
