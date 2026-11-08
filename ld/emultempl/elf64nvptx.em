# NVIDIA CUDA cubin emulation, target-specific options.
#
# A device cubin keeps its relocations: the driver applies them at load
# time, so a final link must not patch instruction fields.  The generic
# linker only preserves relocation sections with --emit-relocs; make that
# the default here.  --apply-cuda-relocs restores the conventional eager
# behaviour for experiments.

fragment <<EOF

static void
gld${EMULATION_NAME}_before_parse (void)
{
  ldfile_set_output_arch ("${OUTPUT_ARCH}", bfd_arch_${ARCH});
  input_flags.dynamic = ${DYNAMIC_LINK-true};
  config.has_shared = `if test -n "$GENERATE_SHLIB_SCRIPT" ; then echo true ; else echo false ; fi`;
  config.separate_code = `if test "x${SEPARATE_CODE}" = xyes ; then echo true ; else echo false ; fi`;
  link_info.emitrelocations = true;
}

EOF
LDEMUL_BEFORE_PARSE=gld"${EMULATION_NAME}"_before_parse

PARSE_AND_LIST_LONGOPTS=${PARSE_AND_LIST_LONGOPTS}'
  { "apply-cuda-relocs", no_argument, NULL, OPTION_APPLY_CUDA_RELOCS },
'

PARSE_AND_LIST_OPTIONS=${PARSE_AND_LIST_OPTIONS}'
  fprintf (file, _("\
  --apply-cuda-relocs         apply CUDA relocations eagerly (diagnostics)\n"));
'

PARSE_AND_LIST_ARGS_CASES=${PARSE_AND_LIST_ARGS_CASES}'
    case OPTION_APPLY_CUDA_RELOCS:
      link_info.emitrelocations = false;
      break;
'
