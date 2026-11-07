# Copyright (C) 2026 Free Software Foundation, Inc.
#
# Copying and distribution of this file, with or without modification,
# are permitted in any medium without royalty provided the copyright
# notice and this notice are preserved.

# Minimal linker script for NVIDIA cubins (EM_CUDA).
#
# A device module is a collection of independent, zero-based sections:
# every .text.<function>, .nv.info.<function>, .nv.constant<bank>.<function>
# and .nv.shared.<function> keeps its own section identity, and the loader
# maps the sections rather than host-style segments.  Defining output
# sections here would merge the per-function sections, so the script
# defines none: orphan placement gives each input section its own output
# section.  The BFD backend resets the link-time VMAs to zero and makes
# symbol values section relative once the link is complete.

test -z "${BIG_OUTPUT_FORMAT}" && BIG_OUTPUT_FORMAT=${OUTPUT_FORMAT}
test -z "${LITTLE_OUTPUT_FORMAT}" && LITTLE_OUTPUT_FORMAT=${OUTPUT_FORMAT}
if [ -z "$MACHINE" ]; then OUTPUT_ARCH=${ARCH}; else OUTPUT_ARCH=${ARCH}:${MACHINE}; fi

cat <<EOF
OUTPUT_FORMAT("${OUTPUT_FORMAT}", "${BIG_OUTPUT_FORMAT}",
	      "${LITTLE_OUTPUT_FORMAT}")
OUTPUT_ARCH(${OUTPUT_ARCH})

SECTIONS
{
}
EOF
