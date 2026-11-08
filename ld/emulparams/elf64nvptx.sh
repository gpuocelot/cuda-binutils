# NVIDIA CUDA cubin (EM_CUDA) emulation.
# Device code is section oriented: there is no host address space, so the
# linker script is only used for the metadata sections and the text start
# address is zero.
TEMPLATE_NAME=elf
EXTRA_EM_FILE=elf64nvptx
SCRIPT_NAME=elf64nvptx
OUTPUT_FORMAT="elf64-nvidia"
ARCH=cuda
MACHINE=
TARGET_PAGE_SIZE=0x1000
TEXT_START_ADDR=0
EMBEDDED=yes
