# NVIDIA SASS support for binutils

This is a fork of GNU binutils that knows about NVIDIA GPUs: it **disassembles**
the SASS machine code inside CUDA cubins and fatbins, **assembles** it back,
and carries the surrounding pieces of the CUDA toolchain — fatbin containers,
relocatable device code, the CUDA plugin, LTO-IR, dead-code elimination.

It is built for toolchains that have to work with GPU code they did not
compile themselves: inspecting a cubin, patching it, linking it, comparing two
builds.

The original GNU text is kept in [README.GNU](README.GNU).

The documentation that goes with this fork — the SASS encoding, the recipe
the encoder rests on, the fields NVIDIA hides, every place where the
published data falls short, the container formats, the device-link plugin,
how this fits into binutils, and how to build it — is collected in the
[table of contents](https://github.com/gpuocelot/cuda-binutils/wiki/Home).

## What is here

The fork itself: `objdump` for cubins and fatbins, `gas` for SASS, `ld` with
the CUDA plugin, a fatbin writer, LTO and DCE support.

The gate suite, the corpus, the table generators and the documentation that
belongs with them live in a separate working repository, which is not
published here. What of it is meant to be read is published with this fork's
wiki; what of it is meant to be run is described under *Building* below.

Supported architectures: `sm_70` … `sm_90` (Volta through Hopper) and
`sm_100a`/`sm_103a`/`sm_120`/`sm_121a` (Blackwell).

## The state of the work

**Decoding.** The disassembler's default output matches NVIDIA's own `nvdisasm`
on every instruction of the corpus, for every architecture, except where
NVIDIA never published the instruction's definition (`IMNMX` and `IMAD.HI` on
`sm_72`, `VIADD` on `sm_90a`, `ULEA.HI` on Blackwell) — each is listed with its
evidence in the data-gaps document, published with this fork's wiki. The
comparison covers
**513 of the 543 cubins** that can be read; the remaining ones are RDC
objects and a few legacy images, and the gate says so in its report.

**Encoding.** The assembler reproduces the corpus byte for byte — all 16 bytes
of every instruction — for **every instruction of seven of the eight
Volta+ architectures**, and for 41312 of 41416 instructions on `sm_90`
(99.7%) and 573 of 576 on Blackwell. **No instruction is ever assembled to
wrong bytes**: the count of silently-wrong words is zero on all nine
architectures.

**The gates.** Twenty-nine of them, run by the gate suite's `check-all.sh`
(published with this fork's wiki).
They are not decoration: a corrupted golden file, a stale assembler, an
injected instruction difference and a truncated history all fail the run.

## The ideas the encoder rests on

These are the rules that make the byte-exactness possible. They are written
out in full, with worked examples, in the encoder's recipe — published with
this fork's wiki.

**A word is evidence for the rows of its name, and for nothing else.** A
corpus word tells you what the instruction named `BPT` looks like; it says
nothing about `BPT.DRAIN`, which is a different instruction that merely shares
a name.

**A row the decoder selects is evidence only when no row of that name holds
the word.** This is what distinguishes "the name is known" from "the name is
handled": the first does not imply the second.

**A name that no row of its own can take gets a row of its own.** Built from
the row the decoder selects, in the printed order of the corpus, with the
fields the printed form does not name taking their harvested constant value.

**The printed text is the unit of evidence, not the name.** One name can print
two texts — `B2R R4` and `B2R R6, 0x0` are different encodings with
different facts — and each text gets its row and its facts.

**A form has two sources of facts: the corpus, and what the source writes.**
An omitted optional part means zero; a mask is printed only when it is not
zero; a uniform predicate prints as `UPT`; and the bits that the assembler
itself computes — the uniform register of an address, a memory descriptor —
are in neither the corpus nor the printed text.

**Facts are per architecture.** One printed form may mean different bits on
two architectures; the constants, the varying bits and the fixed bits are
harvested separately for each.

**A field NVIDIA publishes but the printer does not name is printed under
`-M lossless`.** Then the text determines the word. The default text is
unchanged: `nvdisasm` prints `R2B R4, 0x0` and so do we; only the lossless
spelling names the mode.

**The assembler refuses rather than guesses.** When the published data does
not determine the word, the refusal says which header, which bits and which
corpus words are involved. A refusal is a result, not a defect — the remaining
ones are listed with their evidence in the data-gaps document, published with
this fork's wiki.

## Building and running

The host is Alpine/musl; the toolchain is built for glibc inside a container.

The gate suite and the corpus are not part of this repository; they come
with the wiki documentation. Point `GATE` at the checkout that holds them:

```sh
docker build -t cuda-sass-build -f $GATE/tools/Dockerfile.build $GATE/tools
$GATE/tools/build.sh          # configure + make, installs into install-binutils
$GATE/tools/build-gas.sh      # the SASS assembler
$GATE/tools/run.sh objdump -f $GATE/samples/sm_80/cg_entry.cubin
```

The full gate suite:

```sh
NV_JOBS=1 NVROOT=$PWD sh $GATE/tools/check-all.sh
```

`NV_JOBS=1` matters: the box has 7 GB and the corpus gates are memory-hungry.
An SM70-capable `nvdisasm` is picked up from `NVROOT/tmp-oracle` when it is
there, so the architectures CUDA 13.5 refuses are still compared.

## Documentation

These are published with this fork's wiki.

| | |
|---|---|
| the SASS encoding | how the encoding works and how the disassembler is built |
| **the encoder's recipe** | **the rules above, with the worked examples** |
| the data gaps | every remaining refusal, with the header, the bits and the corpus words |
| the hidden fields | the fields NVIDIA hides, and how they are printed |
| the container formats | the cubin and fatbin formats |
| the integration | how this fits into binutils, file by file |
| the history | rebuilding the commit history without losing the messages |
| building and testing | how to build, and how to run the gates |

## Known gaps

The remaining refusals are all cases where **NVIDIA's published data does not
determine the instruction word**, in three shapes:

- an instruction no header defines — the Hopper words recognised as whole
  words (`ELECT`, `USETSHMSZ`, `WARPGROUPSET.*`), whose layout is therefore
  unknown;
- a field no header publishes — `CCTL`'s bit 78;
- words of one printed form that differ in bits the text does not name —
  `R2B`'s bit 79, `WARPGROUPSET.AC`'s operand, and `USETSHMSZ` and the
  `USETMAXREG` forms, which the corpus holds one word each, so whether the
  operand is encoded at all cannot be told.

Each is listed with its evidence in the data-gaps document, published with
this fork's wiki.

The pre-Volta architectures (`sm_20`…`sm_62`) are **not decoded**: this tree
has no instruction definitions for them (`fermi_sass.h` defines none), so the
disassembler prints the raw encoding rather than guessing with another
architecture's tables. The gate compares those cubins against an older
`nvdisasm` and accounts for every difference as that coverage limit.
