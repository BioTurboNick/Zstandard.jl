# Magic numbers

const ZSTD_MAGIC = 0xFD2FB528                 # RFC 8878 §3.1.1; identifies the start of a Zstd frame
const ZSTD_SKIPPABLE_FRAME_MAGIC = 0x184D2A50 # RFC 8878 §3.1.2; last hex digit may be any value; identifies the start of a skippable frame
const ZSTD_DICT_MAGIC = 0xEC30A437            # RFC 8878 §5; identifies the start of a Zstd dictionary
const ZSTD_BLOCKSIZE_MAX = 131072             # RFC 8878 §3.1.1.2.3; maximum decompressed size of any single block (128 KiB)


# Sequence Codes for Lengths and Offsets (RFC 8878 §3.1.1.3.2.1.1)

const MAX_LITERALS_LENGTH = 35
const LITERALS_LENGTH_BASELINE = UInt32[
       0,     1,     2,     3,     4,     5,     6,     7,     8,
       9,    10,    11,    12,    13,    14,    15,    16,    18,
      20,    22,    24,    28,    32,    40,    48,    64,   128,
     256,   512,  1024,  2048,  4096,  8192, 16384, 32768, 65536
]
const LITERALS_LENGTH_EXTRA_BITS = UInt8[
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     1,  1,  1,  1,  2,  2,  3,  3,  4,  6,  7,  8,  9, 10, 11, 12,
    13, 14, 15, 16
]

const MAX_MATCH_LENGTH = 52
const MATCH_LENGTH_BASELINE = UInt32[
       3,      4,     5,     6,     7,     8,     9,    10,    11,    12,    13,    14,    15,
       16,    17,    18,    19,    20,    21,    22,    23,    24,    25,    26,    27,    28,
       29,    30,    31,    32,    33,    34,    35,    37,    39,    41,    43,    47,    51,
       59,    67,    83,    99,   131,   259,   515,  1027,  2051,  4099,  8195, 16387, 32771, 65539
]
const MATCH_LENGTH_EXTRA_BITS = UInt8[
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     1,  1,  1,  1,  2,  2,  3,  3,  4,  4,  5,  7,  8,  9, 10, 11,
    12, 13, 14, 15, 16
]

const MAX_OFFSET_CODE = 31 # Free to choose, minimum recommended is 22, reference uses 31

# Default Distributions (RFC 8878 §3.1.1.3.2.2)

const LITERALS_LENGTH_ACCURACY_LOG = 6
const LITERALS_LENGTH_DEFAULT_DIST = Int16[
     4,  3,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  1,  1,  1,
     2,  2,  2,  2,  2,  2,  2,  2,  2,  3,  2,  1,  1,  1,  1,  1,
    -1, -1, -1, -1
]
const DEFAULT_LITERALS_LENGTH_TABLE = build_fse_table(LITERALS_LENGTH_DEFAULT_DIST, LITERALS_LENGTH_ACCURACY_LOG, SeqLL())

const MATCH_LENGTH_ACCURACY_LOG = 6
const MATCH_LENGTH_DEFAULT_DIST = Int16[
     1,  4,  3,  2,  2,  2,  2,  2,  2,  1,  1,  1,  1,  1,  1,  1,
     1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
     1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1, -1, -1,
    -1, -1, -1, -1, -1
]
const DEFAULT_MATCH_LENGTH_TABLE = build_fse_table(MATCH_LENGTH_DEFAULT_DIST, MATCH_LENGTH_ACCURACY_LOG, SeqML())

const OFFSET_ACCURACY_LOG = 5
const OFFSET_DEFAULT_DIST = Int16[
    1,  1,  1,  1,  1,  1,  2,  2,  2,  1,  1,  1,  1,  1,  1,  1,
    1,  1,  1,  1,  1,  1,  1,  1, -1, -1, -1, -1, -1
]
const DEFAULT_OFFSET_TABLE = build_fse_table(OFFSET_DEFAULT_DIST, OFFSET_ACCURACY_LOG, SeqOF())


# Initial repeat offsets (RFC 8878 §3.1.1.5)
const INIT_REPEAT_OFFSETS = (1, 4, 8)


# Maximum Huffman table log (RFC 8878 §4.2.1)
const HUFTABLE_LOG_MAX = 11

# Slack bytes appended beyond the valid content of the literals and output
# buffers. wildcopy16 copies in 16-byte chunks; a copy starting at the last
# valid byte can over-read/over-write 15 bytes past the end, so those bytes
# must be allocated. The sequence loop copies 16 literal bytes even when a
# sequence has none, possibly starting just past the last literal, which
# takes one byte more.
const WILDCOPY_SLACK = 16

# Ceiling for window_size before it is narrowed to a native Int. The spec allows windows
# up to (1 << 41) + 7 * (1 << 38), and on a 32-bit build (Int == Int32) that is many orders
# of magnitude more than an Int can hold, so a value past this bound must be rejected
# here or its later narrowing would silently wrap.
const WINDOW_SIZE_MAX = Int64(typemax(Int))

# Maximum window size for streaming API to protect against excessive memory allocation from
# a potential malformed file. The spec recommends at least 8 MiB, and 128 MiB matches libzstd's
# default limit; intentional choice would be required to exceed it.
const STREAM_WINDOW_SIZE_MAX = Int64(1) << 27 # 128 MiB

const _FSE_MAX_TABLE = 512 # 1 << max accuracy_log (9 for LL/ML, 8 for OF)
const _HUF_MAX_TABLE = 1 << HUFTABLE_LOG_MAX # largest possible Huffman decode table (2048 entries)
const _HUF_MAX_SYMBOLS = 256 # one weight per possible byte value

# When a frame declares no Frame_Content_Size, its output is estimated from the
# block headers (see _frame_output_estimate): a compressed block counts as at
# most this many times its compressed size, plus _ESTIMATE_BLOCK_EXTRA bytes,
# and never more than a whole block. This keeps a few forged header bytes from
# claiming gigabytes; output past the estimate grows the buffer as it decodes.
const _ESTIMATE_RATIO_MAX = 64
const _ESTIMATE_BLOCK_EXTRA = 4096

# Stand-in for "no dictionary content". Shared because it stays empty.
const EMPTY_DICT_CONTENT = UInt8[]
