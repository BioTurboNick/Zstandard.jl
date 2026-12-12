# Time one decoding stage at a time, over the same compressed blocks, in
# ZstdInflate.jl and Zstandard.jl:
#
#   literals   decoding every block's literals section (Huffman decoding,
#              including building each block's table)
#   table      building the Huffman tables alone
#
# A whole-frame benchmark shows that one decoder is slower; this shows whether
# the literals stage is where the time goes. It calls both packages'
# internals, so it must be kept in step with them (it fails loudly if not).
#
# Usage:
#   julia test/performance/stages.jl [--quick] [filter...]

using Pkg
Pkg.activate(@__DIR__)
# Julia 1.11+ finds ZstdInflate through [sources] in Project.toml; 1.10 ignores
# that section and needs it developed into the manifest.
VERSION < v"1.11" && Pkg.develop(PackageSpec(path = joinpath(@__DIR__, "..", "..")))
Pkg.instantiate()

using ZstdInflate
import Zstandard
using CodecZstd
using CodecZstd: ZstdCompressorStream, LibZstd
using Chairmarks
using Printf

include(joinpath(@__DIR__, "common.jl"))

const ZI = ZstdInflate
const ZD = Zstandard.Decoder

# (payload position, size) of every compressed block in the first frame
function compressed_blocks(data)
    _, _, _, pos = ZI._read_frame_header(data, 5, nothing)
    blocks = Tuple{Int, Int}[]
    while true
        bh = Int(data[pos]) | Int(data[pos + 1]) << 8 | Int(data[pos + 2]) << 16
        pos += 3
        btype = (bh >> 1) & 3
        bsize = bh >> 3
        btype == 2 && push!(blocks, (pos, bsize))
        pos += btype == 1 ? 1 : bsize
        bh & 1 == 1 && break
    end
    return blocks
end

function literals_zi(data, blocks, st)
    n = 0
    for (p, s) in blocks
        lit, _ = ZI.read_literals!(data, p, p + s - 1, st)
        n += length(lit) - ZI.WILDCOPY_SLACK
    end
    return n
end

function literals_zd(data, blocks, st)
    n = 0
    GC.@preserve data for (p, s) in blocks
        _, k = ZD.decode_literals!(st, pointer(data, p), s)
        n += k
    end
    return n
end

# Literals header size of a compressed-literals block (RFC 8878 §3.1.1.3.1.1)
_lit_header(b0) = ((b0 >> 2) & 3) <= 1 ? 3 : ((b0 >> 2) & 3) == 2 ? 4 : 5

function tables_zi(data, blocks, st)
    for (p, s) in blocks
        b0 = data[p]
        b0 & 3 == 2 || continue
        h = _lit_header(b0)
        ZI.read_huffman_description!((@view data[p + h:p + s - 1]);
            scratch_buffers = (st.huf_weights, st.huf_rank_count, st.huf_rank_start, st.huf_nbits_sym1),
            rb_scratch = st.rb_lit1, fbr_scratch = st.fbr)
    end
end

function tables_zd(data, blocks, st)
    GC.@preserve data for (p, s) in blocks
        b0 = data[p]
        b0 & 3 == 2 || continue
        h = _lit_header(b0)
        ZD.read_huf_table!(st.huf_own, st.ws, pointer(data, p + h), s - h,
                           st.norm, st.symnext, st.tabsym, st.wtable)
    end
end

function main(args)
    seconds = "--quick" in args ? 0.25 : 1.0
    filters = filter(a -> !startswith(a, "--"), args)
    text4 = julia_sources()[1:4 << 20]
    cases = [
        ("huffman 10MB L3", () -> encode_stream(huffman_compressible(10_000_000))),
        ("text 4MB L1",     () -> encode_stream(text4; level = 1)),
        ("text 4MB L3",     () -> encode_stream(text4; level = 3)),
        ("text 4MB L19",    () -> encode_stream(text4; level = 19)),
        ("binary L3",       () -> encode_stream(julia_binary(); level = 3)),
    ]
    isempty(filters) || filter!(c -> any(f -> occursin(f, c[1]), filters), cases)

    println("Corpus: ", corpus_label(corpus_install()))
    println("Literals stage (MB/s of literals) and Huffman table building (us per block),")
    println("ZstdInflate.jl vs Zstandard.jl; ratio = ZstdInflate time / Zstandard.jl time\n")
    @printf("%-16s %6s %11s | %10s %10s %6s | %8s %8s %6s %10s\n", "dataset", "blocks", "literals",
            "ZstdInfl.", "Zstd.jl", "ratio", "ZstdInfl.", "Zstd.jl", "ratio", "alloc/blk")
    for (name, make) in cases
        comp = make()
        blocks = compressed_blocks(comp)
        szi = ZI.DecompressState()
        szd = ZD.DecoderState()
        nlit = literals_zi(comp, blocks, szi)
        nlit == literals_zd(comp, blocks, szd) || error("$name: the two decoders disagree on the literals")
        t_li = minimum(@be literals_zi(comp, blocks, szi) seconds = seconds).time
        t_ld = minimum(@be literals_zd(comp, blocks, szd) seconds = seconds).time
        t_ti = minimum(@be tables_zi(comp, blocks, szi) seconds = seconds).time
        t_td = minimum(@be tables_zd(comp, blocks, szd) seconds = seconds).time
        alloc = @allocated literals_zi(comp, blocks, szi)
        mb = nlit / 2^20
        nb = length(blocks)
        @printf("%-16s %6d %11s | %10.0f %10.0f %5.2fx | %8.2f %8.2f %5.2fx %10s\n", name, nb,
                Base.format_bytes(nlit), mb / t_li, mb / t_ld, t_li / t_ld,
                t_ti * 1e6 / nb, t_td * 1e6 / nb, t_ti / t_td, Base.format_bytes(alloc ÷ nb))
    end
end

main(ARGS)
