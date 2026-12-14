# Decompression benchmarks: ZstdInflate.jl against Zstandard.jl (pure Julia) and
# libzstd, both through CodecZstd.jl (how Julia code normally reaches libzstd,
# and the baseline every ratio is taken against) and called directly.
#
# Usage:
#   julia -t 4 test/performance/test_performance.jl [options] [filter...]
#
# Options:
#   --quick              shorter timing (0.25 s per benchmark instead of 1 s)
#   --seconds=S          timing budget per benchmark
#   --sections=a,b       any of: synthetic, corpus, frames, multiframe (default: all)
#   --modes=a,b          any of: memory, stream (default: both)
#   --markdown           print markdown tables instead of plain text
#   --csv=PATH           also write every measurement to PATH (see compare.jl)
#   --rounds=R           rounds for a benchmark faster than 100 µs (default 4)
#   filter...            run only datasets whose name contains one of these strings
#
# Every implementation's output is checked against the original data before it
# is timed; a mismatch or error is reported and that cell is left out.
# Times are medians. Throughput is in MB/s (2^20 bytes) of decompressed output.
# The CSV also records the 25th and 75th percentiles of each benchmark's sample
# times, the middle half of them, as a measure of its noise.
#
# A benchmark faster than 100 µs is measured in more rounds, spread over the
# run, and its samples are pooled: the first measurement in a process runs
# slow for some libraries, by up to 25% on 1 KB inputs. Each extra round takes
# half the time budget.
#
# Bytes allocated per call are reported too, as a multiple of the output size:
# a ratio well above 1 means an implementation copies or overallocates its
# output, a cost that times alone do not explain.
# The text and binary corpora come from the newest released Julia installed on
# this machine, not the Julia running the benchmark, so runs under different
# Julia versions decode the same data (see corpus_install in common.jl).
# The data are encoded with the same libzstd under every Julia version too:
# Project.toml pins Zstd_jll to the version that the newest Julia ships as a
# standard library (1.5.7 in Julia 1.13); update the pin when that changes.

using Pkg
Pkg.activate(@__DIR__)
# Julia 1.11+ finds ZstdInflate through [sources] in Project.toml; 1.10 ignores
# that section and needs it developed into the manifest.
VERSION < v"1.11" && Pkg.develop(PackageSpec(path = joinpath(@__DIR__, "..", "..")))
Pkg.instantiate()

using ZstdInflate
import Zstandard
using CodecZstd
using CodecZstd: ZstdDecompressor, ZstdDecompressorStream, ZstdCompressorStream, LibZstd
using Chairmarks
using Statistics: median, quantile
using Printf

# ----------------------------------------------------------------
# Options
# ----------------------------------------------------------------

const ALL_SECTIONS = [:synthetic, :corpus, :frames, :multiframe]
const ALL_MODES    = [:memory, :stream]

Base.@kwdef mutable struct Options
    seconds  :: Float64        = 1.0
    sections :: Vector{Symbol} = copy(ALL_SECTIONS)
    modes    :: Vector{Symbol} = copy(ALL_MODES)
    filters  :: Vector{String} = String[]
    markdown :: Bool           = false
    csv      :: Union{Nothing, String} = nothing
    rounds   :: Int            = 4
end

# Benchmarks with a median below this get extra rounds.
const POOL_BELOW = 100e-6

function _symbols(arg, allowed, what)
    syms = Symbol.(split(arg, ','))
    for s in syms
        s in allowed || error("unknown $what '$s'; choose from $(join(allowed, ", "))")
    end
    return syms
end

function parse_options(args)
    o = Options()
    for a in args
        if a == "--quick"
            o.seconds = 0.25
        elseif startswith(a, "--seconds=")
            o.seconds = parse(Float64, a[11:end])
        elseif startswith(a, "--sections=")
            o.sections = _symbols(a[12:end], ALL_SECTIONS, "section")
        elseif startswith(a, "--modes=")
            o.modes = _symbols(a[9:end], ALL_MODES, "mode")
        elseif a == "--markdown"
            o.markdown = true
        elseif startswith(a, "--csv=")
            o.csv = a[7:end]
        elseif startswith(a, "--rounds=")
            o.rounds = parse(Int, a[10:end])
        elseif startswith(a, "--")
            error("unknown option $a")
        else
            push!(o.filters, a)
        end
    end
    return o
end

include(joinpath(@__DIR__, "common.jl"))

# ----------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------

struct Dataset
    section::Symbol
    name::String
    make::Function   # () -> (original, compressed)
end

const _RAW_CACHE = Dict{String, Vector{UInt8}}()
cached(f, key) = get!(f, _RAW_CACHE, key)

const SIZES = [(:small, 1_000), (:medium, 100_000), (:large, 10_000_000)]
const KINDS = [
    (:incompressible, incompressible,       "random bytes; raw blocks"),
    (:huffman,        huffman_compressible, "skewed alphabet; Huffman literals, few matches"),
    (:repetitive,     repetitive,           "short byte runs; back-references"),
    (:text,           source_text,          "Julia base/ sources; literals and matches mixed"),
]

function all_datasets()
    ds = Dataset[]

    # Synthetic: each kind at three sizes, streamed at level 3 (no content size).
    for (sz, n) in SIZES, (kind, gen, _) in KINDS
        push!(ds, Dataset(:synthetic, "$sz $kind",
                          () -> (x = gen(n); (x, encode_stream(x)))))
    end

    # Realistic corpora at several levels; the same inputs as Zstandard.jl's
    # test/benchmark/inflate_compare.jl.
    text4 = () -> cached(() -> julia_sources()[1:4 << 20], "text 4MB")
    push!(ds, Dataset(:corpus, "text 64KB L3", () -> (x = julia_sources()[1:64 << 10]; (x, encode_stream(x; level = 3)))))
    for lvl in (1, 3, 19)
        push!(ds, Dataset(:corpus, "text 4MB L$lvl", () -> (x = text4(); (x, encode_stream(x; level = lvl)))))
    end
    push!(ds, Dataset(:corpus, "binary L3", () -> (x = julia_binary(); (x, encode_stream(x; level = 3)))))
    push!(ds, Dataset(:corpus, "text 4MB Zstandard.jl", () -> (x = text4(); (x, Zstandard.compress(x)))))

    # Frame format: the same data with and without a recorded content size,
    # and with a content checksum.
    huff10 = () -> cached(() -> huffman_compressible(10_000_000), "huffman 10MB")
    # Text at level 1 because its streamed blocks are well short of 128 KiB,
    # which a decoder sizing its output from block headers overestimates.
    for (base, raw, lvl) in (("text 4MB L1", text4, 1), ("huffman 10MB L3", huff10, 3))
        push!(ds, Dataset(:frames, "$base / no size",    () -> (x = raw(); (x, encode_stream(x; level = lvl)))))
        push!(ds, Dataset(:frames, "$base / size",       () -> (x = raw(); (x, encode_oneshot(x; level = lvl)))))
        push!(ds, Dataset(:frames, "$base / size+check", () -> (x = raw(); (x, encode_oneshot(x; level = lvl, checksum = true)))))
    end

    # Several concatenated frames.
    text16 = () -> cached(() -> source_text(16 << 20), "text 16MB")
    push!(ds, Dataset(:multiframe, "huffman 10MB / 100 x 100KB", () -> (x = huff10(); (x, encode_frames(x, 100_000)))))
    push!(ds, Dataset(:multiframe, "text 16MB / 16 x 1MB",       () -> (x = text16(); (x, encode_frames(x, 1 << 20)))))
    push!(ds, Dataset(:multiframe, "text 16MB / 16 x 1MB / size", () -> (x = text16(); (x, encode_frames(x, 1 << 20; encode = encode_oneshot)))))
    push!(ds, Dataset(:multiframe, "text 16MB / 256 x 64KB",     () -> (x = text16(); (x, encode_frames(x, 64 << 10)))))
    return ds
end

# ----------------------------------------------------------------
# Implementations
# ----------------------------------------------------------------

# libzstd called directly, as a caller that is handed compressed bytes and
# nothing else has to: libzstd never allocates output, so the caller sizes the
# buffer. ZSTD_decompressBound walks the frame and block headers once and gives
# the exact size when every frame records it, or else an upper bound (each
# block at its maximum size). A large input decodes straight into a buffer of
# that size, shrunk to the decoded length with resize!, which does not copy;
# the spare capacity stays. A small input decodes into a reused scratch buffer
# and copies the result out: a block's bound is 128 KiB however little it
# holds, and allocating that per call costs far more than the copy. Inputs of
# at most _LIBZSTD_SCRATCH_MAX compressed bytes take the scratch path; timing
# both paths at 1 KB, 100 KB, 256 KB, 1 MB and 4 MB put the crossover there.
# With a reused context, this is the fastest libzstd decode a caller without
# outside knowledge of the size can write, and an upper bound on what
# CodecZstd can reach. (ZSTD_decompressBound is in libzstd's experimental API,
# which the shared library exports but CodecZstd does not wrap.)
const _DCTX = Ref{Ptr{LibZstd.ZSTD_DCtx}}(C_NULL)
const _LIBZSTD_SCRATCH = UInt8[]
const _LIBZSTD_SCRATCH_MAX = 4 << 10
function libzstd_decompress(src::Vector{UInt8})
    _DCTX[] == C_NULL && (_DCTX[] = LibZstd.ZSTD_createDCtx())
    bound = ccall((:ZSTD_decompressBound, LibZstd.libzstd), Culonglong, (Ptr{UInt8}, Csize_t), src, length(src))
    bound == LibZstd.ZSTD_CONTENTSIZE_ERROR && error("libzstd: invalid frame headers")
    if length(src) ≤ _LIBZSTD_SCRATCH_MAX
        buf = _LIBZSTD_SCRATCH
        length(buf) < bound && resize!(buf, bound)
        r = _check(LibZstd.ZSTD_decompressDCtx(_DCTX[], buf, bound, src, length(src)))
        return copyto!(Vector{UInt8}(undef, r), 1, buf, 1, r)
    end
    dst = Vector{UInt8}(undef, bound)
    r = _check(LibZstd.ZSTD_decompressDCtx(_DCTX[], dst, length(dst), src, length(src)))
    return resize!(dst, r)
end

function memory_impls(section)
    impls = Pair{String, Function}[
        "ZstdInflate"  => c -> inflate_zstd(c; nthreads = 1),
        "Zstandard.jl" => c -> Zstandard.decompress(c; nthreads = 1),
        "CodecZstd"    => c -> transcode(ZstdDecompressor, c),
        "libzstd"      => c -> libzstd_decompress(c),
    ]
    if section == :multiframe
        nt = Threads.nthreads()
        if nt ≥ 2
            insert!(impls, 2, "ZstdInflate x$nt"  => c -> inflate_zstd(c; nthreads = nt))
            insert!(impls, 4, "Zstandard.jl x$nt" => c -> Zstandard.decompress(c; nthreads = nt))
        end
    end
    return impls
end

const STREAM_IMPLS = Pair{String, Function}[
    "ZstdInflate"  => io -> InflateZstdStream(io),
    "Zstandard.jl" => io -> Zstandard.ZstandardDecompressorStream(io),
    "CodecZstd"    => io -> ZstdDecompressorStream(io),
]

# Read a stream to the end and close it, as `open(...) do` would; closing lets
# implementations that pool their buffers do so.
function read_stream(mk, io)
    s = mk(io)
    x = read(s)
    close(s)
    return x
end

# ----------------------------------------------------------------
# Running
# ----------------------------------------------------------------

const BASELINE = "CodecZstd"

struct Row
    section::Symbol
    dataset::String
    mode::Symbol
    impl::String
    bytes_in::Int
    bytes_out::Int
    time::Float64    # seconds (median); NaN unless status == "ok"
    status::String   # ok, mismatch, error
    alloc::Float64   # bytes allocated per call (median round); NaN unless ok
    lo::Float64      # seconds, the 25th and 75th percentiles of the samples:
    hi::Float64      # the middle half of them; NaN unless ok
    # time, lo and hi are over every sample of every round.
end

function check_output(f, expected)
    try
        return f() == expected ? "ok" : "mismatch"
    catch err
        @warn "decoding failed" exception = err
        return "error"
    end
end

# A benchmark's samples: per-call times in seconds, pooled over every round
# that measured it, and each round's median bytes per call. Their
# spread is the noise: for inputs that allocate their output afresh on every
# call, some calls fault in new pages and take several times as long, and how
# many of those fall below the median varies from run to run.
struct Samples
    times::Vector{Float64}
    allocs::Vector{Float64}
end
Samples() = Samples(Float64[], Float64[])

# The stream is made inside the timed call, so that Chairmarks can time many
# calls per sample: one call per sample, with the stream made in setup, times
# a 1 KB input to the clock's resolution, 100 ns on Windows. Making the
# IOBuffer is a few tens of ns, the same for every implementation.
function measure!(s::Samples, f, c, mode, seconds)
    GC.gc()
    b = mode == :memory ? (@be f(c) seconds = seconds) :
                          (@be read_stream(f, IOBuffer(c)) seconds = seconds)
    append!(s.times, (x.time for x in b.samples))
    push!(s.allocs, median(b).bytes)
    return s
end

impl_table(ds::Dataset, mode) = mode == :memory ? memory_impls(ds.section) : STREAM_IMPLS
impl_fn(ds::Dataset, mode, impl) = Dict(impl_table(ds, mode))[impl]
decode(f, c, mode) = mode == :memory ? f(c) : read_stream(f, IOBuffer(c))

struct Entry
    ds::Dataset
    mode::Symbol
    impl::String
    bytes_in::Int
    bytes_out::Int
    status::String
    samples::Samples
end

function run_dataset!(entries, ds::Dataset, opts::Options)
    x, c = ds.make()
    for mode in opts.modes, (name, f) in impl_table(ds, mode)
        status = check_output(() -> decode(f, c, mode), x)
        status == "ok" || @warn "$name: $status on $(ds.name) ($mode); not timed"
        s = Samples()
        status == "ok" && measure!(s, f, c, mode, opts.seconds)
        push!(entries, Entry(ds, mode, name, length(c), length(x), status, s))
    end
end

is_fast(e::Entry) = e.status == "ok" && median(e.samples.times) < POOL_BELOW

# Rounds 2:R of the fast benchmarks, each round going once through all of them,
# so that the rounds of one benchmark fall at different points of the run.
function more_rounds!(fast::Vector{Entry}, opts::Options, progress)
    data = Dict{String, Vector{UInt8}}()
    for r in 2:opts.rounds
        progress && print(stderr, "\r\e[K  round $r of $(opts.rounds) ...")
        for e in fast
            c = get!(() -> e.ds.make()[2], data, e.ds.name)
            measure!(e.samples, impl_fn(e.ds, e.mode, e.impl), c, e.mode, opts.seconds / 2)
        end
    end
end

function Row(e::Entry)
    ok = e.status == "ok"
    t = e.samples.times
    return Row(e.ds.section, e.ds.name, e.mode, e.impl, e.bytes_in, e.bytes_out,
               ok ? median(t) : NaN, e.status, ok ? median(e.samples.allocs) : NaN,
               ok ? quantile(t, 0.25) : NaN, ok ? quantile(t, 0.75) : NaN)
end

# ----------------------------------------------------------------
# Output
# ----------------------------------------------------------------

const SECTION_TITLES = Dict(
    :synthetic  => "Synthetic data, level 3, frames without a content size",
    :corpus     => "Realistic corpora (as Zstandard.jl's inflate_compare.jl), frames without a content size",
    :frames     => "Frame format: without a content size, with one, and with a content checksum",
    :multiframe => "Concatenated frames",
)
const MODE_TITLES = Dict(:memory => "in memory", :stream => "streaming")

mbps(r::Row) = r.bytes_out / 2^20 / r.time

function cell(r::Row, base::Union{Row, Nothing}, what::Symbol)
    r.status == "ok" || return r.status
    what == :alloc && return @sprintf("%.2f", r.alloc / r.bytes_out)
    s = @sprintf("%.0f", mbps(r))
    if base !== nothing && r.impl != BASELINE && base.status == "ok"
        s *= @sprintf(" (%.2fx)", r.time / base.time)
    end
    return s
end

# what: :speed for throughput, :alloc for bytes allocated per call.
function print_group(io, rows, section, mode, markdown, what = :speed)
    group = filter(r -> r.section == section && r.mode == mode, rows)
    isempty(group) && return
    impls = unique(r.impl for r in group)
    datasets = unique(r.dataset for r in group)
    lookup = Dict((r.dataset, r.impl) => r for r in group)

    println(io, "\n### ", SECTION_TITLES[section], ", ", MODE_TITLES[mode],
            what == :alloc ? ": allocation" : "", "\n")
    println(io, what == :alloc ?
        "Bytes allocated per call, as a multiple of the output size; c.ratio = compression ratio\n" :
        "MB/s of output (time relative to $BASELINE; lower is faster); c.ratio = compression ratio\n")
    header = ["dataset", "c.ratio", impls...]
    body = map(datasets) do d
        any_r = first(r for r in group if r.dataset == d)
        base = get(lookup, (d, BASELINE), nothing)
        [d, @sprintf("%.2f", any_r.bytes_out / any_r.bytes_in),
         (haskey(lookup, (d, i)) ? cell(lookup[(d, i)], base, what) : "" for i in impls)...]
    end
    if markdown
        println(io, "| ", join(header, " | "), " |")
        println(io, "|", join(fill("---", length(header)), "|"), "|")
        foreach(b -> println(io, "| ", join(b, " | "), " |"), body)
    else
        widths = [maximum(length, [header[k]; getindex.(body, k)]) for k in eachindex(header)]
        fmt(row) = join((k == 1 ? rpad(v, widths[k]) : lpad(v, widths[k]) for (k, v) in enumerate(row)), "  ")
        println(io, "  ", fmt(header))
        println(io, "  ", "-"^(sum(widths) + 2 * (length(widths) - 1)))
        foreach(b -> println(io, "  ", fmt(b)), body)
    end
end

function environment_lines()
    commit = try
        readchomp(`git -C $(pkgdir(ZstdInflate)) rev-parse --short HEAD`)
    catch
        "unknown"
    end
    return [
        "julia=$(VERSION)",
        "cpu=$(Sys.cpu_info()[1].model)",
        "threads=$(Threads.nthreads())",
        "os=$(Sys.KERNEL)",
        "ZstdInflate=$(pkgversion(ZstdInflate)) ($commit)",
        "Zstandard=$(pkgversion(Zstandard))",
        "CodecZstd=$(pkgversion(CodecZstd))",
        "libzstd=$(unsafe_string(LibZstd.ZSTD_versionString()))",
        "corpus=$(corpus_label(corpus_install()))",
    ]
end

function write_csv(path, rows, opts)
    open(path, "w") do io
        for l in environment_lines()
            println(io, "# ", l)
        end
        println(io, "# seconds=", opts.seconds)
        println(io, "# rounds=", opts.rounds)
        println(io, "# pooled_below_ns=", round(Int, POOL_BELOW * 1e9))
        println(io, "section,dataset,mode,impl,bytes_in,bytes_out,time_ns,status,bytes_alloc,",
                "time_p25_ns,time_p75_ns")
        for r in rows
            @printf(io, "%s,%s,%s,%s,%d,%d,%.0f,%s,%.0f,%.0f,%.0f\n", r.section, r.dataset, r.mode,
                    r.impl, r.bytes_in, r.bytes_out, r.time * 1e9, r.status, r.alloc,
                    r.lo * 1e9, r.hi * 1e9)
        end
    end
end

# ----------------------------------------------------------------
# Main
# ----------------------------------------------------------------

function main(args)
    opts = parse_options(args)
    datasets = filter(all_datasets()) do d
        d.section in opts.sections &&
            (isempty(opts.filters) || any(f -> occursin(f, d.name), opts.filters))
    end
    isempty(datasets) && error("no dataset matches the given sections and filters")
    if :multiframe in opts.sections && Threads.nthreads() < 2
        @warn "Run with several threads (julia -t 4 ...) to measure parallel decoding; " *
              "the multiframe section shows serial decoding only."
    end

    println("ZstdInflate.jl decompression benchmarks")
    foreach(l -> println("  ", l), environment_lines())
    println("  seconds per benchmark=", opts.seconds, "; one under ",
            round(Int, POOL_BELOW * 1e6), " µs also gets ", opts.rounds - 1,
            " more rounds at half that each")

    entries = Entry[]
    progress = stderr isa Base.TTY
    for ds in datasets
        progress && print(stderr, "\r\e[K  ", ds.name, " ...")
        run_dataset!(entries, ds, opts)
    end
    fast = filter(is_fast, entries)
    isempty(fast) || more_rounds!(fast, opts, progress)
    progress && print(stderr, "\r\e[K")
    rows = Row.(entries)

    if :synthetic in opts.sections
        println("\nSynthetic kinds:")
        for (kind, _, desc) in KINDS
            @printf("  %-15s %s\n", kind, desc)
        end
        println("Sizes: ", join(("$s = $(Base.format_bytes(n))" for (s, n) in SIZES), ", "))
    end
    println("\nlibzstd is called directly with a reused context, its output sized by",
            " ZSTD_decompressBound (exact when every frame records its size, an upper",
            " bound otherwise; inputs up to 4 KiB decode into a reused buffer and copy",
            " out); CodecZstd is how Julia code normally calls it.")
    for section in ALL_SECTIONS, mode in ALL_MODES
        print_group(stdout, rows, section, mode, opts.markdown)
    end
    for section in ALL_SECTIONS
        print_group(stdout, rows, section, :memory, opts.markdown, :alloc)
    end

    if opts.csv !== nothing
        write_csv(opts.csv, rows, opts)
        println("\nWrote ", opts.csv)
    end
    return rows
end

main(ARGS)
