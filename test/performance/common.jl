# Data generators, corpora and encoders shared by the benchmark scripts.
# Expects CodecZstd (with LibZstd) to be loaded.

# ----------------------------------------------------------------
# Data
# ----------------------------------------------------------------

# A small fixed pseudo-random generator (SplitMix64). Julia's own random
# streams and sampling algorithms may change between Julia versions; this does
# not, so the synthetic data are the same under every Julia version.
mutable struct SplitMix64
    state::UInt64
end
const SEED = 42

function next!(r::SplitMix64)
    r.state += 0x9e3779b97f4a7c15
    z = r.state
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end
uniform!(r::SplitMix64) = (next!(r) >> 11) * 0x1.0p-53    # in [0, 1)
below!(r::SplitMix64, n::Int) = Int(next!(r) % UInt64(n))  # in 0:n-1; bias is negligible here

# Uniformly random bytes: essentially incompressible, so stored as raw blocks.
function incompressible(n)
    r = SplitMix64(SEED)
    return UInt8[next!(r) % UInt8 for _ in 1:n]
end

# Skewed alphabet: Huffman-compressible but not repetitive. Byte values are
# shuffled, then drawn with weights 0.844^k for the k-th of them.
function huffman_compressible(n)
    r = SplitMix64(SEED)
    symbols = collect(0x00:0xff)
    for i in 256:-1:2
        j = 1 + below!(r, i)
        symbols[i], symbols[j] = symbols[j], symbols[i]
    end
    # Cumulative weights, built by repeated multiplication and addition so
    # that every Julia version computes the same values.
    cdf = Vector{Float64}(undef, 256)
    w = 1.0
    acc = 0.0
    for k in 1:256
        acc += w
        cdf[k] = acc
        w *= 0.844
    end
    x = Vector{UInt8}(undef, n)
    for i in 1:n
        k = searchsortedfirst(cdf, uniform!(r) * acc)
        x[i] = symbols[min(k, 256)]
    end
    return x
end

# Short runs (1 to 64 bytes) of repeated bytes: exercises back-references.
function repetitive(n)
    r = SplitMix64(SEED)
    x = UInt8[]
    sizehint!(x, n)
    while length(x) < n
        m = min(1 + below!(r, 64), n - length(x))
        append!(x, fill(next!(r) % UInt8, m))
    end
    return x
end

# The corpora (Julia's base/ sources and its runtime library) come from one
# Julia install: the newest released version on this machine, whichever Julia
# runs the benchmark, so that runs under different Julia versions decode the
# same data. Candidates are the running Julia and every released juliaup
# install. Set ZSTDINFLATE_CORPUS_BINDIR to the bin/ directory of an install to
# choose one instead.
struct CorpusInstall
    version::VersionNumber
    bindir::String
end

corpus_base(c::CorpusInstall) = joinpath(c.bindir, Base.DATAROOTDIR, "julia", "base")
corpus_label(c::CorpusInstall) = "Julia $(c.version) ($(normpath(joinpath(c.bindir, ".."))))"

function _juliaup_installs()
    depots = unique(filter(!isempty, [get(ENV, "JULIAUP_DEPOT_PATH", ""); DEPOT_PATH]))
    found = CorpusInstall[]
    for depot in depots
        dir = joinpath(depot, "juliaup")
        isdir(dir) || continue
        for entry in readdir(dir)
            # Released versions only: julia-1.13.4+0.x64.linux.gnu, not
            # julia-nightly or julia-1.14.0-rc1+...
            m = match(r"^julia-(\d+\.\d+\.\d+)(\+.*)?$", entry)
            m === nothing && continue
            c = CorpusInstall(VersionNumber(m[1]), joinpath(dir, entry, "bin"))
            isdir(corpus_base(c)) && push!(found, c)
        end
    end
    return found
end

const _CORPUS_INSTALL = Ref{CorpusInstall}()
function corpus_install()
    isassigned(_CORPUS_INSTALL) && return _CORPUS_INSTALL[]
    override = get(ENV, "ZSTDINFLATE_CORPUS_BINDIR", "")
    if !isempty(override)
        exe = joinpath(override, Sys.iswindows() ? "julia.exe" : "julia")
        v = VersionNumber(readchomp(`$exe --startup-file=no -e 'print(VERSION)'`))
        c = CorpusInstall(v, override)
    else
        # The running Julia goes first, so that it wins a tie.
        cands = filter(c -> isempty(c.version.prerelease),
                       [CorpusInstall(VERSION, Sys.BINDIR); _juliaup_installs()])
        isempty(cands) && (cands = [CorpusInstall(VERSION, Sys.BINDIR)])
        c = cands[argmax([c.version for c in cands])]
    end
    isdir(corpus_base(c)) || error("no Julia base/ sources at $(corpus_base(c))")
    return _CORPUS_INSTALL[] = c
end

# Julia's base/ sources, concatenated in a fixed order: real text with real
# structure.
const _JULIA_SOURCES = Ref{Vector{UInt8}}()
function julia_sources()
    isassigned(_JULIA_SOURCES) && return _JULIA_SOURCES[]
    io = IOBuffer()
    for (root, _, files) in walkdir(corpus_base(corpus_install())), f in sort(files)
        endswith(f, ".jl") && write(io, read(joinpath(root, f)))
    end
    return _JULIA_SOURCES[] = take!(io)
end

# The first n bytes of the Julia sources, repeated if they are shorter than n.
function source_text(n)
    src = julia_sources()
    return repeat(src, cld(n, length(src)))[1:n]
end

# Julia's runtime library: a real binary. Its location and extension differ by
# platform (lib/julia/*.so*, lib/julia/*.dylib, bin/*.dll), so it is the same
# file only across runs on one platform.
function julia_binary()
    bindir = corpus_install().bindir
    dirs = unique([bindir, joinpath(bindir, Base.LIBDIR), joinpath(bindir, Base.LIBDIR, "julia")])
    cands = String[]
    for d in dirs
        isdir(d) || continue
        for f in readdir(d; join = true)
            b = basename(f)
            startswith(b, "libjulia-internal") && !occursin("debug", b) &&
                !islink(f) && isfile(f) && push!(cands, f)
        end
    end
    isempty(cands) && error("libjulia-internal not found under $(join(dirs, ", "))")
    return read(argmax(filesize, cands))
end

# ----------------------------------------------------------------
# Encoding
# ----------------------------------------------------------------

_check(code) = LibZstd.ZSTD_isError(code) != 0 ?
    error("libzstd: " * unsafe_string(LibZstd.ZSTD_getErrorName(code))) : code

# Through a stream with no pledged size: the frame does not record its
# content size, so a decoder cannot size its output from the header.
encode_stream(x; level = 3) = read(ZstdCompressorStream(IOBuffer(x); level = level))

# One-shot: the frame records its content size, and optionally a checksum.
function encode_oneshot(x; level = 3, checksum = false)
    cctx = LibZstd.ZSTD_createCCtx()
    try
        _check(LibZstd.ZSTD_CCtx_setParameter(cctx, LibZstd.ZSTD_c_compressionLevel, level))
        _check(LibZstd.ZSTD_CCtx_setParameter(cctx, LibZstd.ZSTD_c_checksumFlag, Int(checksum)))
        out = Vector{UInt8}(undef, LibZstd.ZSTD_compressBound(length(x)))
        n = _check(LibZstd.ZSTD_compress2(cctx, out, length(out), x, length(x)))
        return resize!(out, n)
    finally
        LibZstd.ZSTD_freeCCtx(cctx)
    end
end

# Concatenated frames of frame_size bytes of input each.
function encode_frames(x, frame_size; encode = encode_stream)
    io = IOBuffer()
    for i in 1:frame_size:length(x)
        write(io, encode(x[i:min(i + frame_size - 1, length(x))]))
    end
    return take!(io)
end
