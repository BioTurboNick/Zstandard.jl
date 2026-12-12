# Data generators, corpora and encoders shared by the benchmark scripts.
# Expects CodecZstd (with LibZstd), StatsBase and Random to be loaded.

# ----------------------------------------------------------------
# Data
# ----------------------------------------------------------------

# Generate n bytes with a fixed seed, so every run sees the same data.
seeded(gen, n) = (Random.seed!(42); gen(n))

# Uniformly random bytes: essentially incompressible, so stored as raw blocks.
incompressible(n) = rand(UInt8, n)

# Skewed alphabet: Huffman-compressible but not repetitive.
function huffman_compressible(n)
    w = 0.844 .^ (0:255)
    return sample(shuffle(UInt8.(0:255)), Weights(w), n)
end

# Short runs of repeated bytes: exercises back-references.
function repetitive(n)
    x = UInt8[]
    sizehint!(x, n)
    while length(x) < n
        m = min(sample(1:64), n - length(x))
        append!(x, fill(rand(UInt8), m))
    end
    return x
end

# Julia's own base/ sources, concatenated in a fixed order. Real text with
# real structure; fixed for a given Julia version (so compare runs on the same
# version).
const _JULIA_SOURCES = Ref{Vector{UInt8}}()
function julia_sources()
    isassigned(_JULIA_SOURCES) && return _JULIA_SOURCES[]
    base = joinpath(Sys.BINDIR, Base.DATAROOTDIR, "julia", "base")
    io = IOBuffer()
    for (root, _, files) in walkdir(base), f in sort(files)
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
# platform (lib/julia/*.so*, lib/julia/*.dylib, bin/*.dll).
function julia_binary()
    dirs = unique([Sys.BINDIR, joinpath(Sys.BINDIR, Base.LIBDIR),
                   joinpath(Sys.BINDIR, Base.LIBDIR, "julia")])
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
