# ============================================================
# Huffman decode table
#   Reference: RFC 8878 §4.2.1.3
# ============================================================

#=
The Huffman decode table is a flat array of 2^L entries, where `L` is the maximum code length of any symbol.
The index into the table is the next `L` read from the bitstream. Each entry contains either one or two symbols,
the number of bits of the stream they take up, and the number of symbols present. If nsymbols == 1, the second
symbol entry is invalid. The design allows us to opportunistically read a second symbol in the same read.
=#

struct HuffmanTableEntry{L} # TODO: The type param may not be needed, test it
    symbols::NTuple{2, UInt8} # Second symbol is valid only if nbits_total > nbits_sym1
    stream_nbits::UInt8       # [0:L]
    nsymbols::UInt8           # 0, 1 or 2 (0 should only be present during table construction; 0 means invalid entry) TODO: Check if this is true

    function HuffmanTableEntry{L}(symbols::NTuple{2, UInt8}, stream_nbits::UInt8, nsymbols::UInt8) where L
        stream_nbits ≤ L ||
            throw(ArgumentError("zstd: Huffman table entry stream_nbits $stream_nbits exceeds max_bits ($L)"))
        0 ≤ nsymbols ≤ 2 ||
            throw(ArgumentError("zstd: Huffman table entry nsymbols must be 0, 1 or 2"))
        new{L}(symbols, stream_nbits, nsymbols)
    end
    function HuffmanTableEntry{L}() where L
        new{L}((0x00, 0x00), 0x00, 0x00)
    end
end

struct HuffmanTable{L, T <: AbstractVector{HuffmanTableEntry{L}}}
    decode_table::T
end

Base.@propagate_inbounds Base.getindex(ht::HuffmanTable, args...) = getindex(ht.decode_table, args...)

# Build a dual-symbol Huffman decode table from a weight array.
function build_huffman_table!(weights::Vector{UInt8}, max_bits::Int;
                              table_buffers::Union{Nothing, Vector{Any}} = nothing, kwargs...)
    max_bits > 0 ||
        throw(ArgumentError("zstd: all-zero Huffman weights"))
    max_bits ≤ HUFTABLE_LOG_MAX ||
        throw(ArgumentError("zstd: Huffman table log $max_bits exceeds maximum ($HUFTABLE_LOG_MAX)"))

    table_size = 1 << max_bits
    if table_buffers === nothing
        v = Vector{HuffmanTableEntry{max_bits}}(undef, table_size)
    else
        v = @something(
            table_buffers[max_bits],
            table_buffers[max_bits] = Vector{HuffmanTableEntry{max_bits}}(undef, table_size)
        )
    end
    # Keep a function barrier between the runtime value and function working on the concrete type
    return build_huffman_table!(v, weights; kwargs...)
end

function build_huffman_table!(decode_table::DenseVector{HuffmanTableEntry{L}}, weights::Vector{UInt8};
                               scratch_buffers::Union{Nothing, Tuple{AbstractVector{Int}, AbstractVector{Int}, AbstractVector{UInt8}}} = nothing) where L
    # The table is indexed by the next L bits of input; each entry holds the
    # one or two symbols those bits start with.
    #
    # Symbols are sorted by weight w, lowest first. A symbol of weight w has a
    # code n = L - w + 1 bits long, so its entry span is 2^(w-1) consecutive
    # entries: one for each value of the L - n bits after its code.
    #
    # Those bits are the start of the next code, and they count up through
    # the entry span. So the second symbol also changes only in consecutive
    # stretches, in the same sorted order: a symbol of weight w2 > n fills
    # 2^(w2-1-n) entries. The first entries in the entry span, where the next
    # code is too long to fit, hold just one symbol.
    #
    # Each entry span is therefore a few stretches of identical entries,
    # filled directly. (libzstd's HUF_readDTableX2 does the same.)
    if isa(scratch_buffers, Tuple{AbstractVector{Int}, AbstractVector{Int}, AbstractVector{UInt8}})
        weight_end  = fill!(resize!(scratch_buffers[1], L + 1), 0)
        entry_start = resize!(scratch_buffers[2], L + 1)
        sorted      = resize!(scratch_buffers[3], length(weights))
    else
        weight_end  = zeros(Int, L + 1)
        entry_start = Vector{Int}(undef, L + 1)
        sorted      = Vector{UInt8}(undef, length(weights))
    end
    @inbounds begin
        for w ∈ weights
            w > 0 || continue
            w ≤ L ||
                throw(ArgumentError("zstd: Huffman weight $w exceeds table log ($L)"))
            weight_end[w] += 1
        end
        # Where each weight starts, in symbols (weight_end, for now) and in table
        # entries (entry_start; index L + 1 is the end of the table).
        nsyms = 0
        nentries = 0
        for w in 1:L + 1
            c = w ≤ L ? weight_end[w] : 0
            weight_end[w] = nsyms
            entry_start[w] = nentries
            nsyms += c
            nentries += c << (w - 1)
        end
        nentries ≤ length(decode_table) ||
            throw(ArgumentError("zstd: invalid Huffman weight sum"))
        # The symbols in layout order. Afterwards weight_end[w] is where weight w
        # ends in `sorted`, which is where weight w + 1 starts.
        for (i, w) ∈ enumerate(weights)
            w > 0 || continue
            weight_end[w] += 1
            sorted[weight_end[w]] = UInt8(i - 1)
        end

        pos = 0
        k = 1
        while k ≤ nsyms
            s1 = sorted[k]
            w1 = Int(weights[s1 + 1])
            n1 = L - w1 + 1
            entry_span = 1 << (w1 - 1)
            first = pos
            single = HuffmanTableEntry{L}((s1, 0x00), UInt8(n1), 0x01)
            # Entries whose next code is longer than the L - n1 bits left.
            nsingle = w1 == 1 ? entry_span : entry_start[n1 + 1] >> n1
            for e in pos + 1:pos + nsingle
                decode_table[e] = single
            end
            p = pos + nsingle
            if w1 > 1
                for j in weight_end[n1] + 1:nsyms   # the symbols of weight n1 + 1 and up
                    s2 = sorted[j]
                    w2 = Int(weights[s2 + 1])
                    len = 1 << (w2 - 1 - n1)
                    pair = HuffmanTableEntry{L}((s1, s2), UInt8(n1 + L - w2 + 1), 0x02)
                    for e in p + 1:p + len
                        decode_table[e] = pair
                    end
                    p += len
                end
            end
            pos += entry_span
            k += 1
            # The other symbols of this weight get entry spans laid out the
            # same, with their own first symbol
            GC.@preserve decode_table begin
                t = Ptr{UInt32}(pointer(decode_table))
                while k ≤ nsyms && weights[sorted[k] + 1] == w1
                    s = UInt32(sorted[k])
                    for e in 0:entry_span - 1
                        unsafe_store!(t, (unsafe_load(t, first + e + 1) & 0xffffff00) | s, pos + e + 1)
                    end
                    pos += entry_span
                    k += 1
                end
            end
        end
        # Final symbol, if any; has no stored weight.
        for e in pos + 1:length(decode_table)
            decode_table[e] = HuffmanTableEntry{L}()
        end
    end

    return HuffmanTable{L, typeof(decode_table)}(decode_table)
end

# ============================================================
# Huffman tree loading
#   Reference: RFC 8878 §4.2.1
# ============================================================

function read_huffman_description!(data::AbstractVector{UInt8};
                                   scratch_buffers::Union{Nothing, Tuple{AbstractVector{UInt8}, AbstractVector{Int}, AbstractVector{Int}, AbstractVector{UInt8}}} = nothing,
                                   rb_scratch::Union{Nothing, ReverseBitReader} = nothing,
                                   fbr_scratch::Union{Nothing, ForwardBitReader} = nothing,
                                   fse_scratch::Union{Nothing, Tuple{Vector{Int16}, Vector{Int}, FSEDistTable}} = nothing,
                                   table_buffers::Union{Nothing, Vector{Any}} = nothing)
    length(data) ≥ 1 ||
        throw(ArgumentError("zstd: truncated Huffman table description"))
    headerByte = Int(data[1]) # RFC 8878 §4.2.1.1
    weights = scratch_buffers !== nothing ? scratch_buffers[1] : UInt8[]
    is_fse_encoded = headerByte < 128
    if is_fse_encoded
        nbytes = headerByte
        length(data) ≥ nbytes + 1 ||
            throw(ArgumentError("zstd: truncated Huffman table description"))
        view = @view data[2:nbytes + 1]
        br = fbr_scratch !== nothing ? reinit!(fbr_scratch, view) : ForwardBitReader(view)
        _, table_log = _read_fse_weights!(weights, br, nbytes, rb_scratch, fse_scratch)
    else
        nsyms = headerByte - 127
        nbytes = (nsyms + 1) >> 1
        length(data) ≥ nbytes + 1 ||
            throw(ArgumentError("zstd: truncated Huffman table description"))
        weightdata = @view data[2:nbytes + 1]
        _, table_log = _read_direct_weights!(weights, weightdata, nsyms)
    end
    scratch_buffers !== nothing && (scratch_buffers = scratch_buffers[2:4])
    ht = build_huffman_table!(weights, table_log; scratch_buffers, table_buffers)
    return ht, nbytes + 1
end

function _read_direct_weights!(weights::Vector{UInt8}, data::AbstractVector{UInt8}, nsyms::Int)
    nbytes = (nsyms + 1) >> 1
    resize!(weights, nsyms + 1)
    for i in 1:nbytes
        b = data[i]
        j = (i - 1) * 2 + 1
        lowbits, weights[j] = splitbyte(b)
        j + 1 ≤ nsyms &&
            (weights[j + 1] = lowbits)
    end
    last_w, table_log = _infer_last_weight(weights, nsyms)
    weights[end] = last_w
    return weights, table_log
end

# RFC 8878 §4.2.1.2
function _read_fse_weights!(weights::Vector{UInt8}, br::ForwardBitReader, byte_limit::Int,
                             rb_scratch::Union{Nothing, ReverseBitReader} = nothing,
                             fse_scratch::Union{Nothing, Tuple{Vector{Int16}, Vector{Int}, FSEDistTable}} = nothing)
    if fse_scratch === nothing
        al, dist = read_fse_dist!(br, HUFTABLE_LOG_MAX)
        t = build_fse_table(dist, al, RawSym())
    else
        norm, occ, slot = fse_scratch
        al, dist = read_fse_dist!(br, norm)
        t = build_fse_table!(dist, al, slot, occ, RawSym())
    end

    pos_after = byte_pos(br)
    n_remain = byte_limit - pos_after + 1
    n_remain > 0 ||
        throw(ArgumentError("zstd: no data for Huffman weight FSE stream"))

    view = @view br.data[pos_after:pos_after + n_remain - 1]
    rb = rb_scratch !== nothing ? reinit!(rb_scratch, view) : ReverseBitReader(view)

    state1 = dist_table_init!(rb, t)
    state2 = dist_table_init!(rb, t)

    # The two interleaved states decode until the stream is overrun, then the
    # other state gives one last symbol (RFC 8878 §4.2.1.2). The bits are read
    # in libzstd's window form (_bitd_reload in decompress.jl), carrying on from
    # where `rb` is: a weight table's log is at most 6, so a pair of reads takes
    # at most 12 bits and one reload before each pair suffices, and overrunning
    # the stream is `consumed` passing 64 with the window at its start.
    data = rb.data
    len = length(data)
    start = pointer(data)
    consumed = 8 * (len - rb.pos) - rb.nbits
    entries = t.entries
    n = 0
    resize!(weights, 256)  # at most 255 decoded, plus the last weight
    GC.@preserve data entries begin
        if len ≥ 8
            bptr = start + (len - 8)
            bits = ltoh(unsafe_load(Ptr{UInt64}(bptr)))
        else
            bptr = start
            bits = UInt64(0)
            for j in 0:len - 1
                bits |= UInt64(unsafe_load(start + j)) << (8j)
            end
            consumed += 8 * (8 - len)
        end
        @inbounds while true
            bits, consumed, bptr = _bitd_reload(bits, consumed, bptr, start)
            e1 = entries[state1 + 1]
            n += 1; weights[n] = _fse_base(e1) % UInt8
            state1 = _fse_next(e1) + _bitd_peek(bits, consumed, _fse_nb(e1)); consumed += _fse_nb(e1)
            if consumed > 64 || n ≥ 255
                n += 1; weights[n] = _fse_base(entries[state2 + 1]) % UInt8
                break
            end
            e2 = entries[state2 + 1]
            n += 1; weights[n] = _fse_base(e2) % UInt8
            state2 = _fse_next(e2) + _bitd_peek(bits, consumed, _fse_nb(e2)); consumed += _fse_nb(e2)
            if consumed > 64 || n ≥ 255
                n += 1; weights[n] = _fse_base(entries[state1 + 1]) % UInt8
                break
            end
        end
    end
    resize!(weights, n)

    last_w, table_log = _infer_last_weight(weights)
    push!(weights, UInt8(last_w))

    return weights, table_log
end

# `n` is the number of weights to sum. It is an explicit argument because the
# direct-weight path reserves a trailing slot in `weights` for the weight this
# function infers; that slot must not be summed.
function _infer_last_weight(weights::AbstractVector{UInt8}, n::Int = length(weights))
    total = 0
    @inbounds for i in 1:n
        w = Int(weights[i])
        w > 0 && (total += 1 << (w - 1))
    end
    total > 0 || return (1, 1)  # single symbol edge case
    table_log = _flog2(total) + 1
    p = UInt64(1) << table_log
    p > total || (table_log += 1; p <<= 1)
    rest = Int(p - total)
    rest > 0 && (rest & (rest - 1)) == 0 ||
        throw(ArgumentError("zstd: invalid Huffman weight sum"))
    last_w = _flog2(rest) + 1
    return last_w, table_log
end


# ============================================================
# Huffman stream decoding
#   Reference: RFC 8878 §4.2.2
# ============================================================

# @noinline throw helper keeps the cold error path out of _decode_4streams!'s
# codegen (guarded by an instruction/call-count regression test).
@noinline _throw_invalid_stream_sizes() =
    throw(ArgumentError("zstd: invalid literals stream sizes"))

# Permutation of (1,2,3,4) descending by r[i], i.e. r[i[1]] ≥ r[i[2]] ≥ r[i[3]] ≥ r[i[4]].
# Equivalent to sortperm(collect(r); rev=true) for exactly 4 elements, via the
# standard optimal 5-comparator sorting network. Avoids overhead.
@inline function _sortperm4_desc(r::NTuple{4, Int})
    i1, i2, i3, i4 = 1, 2, 3, 4
    r[i1] < r[i2] && ((i1, i2) = (i2, i1))
    r[i3] < r[i4] && ((i3, i4) = (i4, i3))
    r[i1] < r[i3] && ((i1, i3) = (i3, i1))
    r[i2] < r[i4] && ((i2, i4) = (i4, i2))
    r[i2] < r[i3] && ((i2, i3) = (i3, i2))
    return (i1, i2, i3, i4)
end

# Decode four Huffman streams in lockstep, until one of them runs out of room
#
# All reader state is copied into local scalars for the duration of the loop and
# written back to `rb` once, on exit.
#
# Scalar beats SIMD here, which is not the obvious outcome with four independent
# streams to work on. The table lookup is a gather, and both its index and its
# result have to be in GPRs, so a vector of output pointers would have to be
# taken apart and rebuilt every iteration regardless. Measured: holding them in
# a `Vec{4,Int}` replaces four `addq` with one `vpaddq` -- itself no slower than
# the adds it stands in for -- and pays for those three saved instructions with
# four extracts and four reinserts, every iteration.
@inline function _decode_phase1!(rb::ReverseBitReaderX{4, T}, ht::HuffmanTable{L},
                                  out::Vector{UInt8}, oi::NTuple{4, Int},
                                  safeends::NTuple{4, Int}) where {L, T}
    # Sentinel encoding leaves 63 - (consumed & 7) = 56 valid bits after a refill
    safe_n = 56 ÷ L
    d1, d2, d3, d4 = rb.data
    n1, n2, n3, n4 = Int(rb.nbits[1]), Int(rb.nbits[2]), Int(rb.nbits[3]), Int(rb.nbits[4])
    p1, p2, p3, p4 = Int(rb.pos[1]), Int(rb.pos[2]), Int(rb.pos[3]), Int(rb.pos[4])
    o1, o2, o3, o4 = oi
    e1, e2, e3, e4 = safeends

    # Sentinel form loads a whole 8-byte window below the byte holding the next
    # bit, and the refill steps back up to 7 further bytes first, so a stream
    # needs 15 bytes in hand. Anything shorter skips phase 1.
    P1 = _sent_byte_pos(n1, p1); P2 = _sent_byte_pos(n2, p2)
    P3 = _sent_byte_pos(n3, p3); P4 = _sent_byte_pos(n4, p4)
    (n1 ≥ 1 && n2 ≥ 1 && n3 ≥ 1 && n4 ≥ 1 &&
     P1 ≥ 15 && P2 ≥ 15 && P3 ≥ 15 && P4 ≥ 15) || return oi

    b1, P1 = _sent_enter(d1, n1, p1); b2, P2 = _sent_enter(d2, n2, p2)
    b3, P3 = _sent_enter(d3, n3, p3); b4, P4 = _sent_enter(d4, n4, p4)
    tbl = ht.decode_table
    GC.@preserve out tbl begin
        outp = pointer(out)
        # Walk `out` with one raw pointer per stream rather than an index per
        # stream plus a shared base. Same information, one fewer live value, and
        # the store becomes a bare `[q]` instead of `[base + idx - 1]`
        q1 = outp + (o1 - 1); q2 = outp + (o2 - 1)
        q3 = outp + (o3 - 1); q4 = outp + (o4 - 1)
        qe1 = outp + (e1 - 1); qe2 = outp + (e2 - 1)
        qe3 = outp + (e3 - 1); qe4 = outp + (e4 - 1)
        # A `HuffmanTableEntry` is exactly four bytes -- (sym1, sym2), stream_nbits,
        # nsymbols; need to load as a single value to avoid extra instructions and
        # possible register spilling.
        tblp = Ptr{UInt32}(pointer(tbl))
        # libzstd's `olimit` trick (huf_decompress_amd64.S): instead of testing
        # eight conditions before every refill, work out how many whole rounds
        # are safe for all four streams and then run that many unchecked.
        step_out = 2 * safe_n
        while true
            nrounds = min((qe1 - q1) ÷ step_out, (qe2 - q2) ÷ step_out,
                          (qe3 - q3) ÷ step_out, (qe4 - q4) ÷ step_out,
                          (P1 - 15) ÷ 7, (P2 - 15) ÷ 7,
                          (P3 - 15) ÷ 7, (P4 - 15) ÷ 7)
            nrounds ≤ 0 && break
            for _ in 1:nrounds
                b1, P1 = _sent_refill(d1, b1, P1)
                b2, P2 = _sent_refill(d2, b2, P2)
                b3, P3 = _sent_refill(d3, b3, P3)
                b4, P4 = _sent_refill(d4, b4, P4)
                for _ in 1:safe_n
                    t1 = ltoh(unsafe_load(tblp, _shr(b1, 64 - L) % Int + 1))
                    t2 = ltoh(unsafe_load(tblp, _shr(b2, 64 - L) % Int + 1))
                    t3 = ltoh(unsafe_load(tblp, _shr(b3, 64 - L) % Int + 1))
                    t4 = ltoh(unsafe_load(tblp, _shr(b4, 64 - L) % Int + 1))
                    unsafe_store!(Ptr{UInt16}(q1), htol(t1 % UInt16))
                    unsafe_store!(Ptr{UInt16}(q2), htol(t2 % UInt16))
                    unsafe_store!(Ptr{UInt16}(q3), htol(t3 % UInt16))
                    unsafe_store!(Ptr{UInt16}(q4), htol(t4 % UInt16))
                    # The shift count is only ever consumed by `_shl`, which masks
                    # to 6 bits, so the nsymbols byte riding along above
                    # stream_nbits is harmless and needs no masking off.
                    b1 = _shl(b1, Int(t1 >> 16)); q1 += Int(t1 >> 24)
                    b2 = _shl(b2, Int(t2 >> 16)); q2 += Int(t2 >> 24)
                    b3 = _shl(b3, Int(t3 >> 16)); q3 += Int(t3 >> 24)
                    b4 = _shl(b4, Int(t4 >> 16)); q4 += Int(t4 >> 24)
                    # Keep the four streams scalar; LLVM on Julia 1.12+ was
                    # vectorizing them with slower instructions
                    b1 = _opaque(b1); b2 = _opaque(b2)
                    b3 = _opaque(b3); b4 = _opaque(b4)
                end
            end
        end
        o1 = Int(q1 - outp) + 1; o2 = Int(q2 - outp) + 1
        o3 = Int(q3 - outp) + 1; o4 = Int(q4 - outp) + 1
        # Hand back conventional state for the tail phases.
        b1, n1, p1 = _sent_leave(d1, b1, P1); b2, n2, p2 = _sent_leave(d2, b2, P2)
        b3, n3, p3 = _sent_leave(d3, b3, P3); b4, n4, p4 = _sent_leave(d4, b4, P4)
    end
    rb.bits  = (b1, b2, b3, b4)
    rb.nbits = (Int64(n1), Int64(n2), Int64(n3), Int64(n4))
    rb.pos   = (Int64(p1), Int64(p2), Int64(p3), Int64(p4))
    return (o1, o2, o3, o4)
end

# Decode the four Huffman streams stored in `data` using the lookup table `ht` and store
# the result in `literals`. This code is tuned to promote LLVM SIMD instructions; changes
# in it or the functions it calls could break this. Use caution.
function _decode_4streams!(data::AbstractVector{UInt8}, ht::HuffmanTable{L},
                            literals::Vector{UInt8}, regen_size::Int,
                            scratch::Huffman4StreamScratch) where L
    # Read stream-start indexes from the 6-byte jump table (RFC 8878 §3.1.1.3.1.6).
    # The caller guarantees length(data) ≥ 10 (jump table + four non-empty
    # streams); the stream boundaries themselves are attacker-controlled and
    # must be validated before use.
    s1_start = 7
    s2_start = s1_start + Int(_le16(data, 1))
    s3_start = s2_start + Int(_le16(data, 3))
    s4_start = s3_start + Int(_le16(data, 5))
    s4_end = length(data)
    (s1_start < s2_start < s3_start < s4_start ≤ s4_end) ||
        _throw_invalid_stream_sizes()

    seg_n = (regen_size + 3) >> 2
    safe_n = 57 ÷ L
    oi = (1, 1 + seg_n, 1 + 2seg_n, 1 + 3seg_n)
    ends = (seg_n, 2seg_n, 3seg_n, regen_size)
    safeends = (ends[1] - 2safe_n, ends[2] - 2safe_n, ends[3] - 2safe_n, ends[4] - 2safe_n)

    # Phase 1: SIMD parallel processing of the four streams until at least one is exhausted (within safe window)
    rb4x = reinit!(scratch.rb4x,
        @view(data[s1_start:s2_start-1]),
        @view(data[s2_start:s3_start-1]),
        @view(data[s3_start:s4_start-1]),
        @view(data[s4_start:s4_end]),
    )
    oi = _decode_phase1!(rb4x, ht, literals, oi, safeends)

    # Phase 2A: SIMD parallel processing of the top pair of streams with the most work remaining
    r = (safeends[1] - oi[1], safeends[2] - oi[2],
         safeends[3] - oi[3], safeends[4] - oi[4])
    ia, ib, ic, id = _sortperm4_desc(r)

    s1 = _extract_stream!(scratch.s1, rb4x, Val(1))
    s2 = _extract_stream!(scratch.s2, rb4x, Val(2))
    s3 = _extract_stream!(scratch.s3, rb4x, Val(3))
    s4 = _extract_stream!(scratch.s4, rb4x, Val(4))
    sv = (s1, s2, s3, s4)

    rbA = reinit!(scratch.rbA, sv[ia], sv[ib])
    oi_A = Vec{2, Int}((oi[ia], oi[ib]))
    se_A = Vec{2, Int}((safeends[ia], safeends[ib]))
    while all(oi_A ≤ se_A)
        refill_unchecked!(rbA)
        for _ in 1:safe_n
            nread = decode2x2!(rbA, ht, literals, oi_A)
            oi_A += nread
        end
    end
    ra_ia = _extract_stream!(scratch.ra_ia, rbA, Val(1))
    ra_ib = _extract_stream!(scratch.ra_ib, rbA, Val(2))

    # Phase 2B: SIMD parallel processing of the survivor with the last unexhausted stream
    ia_alive = oi_A[1] ≤ se_A[1]
    re_2a  = ia_alive ? ra_ia        : ra_ib
    oi_2a  = ia_alive ? Int(oi_A[1]) : Int(oi_A[2])
    se_2a  = ia_alive ? safeends[ia] : safeends[ib]

    rbB = reinit!(scratch.rbB, re_2a, sv[ic])
    oi_B = Vec{2, Int}((oi_2a, oi[ic]))
    se_B = Vec{2, Int}((se_2a, safeends[ic]))
    while all(oi_B ≤ se_B)
        refill_unchecked!(rbB)
        for _ in 1:safe_n
            nread = decode2x2!(rbB, ht, literals, oi_B)
            oi_B += nread
        end
    end
    rb_2b  = _extract_stream!(scratch.rb_2b, rbB, Val(1))    # survivor-of-2a reader, updated
    rb_ic2 = _extract_stream!(scratch.rb_ic2, rbB, Val(2))   # ic reader, updated

    # Phase 2C: Process remaining unexhausted stream
    ie_alive = oi_B[1] ≤ se_B[1]
    re_2b  = ie_alive ? rb_2b  : rb_ic2
    oi_2b  = ie_alive ? Int(oi_B[1]) : Int(oi_B[2])
    se_2b  = ie_alive ? se_2a  : safeends[ic]
    while oi_2b ≤ se_2b
        refill!(re_2b)
        for _ in 1:safe_n
            nread = decode1x2!(re_2b, ht, literals, oi_2b)
            oi_2b += nread
        end
    end

    # Phase 3: Process any remaining tails of all four streams
    rbs = (ia_alive ? rb_2b  : ra_ia, ia_alive ? ra_ib  : rb_2b, rb_ic2, sv[id])
    oi = (
        ia_alive ? (ie_alive ? oi_2b : Int(oi_B[1])) : Int(oi_A[1]),
        ia_alive ? Int(oi_A[2]) : (ie_alive ? oi_2b : Int(oi_B[1])),
        ie_alive ? Int(oi_B[2]) : oi_2b,
        oi[id]
    )
    perm = (ia, ib, ic, id)

    let p = oi[1]; while p ≤ ends[perm[1]]; p += decode1x2_tail!(rbs[1], ht, literals, p); end; end
    let p = oi[2]; while p ≤ ends[perm[2]]; p += decode1x2_tail!(rbs[2], ht, literals, p); end; end
    let p = oi[3]; while p ≤ ends[perm[3]]; p += decode1x2_tail!(rbs[3], ht, literals, p); end; end
    let p = oi[4]; while p ≤ ends[perm[4]]; p += decode1x2_tail!(rbs[4], ht, literals, p); end; end

    return
end

# Read 1-2 symbols from 2 streams and return the number of symbols read
# Always writes 2 symbols even if only the first is valid; up to the caller to provide room
@inline function decode2x2!(rb::ReverseBitReaderX{2}, ht::HuffmanTable{L}, out::Vector{UInt8}, oi::Vec{2, Int}) where L
    i = peek(rb, Val(L))
    @inbounds entry = (
        ht[i[1] % Int + 1],
        ht[i[2] % Int + 1]
    )
    GC.@preserve out begin
        unsafe_store!.(Ptr{NTuple{2, UInt8}}.(pointer.(Ref(out), Tuple(oi))), htol.(getfield.(entry, :symbols)))
    end
    nbits_consumed = (Int(entry[1].stream_nbits), Int(entry[2].stream_nbits))
    skip(rb, nbits_consumed)
    return Vec{2, Int64}((Int64(entry[1].nsymbols), Int64(entry[2].nsymbols)))
end

# Read 1-2 symbols from 1 stream and return the number of symbols read
# Always writes 2 symbols even if only the first is valid; up to the caller to provide room
@inline function decode1x2!(rb::ReverseBitReader, ht::HuffmanTable{L}, out::Vector{UInt8}, o::Int) where L
    i = peek(rb, Val(L))
    @inbounds entry = ht[i[1] % Int + 1]
    GC.@preserve out begin
        unsafe_store!(Ptr{NTuple{2, UInt8}}(pointer(out, o)), htol(entry.symbols))
    end
    nbits_consumed = Int(entry.stream_nbits)
    skip(rb, nbits_consumed)
    return Int64(entry.nsymbols)
end

# Read 1-2 symbols from 1 stream and return the number of symbols read
# Does not write second symbol if it is not present
@inline function decode1x2_tail!(rb::ReverseBitReader, ht::HuffmanTable{L}, out::Vector{UInt8}, o::Int) where L
    rb.nbits ≥ L || refill!(rb)
    i = peek(rb, Val(L))
    entry = @inbounds ht.decode_table[i + 1]
    nbits_consumed = Int(entry.stream_nbits)
    @inbounds out[o] = entry.symbols[1]
    skip(rb, nbits_consumed)
    if entry.nsymbols == 2
        @inbounds out[o + 1] = entry.symbols[2]
    end
    return entry.nsymbols
end
