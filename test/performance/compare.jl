# Compare two runs of test_performance.jl saved with --csv.
#
# Usage:
#   julia test/performance/compare.jl before.csv after.csv [impl...]
#
# Prints, for every measurement present in both files, the throughput before
# and after and the change in time (negative is faster). With impl names given
# (e.g. ZstdInflate), only those implementations are shown. The other
# implementations do not change between runs of the same machine, so their
# rows show how much of a change is noise. Where both runs recorded the middle
# half of their samples (the 25th to 75th percentile), a change whose two
# ranges overlap is marked `~`: it is within the runs' noise.

using Printf

function load(path)
    meta = String[]
    rows = Dict{NTuple{4, String}, Tuple{Float64, Int, String, Float64, Float64}}()
    order = NTuple{4, String}[]
    for line in eachline(path)
        if startswith(line, "#")
            push!(meta, strip(line[2:end]))
        elseif !startswith(line, "section,") && !isempty(line)
            f = split(line, ',')
            # Runs saved before bytes_alloc was added have 8 fields, and
            # before the percentiles were, 9.
            length(f) in (8, 9, 11) || error("$path: malformed line: $line")
            key = (f[1], f[2], f[3], f[4])
            lo, hi = length(f) == 11 ? (parse(Float64, f[10]), parse(Float64, f[11])) : (NaN, NaN)
            rows[key] = (parse(Float64, f[7]), parse(Int, f[6]), f[8], lo, hi)
            push!(order, key)
        end
    end
    return meta, rows, order
end

function main(args)
    length(args) ≥ 2 || error("usage: compare.jl before.csv after.csv [impl...]")
    meta_a, a, _ = load(args[1])
    meta_b, b, order = load(args[2])
    impls = args[3:end]

    println("before: ", args[1])
    foreach(l -> println("  ", l), meta_a)
    println("after:  ", args[2])
    foreach(l -> println("  ", l), meta_b)
    envkeys(m) = filter(l -> startswith(l, "julia=") || startswith(l, "cpu=") ||
                             startswith(l, "threads=") ||
                             startswith(l, "corpus=") ||
                             startswith(l, "libzstd="), m)
    envkeys(meta_a) == envkeys(meta_b) ||
        @warn "The runs differ in Julia version, CPU, thread count, corpus or libzstd; changes are not only the code's."

    # Rows alternate between modes; show each (section, mode) group together,
    # keeping the order in which groups and rows first appear.
    groups = unique((k[1], k[3]) for k in order)
    order = [k for g in groups for k in order if (k[1], k[3]) == g]

    w = maximum(k -> length(k[2]), order; init = 7)
    current = ("", "")
    for key in order
        (isempty(impls) || key[4] in impls) || continue
        haskey(a, key) || continue
        if (key[1], key[3]) != current
            current = (key[1], key[3])
            @printf("\n%s, %s\n  %-*s  %-17s %9s %9s %8s\n", key[1], key[3], w, "dataset", "impl",
                    "MB/s", "MB/s", "time")
            @printf("  %-*s  %-17s %9s %9s %8s\n", w, "", "", "before", "after", "change")
        end
        (ta, n, sa, loa, hia) = a[key]
        (tb, _, sb, lob, hib) = b[key]
        if sa == "ok" && sb == "ok"
            mb = n / 2^20
            noise = loa ≤ hib && lob ≤ hia ? " ~" : ""   # false when either is NaN
            @printf("  %-*s  %-17s %9.0f %9.0f %+7.1f%%%s\n", w, key[2], key[4],
                    mb / (ta / 1e9), mb / (tb / 1e9), 100 * (tb / ta - 1), noise)
        else
            @printf("  %-*s  %-17s %9s %9s\n", w, key[2], key[4], sa, sb)
        end
    end
end

main(ARGS)
