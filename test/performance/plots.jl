# Draw several runs of test_performance.jl, saved with --csv, as one HTML page.
#
# Usage:
#   julia test/performance/plots.jl out.html dir step...
#
# Each step is `name:label:description`, for example
#   before:Start:"Benchmark suite"  after:"Seq loop":"Sequence loop rewrite"
# and its results are read from dir/name-<julia version>.csv, one file per
# Julia version (julia +1.11 ... --csv=dir/before-1.11.csv, and so on). The page
# offers the Julia versions every step has a file for. The first step is the
# baseline and the last one is "now".
#
# The page compares ZstdInflate with each other implementation dataset by
# dataset, shows how each step moved each group of datasets, shows the bytes
# each library allocates per call (from runs that recorded them), and plots
# in-memory throughput beside libzstd. Where the latest run recorded the middle
# half of each benchmark's samples, the page draws it as the measurement's
# noise. It needs no network access to open.

function load(path)
    meta = Dict{String, String}()
    rows = Pair{NTuple{4, String}, Tuple{Int, Int, Union{Int, Nothing}, Union{Vector{Int}, Nothing}}}[]
    for line in eachline(path)
        if startswith(line, "# ") && occursin('=', line)
            k, v = split(line[3:end], '='; limit = 2)
            meta[k] = v
        elseif !startswith(line, "#") && !startswith(line, "section,") && !isempty(line)
            f = split(line, ',')
            # Runs saved before bytes_alloc was added have 8 fields, and
            # before the sample percentiles were, 9.
            length(f) in (8, 9, 11) || error("$path: malformed line: $line")
            f[8] == "ok" || continue
            ns(x) = round(Int, parse(Float64, x))
            alloc = length(f) ≥ 9 ? ns(f[9]) : nothing
            spread = length(f) == 11 ? [ns(f[10]), ns(f[11])] : nothing
            push!(rows, (f[1], f[2], f[3], f[4]) => (parse(Int, f[6]), ns(f[7]), alloc, spread))
        end
    end
    return meta, rows
end

# Just enough JSON for the page's data: strings, integers, nothing, vectors,
# tuples and string-keyed pairs.
json(io, ::Nothing) = print(io, "null")
json(io, x::Integer) = print(io, x)
function json(io, s::AbstractString)
    print(io, '"')
    for c in s
        c == '"'  ? print(io, "\\\"") :
        c == '\\' ? print(io, "\\\\") :
        c == '/'  ? print(io, "\\/") :     # keeps "</script>" out of the page
        c < ' '   ? print(io, "\\u", string(UInt16(c), base = 16, pad = 4)) :
                    print(io, c)
    end
    print(io, '"')
end
function json(io, v::Union{AbstractVector, Tuple})
    print(io, '[')
    for (i, x) in enumerate(v)
        i > 1 && print(io, ',')
        json(io, x)
    end
    print(io, ']')
end
function json(io, ps::AbstractVector{<:Pair})
    print(io, '{')
    for (i, (k, v)) in enumerate(ps)
        i > 1 && print(io, ',')
        json(io, string(k)); print(io, ':'); json(io, v)
    end
    print(io, '}')
end

function main(args)
    length(args) ≥ 3 || error("usage: plots.jl out.html dir name:label:description...")
    out, dir = args[1], args[2]
    steps = map(args[3:end]) do a
        p = split(a, ':'; limit = 3)
        length(p) == 3 || error("a step is name:label:description, not $a")
        Tuple(String.(p))
    end

    # Versions with a file for every step, newest first.
    versions_of(name) = Set(m[1] for f in readdir(dir)
                            for m in (match(Regex("^\\Q$name\\E-(.+)\\.csv\$"), f),)
                            if m !== nothing)
    versions = reduce(intersect, (versions_of(s[1]) for s in steps))
    isempty(versions) && error("no Julia version has a CSV in $dir for every step")
    versions = sort!(collect(versions); by = VersionNumber, rev = true)

    keys = Tuple{String, String, String, String, Int}[]
    index = Dict{NTuple{4, String}, Int}()
    times = Dict{Tuple{String, String}, Dict{Int, Int}}()
    allocs = Dict{Tuple{String, String}, Dict{Int, Int}}()
    spreads = Dict{Tuple{String, String}, Dict{Int, Vector{Int}}}()
    meta = Dict{String, Dict{String, String}}()
    for v in versions, (name, _, _) in steps
        m, rows = load(joinpath(dir, "$name-$v.csv"))
        name == steps[end][1] && (meta[v] = m)
        t = times[(v, name)] = Dict{Int, Int}()
        a = allocs[(v, name)] = Dict{Int, Int}()
        q = spreads[(v, name)] = Dict{Int, Vector{Int}}()
        for (k, (bytes_out, ns, alloc, spread)) in rows
            i = get!(index, k) do
                push!(keys, (k..., bytes_out))
                length(keys)
            end
            t[i] = ns
            alloc === nothing || (a[i] = alloc)
            spread === nothing || (q[i] = spread)
        end
    end

    io = IOBuffer()
    json(io, [
        "keys"   => keys,
        "stages" => [collect(s) for s in steps],
        "times"  => [v => [name => [get(times[(v, name)], i, nothing) for i in eachindex(keys)]
                           for (name, _, _) in steps] for v in versions],
        "alloc"  => [v => [name => [get(allocs[(v, name)], i, nothing) for i in eachindex(keys)]
                           for (name, _, _) in steps] for v in versions],
        "spread" => [v => [name => [get(spreads[(v, name)], i, nothing) for i in eachindex(keys)]
                           for (name, _, _) in steps] for v in versions],
        "meta"   => [v => sort!(collect(meta[v])) for v in versions],
    ])
    page = replace(read(joinpath(@__DIR__, "plots_template.html"), String),
                   "/*DATA*/null" => String(take!(io)))
    write(out, page)
    println("wrote $out: $(length(steps)) steps, Julia $(join(versions, ", ")), $(length(keys)) measurements")
end

main(ARGS)
