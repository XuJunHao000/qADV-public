# Build the package-owned C backends from source with bounded parallelism.
# Numerical compiler flags remain in the respective Makefiles.
source_root = normpath(joinpath(@__DIR__, "..", "src", "quantum_core_algorithms"))
for backend in ("c_exact_trotter", "c_grover")
    directory = joinpath(source_root, backend)
    isfile(joinpath(directory, "Makefile")) || error("Missing C backend Makefile: " * directory)
    run(`make -j1 -C $directory`)
end
