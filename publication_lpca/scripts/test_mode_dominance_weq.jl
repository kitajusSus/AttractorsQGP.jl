"""
    test_mode_dominance_weq.jl
    Test wariantu 1 (znormalizowana szerokość równoważna piku W_eq = mean(N_b / N_max))
    na histogramie d_PR identycznym z funkcją `marchenko()`.

    Sprawdza:
    1. Jak zachowuje się W_eq(K) od K = 2D wzwyż dla MIS (D=2) oraz HJSW (D=3).
    2. Jaką wrażliwość ma W_eq na wybór liczby binów B (B = 20, 40, 80 oraz reguła Freedmana-Diaconisa).
    3. Dla jakiego K* spełnione jest kryterium dominacji dominanty W_eq(K) <= η.
"""

using AttractorsQGP
using HDF5
using LinearAlgebra
using NearestNeighbors
using Statistics
using Printf

function compute_weq_from_histogram(d_pr::AbstractVector{<:Real}, D::Int; n_bins::Int = 40)
    _, scaled, _ = AttractorsQGP._bin_pr_dimensions(d_pr; n_bins = n_bins, range_limits = (1.0, Float64(D)))
    w_eq = mean(scaled) # (1/B) * sum(N_b / N_max) = N_bar / N_max
    return w_eq
end

function freedman_diaconis_bins(d_pr::AbstractVector{<:Real}, D::Int; min_bins::Int = 10, max_bins::Int = 200)
    vals = filter(isfinite, d_pr)
    n = length(vals)
    n < 2 && return 40
    q25, q75 = quantile(vals, (0.25, 0.75))
    iqr = q75 - q25
    iqr <= 0 && return 40
    h = 2.0 * iqr * n^(-1 / 3)
    b = round(Int, (D - 1.0) / h)
    return clamp(b, min_bins, max_bins)
end

function sweep_weq(
        dataset_path::AbstractString,
        model_name::AbstractString,
        D::Int;
        tau::Real = 0.20,
        tau0::Real = 0.20,
        k_values::AbstractVector{Int} = [4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64],
        eta_threshold::Real = 0.25
    )
    println("\n" * "="^95)
    println("  MODEL: $model_name (D = $D, tau = $tau fm/c, K_min = 2D = $(2D), próg η = $eta_threshold)")
    println("="^95)

    dane = h5open(dataset_path, "r") do f
        f["dataset"][:, :]
    end
    feature_cols = collect(2:(D + 1))

    # Takie samo skalowanie początkowe (frozen at tau0) jak w `marchenko()`
    _, X0 = get_tau_slice(dane, tau0; feature_cols = feature_cols, nearest = true)
    scales = vec(std(X0, dims = 1))
    scales[scales .== 0.0] .= 1.0

    _, Xt = get_tau_slice(dane, tau; feature_cols = feature_cols, nearest = true)
    Z = AttractorsQGP.apply_frozen_scales(Xt, scales)
    N = size(Z, 1)

    ks = filter(k -> 2 * D <= k < N, collect(k_values))
    max_k = maximum(ks)

    tree = KDTree(transpose(Z))
    knn_idxs_all, _ = knn(tree, transpose(Z), max_k, true)

    @printf(
        "  %4s | %6s | %6s | %6s | %8s | %8s | %8s | %11s | %6s | %s\n",
        "K", "mean", "med", "mode", "W_eq(20)", "W_eq(40)", "W_eq(80)", "W_eq(FD, B)", "R_peak", "Dominuje?"
    )
    println("  " * "-"^91)

    k_star = nothing

    for k in ks
        d_pr = zeros(Float64, N)
        for i in 1:N
            Y = Z[knn_idxs_all[i][1:k], :]
            Y .-= mean(Y, dims = 1)
            C = (transpose(Y) * Y) ./ (k - 1)
            ev = max.(eigvals(Symmetric(C)), 0.0)
            s1 = sum(ev)
            s2 = sum(ev .^ 2)
            d_pr[i] = s2 > 0.0 ? (s1^2) / s2 : 1.0
        end

        m_mean = mean(d_pr)
        m_med = median(d_pr)
        m_mode = AttractorsQGP._estimate_mode(d_pr, 1.0, Float64(D); n_bins = 40)

        w20 = compute_weq_from_histogram(d_pr, D; n_bins = 20)
        w40 = compute_weq_from_histogram(d_pr, D; n_bins = 40)
        w80 = compute_weq_from_histogram(d_pr, D; n_bins = 80)

        b_fd = freedman_diaconis_bins(d_pr, D)
        w_fd = compute_weq_from_histogram(d_pr, D; n_bins = b_fd)

        r_peak = 1.0 / w40
        ok = w40 <= eta_threshold
        if ok && k_star === nothing
            k_star = k
        end

        @printf(
            "  %4d | %6.3f | %6.3f | %6.3f | %8.4f | %8.4f | %8.4f | %5.4f (%3d) | %6.2f | %s\n",
            k, m_mean, m_med, m_mode, w20, w40, w80, w_fd, b_fd, r_peak, ok ? "TAK ✓" : "nie"
        )
    end

    println("  " * "-"^91)
    if k_star !== nothing
        println("  -> Pierwsze K spełniające W_eq(40) <= $eta_threshold: K* = $k_star")
    else
        println("  -> Żadne K z zakresu nie spełniło W_eq(40) <= $eta_threshold")
    end
end

function main()
    mis_path = joinpath(@__DIR__, "..", "..", "datasets", "hjsw_lpca", "mis_matched_seed5.h5")
    hjsw_path = joinpath(@__DIR__, "..", "..", "datasets", "hjsw_lpca", "hjsw_matched_seed5.h5")

    ks = [4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96]

    sweep_weq(mis_path, "Conformal MIS", 2; tau = 0.20, k_values = ks, eta_threshold = 0.25)
    sweep_weq(mis_path, "Conformal MIS (atraktor)", 2; tau = 2.00, k_values = ks, eta_threshold = 0.25)
    sweep_weq(hjsw_path, "HJSW", 3; tau = 0.20, k_values = ks, eta_threshold = 0.25)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
