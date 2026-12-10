using LinearAlgebra, Statistics, Random, Printf

const A_GAIN = 270.0
const B_THRESH = 108.0
const D_TIME = 0.154
const GAMMA = 0.641
const TAU_S = 0.100
const TAU_AMPA = 0.002
const I0 = 0.3255
const MU0 = 30.0
const JA_EXT = 0.00052

function transfer_f(x::Float64)
    num = A_GAIN * x - B_THRESH
    abs(num) < 1e-9 && return 1.0 / D_TIME
    return num / (1.0 - exp(-D_TIME * num))
end

function simulate_value_trial(delta_v::Float64, value_bias::Float64, sigma_noise::Float64, rng::AbstractRNG)
    dt = 0.0005
    t_stim_on = 0.20
    t_max = 1.60
    n_steps = Int(round(t_max / dt))

    s1 = 0.10
    s2 = 0.10
    i_eta1 = 0.0
    i_eta2 = 0.0
    sqrt_dt_ratio = sqrt(dt / TAU_AMPA)

    j_self = 0.2609
    j_cross = 0.0497
    thresh_hz = 15.0

    decided = false
    choice = 0
    rt = t_max - t_stim_on

    for step in 1:n_steps
        t = step * dt
        stim_active = t >= t_stim_on ? 1.0 : 0.0

        v1_drive = clamp(0.10 + 0.5 * delta_v + value_bias, -0.35, 0.45)
        v2_drive = clamp(0.10 - 0.5 * delta_v - value_bias, -0.35, 0.45)

        i_stim1 = stim_active * JA_EXT * MU0 * (1.0 + v1_drive)
        i_stim2 = stim_active * JA_EXT * MU0 * (1.0 + v2_drive)

        i_eta1 += (-i_eta1 * dt / TAU_AMPA) + sigma_noise * sqrt_dt_ratio * randn(rng)
        i_eta2 += (-i_eta2 * dt / TAU_AMPA) + sigma_noise * sqrt_dt_ratio * randn(rng)

        x1 = j_self * s1 - j_cross * s2 + I0 + i_stim1 + i_eta1
        x2 = j_self * s2 - j_cross * s1 + I0 + i_stim2 + i_eta2

        r1 = transfer_f(x1)
        r2 = transfer_f(x2)

        ds1 = (-s1 / TAU_S + (1.0 - s1) * GAMMA * r1) * dt
        ds2 = (-s2 / TAU_S + (1.0 - s2) * GAMMA * r2) * dt
        s1 = clamp(s1 + ds1, 0.0, 1.0)
        s2 = clamp(s2 + ds2, 0.0, 1.0)

        if !decided && stim_active > 0.5 && (r1 >= thresh_hz || r2 >= thresh_hz)
            choice = r1 >= r2 ? 1 : 2
            rt = t - t_stim_on
            decided = true
        end
    end

    if !decided
        choice = s1 >= s2 ? 1 : 2
    end
    chose_high = (choice == 1) ? 1.0 : 0.0
    return chose_high, rt
end

function run_value_curve(out_csv::String)
    delta_vs = [-0.24, -0.12, 0.0, 0.12, 0.24]
    seeds = [11, 22, 33, 44]
    n_trials = 250
    open(out_csv, "w") do io
        println(io, "delta_v,p_choose_high,mean_rt_sec")
        for dv in delta_vs
            p_list = Float64[]
            rt_list = Float64[]
            for s in seeds
                rng = MersenneTwister(s + Int(round((dv + 1.0) * 1000)))
                ps = Float64[]
                rts = Float64[]
                for _ in 1:n_trials
                    ph, rt = simulate_value_trial(dv, 0.0, 0.022, rng)
                    push!(ps, ph)
                    push!(rts, rt)
                end
                push!(p_list, mean(ps))
                push!(rt_list, mean(rts))
            end
            @printf(io, "%.4f,%.6f,%.6f\n", dv, mean(p_list), mean(rt_list))
        end
    end
end

function run_reward_learning_trace(out_csv::String)
    lrs = [0.02, 0.10, 0.25]
    n_steps = 80
    seeds = [101, 202, 303]
    open(out_csv, "w") do io
        println(io, "alpha_lr,trial_block,p_choose_high,mean_rpe")
        for lr in lrs
            p_blocks = zeros(n_steps)
            rpe_blocks = zeros(n_steps)
            for s in seeds
                rng = MersenneTwister(s + Int(round(lr * 1000)))
                q_bias = -0.08
                for t_idx in 1:n_steps
                    ph, _ = simulate_value_trial(0.14, q_bias, 0.022, rng)
                    reward = (ph > 0.5) ? (rand(rng) < 0.85 ? 1.0 : 0.0) : (rand(rng) < 0.20 ? 1.0 : 0.0)
                    exp_rew = 0.5 + 0.45 * clamp(q_bias * 5.0, -1.0, 1.0)
                    rpe = reward - exp_rew
                    dir_sign = (ph > 0.5) ? 1.0 : -1.0
                    q_bias = clamp(q_bias + lr * rpe * dir_sign * 0.25, -0.25, 0.25)
                    p_blocks[t_idx] += ph / Float64(length(seeds))
                    rpe_blocks[t_idx] += rpe / Float64(length(seeds))
                end
            end
            for b_idx in 1:8
                lo = (b_idx - 1) * 10 + 1
                hi = b_idx * 10
                @printf(io, "%.4f,%d,%.6f,%.6f\n", lr, b_idx, mean(p_blocks[lo:hi]), mean(rpe_blocks[lo:hi]))
            end
        end
    end
end

function main()
    length(ARGS) < 2 && error("Usage: julia value_based_reward_learning.jl <val_csv> <learn_csv>")
    run_value_curve(ARGS[1])
    run_reward_learning_trace(ARGS[2])
end

main()
