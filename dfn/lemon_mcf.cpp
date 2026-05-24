/*
<%
setup_pybind11(cfg)
cfg["compiler_args"] = [
    "-O3",
    "-std=c++17",
    "-Wno-deprecated-declarations",
    "-Wno-unused-local-typedef",
]
import os
import sys

include_dirs = []
for path in [
    os.environ.get("LEMON_INCLUDE_DIR"),
    os.path.join(os.environ.get("CONDA_PREFIX", ""), "include") if os.environ.get("CONDA_PREFIX") else None,
    os.path.join(sys.prefix, "include"),
]:
    if path and os.path.isdir(path) and path not in include_dirs:
        include_dirs.append(path)

cfg["include_dirs"] += include_dirs
%>
*/
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include <lemon/smart_graph.h>
#include <lemon/network_simplex.h>
#include <lemon/cost_scaling.h>
#include <lemon/preflow.h>
#include <lemon/tolerance.h>
#include <atomic>
#include <chrono>

namespace py = pybind11;
using Graph = lemon::SmartDigraph;
using NetworkSimplexSolver = lemon::NetworkSimplex<Graph, double, double>;
using CostScalingSolver = lemon::CostScaling<Graph, double, double>;

namespace lemon {
    float       Tolerance<float>::def_epsilon       = static_cast<float>(1e-4);
    double      Tolerance<double>::def_epsilon      = 1e-10;
    long double Tolerance<long double>::def_epsilon = 1e-14;
}

struct SolveResult {
    int status;
    double total_cost;
};

struct SolveProfile {
    double arc_update = 0.0;
    double set_supply = 0.0;
    double run = 0.0;
    double extract = 0.0;
    double total = 0.0;
    long long workers = 1;
};

enum class SolverAlgorithm : int {
    NetworkSimplex = 0,
    CostScaling = 1,
};

struct SolverOptions {
    SolverAlgorithm algorithm = SolverAlgorithm::NetworkSimplex;
    int ns_pivot = (int)NetworkSimplexSolver::BLOCK_SEARCH;
    bool reuse_solver = false;
    int cs_method = (int)CostScalingSolver::PARTIAL_AUGMENT;
    int cs_factor = 16;
};

static NetworkSimplexSolver::PivotRule ns_pivot_rule(int code) {
    switch (code) {
        case (int)NetworkSimplexSolver::FIRST_ELIGIBLE:
            return NetworkSimplexSolver::FIRST_ELIGIBLE;
        case (int)NetworkSimplexSolver::BEST_ELIGIBLE:
            return NetworkSimplexSolver::BEST_ELIGIBLE;
        case (int)NetworkSimplexSolver::BLOCK_SEARCH:
            return NetworkSimplexSolver::BLOCK_SEARCH;
        case (int)NetworkSimplexSolver::CANDIDATE_LIST:
            return NetworkSimplexSolver::CANDIDATE_LIST;
        case (int)NetworkSimplexSolver::ALTERING_LIST:
            return NetworkSimplexSolver::ALTERING_LIST;
        default:
            throw std::runtime_error("invalid NetworkSimplex pivot rule");
    }
}

static CostScalingSolver::Method cs_method_rule(int code) {
    switch (code) {
        case (int)CostScalingSolver::PUSH:
            return CostScalingSolver::PUSH;
        case (int)CostScalingSolver::AUGMENT:
            return CostScalingSolver::AUGMENT;
        case (int)CostScalingSolver::PARTIAL_AUGMENT:
            return CostScalingSolver::PARTIAL_AUGMENT;
        default:
            throw std::runtime_error("invalid CostScaling method");
    }
}

static long long choose_worker_count(long long batch) {
    if (batch <= 1) return 1;

    unsigned int hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    long long workers = std::min<long long>((long long)hw, batch);

    if (const char* env = std::getenv("DFN_LEMON_THREADS")) {
        try {
            long long requested = std::stoll(env);
            if (requested > 0) workers = std::min<long long>(requested, batch);
        } catch (...) {
        }
    }
    return std::max<long long>(1, workers);
}

struct SolveWorkspace {
    long long n;
    long long m;
    std::vector<long long> src_idx;
    std::vector<long long> dst_idx;
    Graph g;
    std::vector<Graph::Node> nodes;
    std::vector<Graph::Arc> arcs;
    Graph::ArcMap<double> cap_map;
    Graph::ArcMap<double> cost_map;
    Graph::ArcMap<double> flow_map;
    Graph::NodeMap<double> supply_map;
    Graph::NodeMap<double> pot_map;
    std::unique_ptr<NetworkSimplexSolver> ns_solver;
    std::unique_ptr<CostScalingSolver> cs_solver;

    SolveWorkspace(long long n_, long long m_, const long long* srcp, const long long* dstp)
        : n(n_),
          m(m_),
          src_idx(srcp, srcp + m_),
          dst_idx(dstp, dstp + m_),
          g(),
          nodes(),
          arcs((size_t)m_),
          cap_map(g),
          cost_map(g),
          flow_map(g),
          supply_map(g),
          pot_map(g) {
        if (n <= 0) throw std::runtime_error("n must be > 0");
        nodes.reserve((size_t)n);
        for (long long i = 0; i < n; ++i) nodes.push_back(g.addNode());
        for (long long e = 0; e < m; ++e) {
            if (srcp[e] < 0 || srcp[e] >= n) throw std::runtime_error("src index out of range");
            if (dstp[e] < 0 || dstp[e] >= n) throw std::runtime_error("dst index out of range");
            arcs[(size_t)e] = g.addArc(nodes[(size_t)srcp[e]], nodes[(size_t)dstp[e]]);
        }
    }

    bool matches(long long n_, long long m_, const long long* srcp, const long long* dstp) const {
        if (n_ != n || m_ != m) return false;
        return std::equal(src_idx.begin(), src_idx.end(), srcp) &&
               std::equal(dst_idx.begin(), dst_idx.end(), dstp);
    }

    void set_arc_data(const double* cp, const double* capp, const SolverOptions& options, SolveProfile* profile) {
        using clock = std::chrono::steady_clock;
        using seconds = std::chrono::duration<double>;
        auto t0 = clock::now();
        for (long long e = 0; e < m; ++e) {
            if (capp[e] < 0.0) throw std::runtime_error("capacity must be nonnegative");
            cap_map[arcs[(size_t)e]] = capp[e];
            cost_map[arcs[(size_t)e]] = cp[e];
        }
        if (options.reuse_solver) {
            if (options.algorithm == SolverAlgorithm::NetworkSimplex) {
                if (!ns_solver) ns_solver = std::make_unique<NetworkSimplexSolver>(g);
                ns_solver->upperMap(cap_map).costMap(cost_map);
            } else {
                if (!cs_solver) cs_solver = std::make_unique<CostScalingSolver>(g);
                cs_solver->upperMap(cap_map).costMap(cost_map);
            }
        }
        if (profile != nullptr) profile->arc_update += seconds(clock::now() - t0).count();
    }

    SolveResult solve_row(
        const double* bp,
        double tol,
        const SolverOptions& options,
        double* flowp,
        double* potp,
        double* redp,
        bool* capm,
        SolveProfile* profile
    ) {
        using clock = std::chrono::steady_clock;
        using seconds = std::chrono::duration<double>;

        auto t0 = clock::now();
        for (size_t i = 0; i < nodes.size(); ++i) supply_map[nodes[i]] = bp[i];
        if (profile != nullptr) profile->set_supply += seconds(clock::now() - t0).count();

        double total_cost = 0.0;
        t0 = clock::now();
        int status_code = 0;

        if (options.algorithm == SolverAlgorithm::NetworkSimplex) {
            const auto pivot = ns_pivot_rule(options.ns_pivot);
            if (options.reuse_solver) {
                if (!ns_solver) {
                    ns_solver = std::make_unique<NetworkSimplexSolver>(g);
                    ns_solver->upperMap(cap_map).costMap(cost_map);
                }
                auto run_start = clock::now();
                auto status = ns_solver->supplyMap(supply_map).run(pivot);
                if (profile != nullptr) profile->run += seconds(clock::now() - run_start).count();
                status_code = (int)status;
                if (status == NetworkSimplexSolver::OPTIMAL) {
                    ns_solver->flowMap(flow_map);
                    ns_solver->potentialMap(pot_map);
                    total_cost = ns_solver->totalCost();
                }
            } else {
                NetworkSimplexSolver ns(g);
                auto run_start = clock::now();
                auto status = ns.upperMap(cap_map).costMap(cost_map).supplyMap(supply_map).run(pivot);
                if (profile != nullptr) profile->run += seconds(clock::now() - run_start).count();
                status_code = (int)status;
                if (status == NetworkSimplexSolver::OPTIMAL) {
                    ns.flowMap(flow_map);
                    ns.potentialMap(pot_map);
                    total_cost = ns.totalCost();
                }
            }
        } else {
            const auto method = cs_method_rule(options.cs_method);
            if (options.reuse_solver) {
                if (!cs_solver) {
                    cs_solver = std::make_unique<CostScalingSolver>(g);
                    cs_solver->upperMap(cap_map).costMap(cost_map);
                }
                auto run_start = clock::now();
                auto status = cs_solver->supplyMap(supply_map).run(method, options.cs_factor);
                if (profile != nullptr) profile->run += seconds(clock::now() - run_start).count();
                status_code = (int)status;
                if (status == CostScalingSolver::OPTIMAL) {
                    cs_solver->flowMap(flow_map);
                    cs_solver->potentialMap(pot_map);
                    total_cost = cs_solver->template totalCost<double>();
                }
            } else {
                CostScalingSolver cs(g);
                auto run_start = clock::now();
                auto status = cs.upperMap(cap_map).costMap(cost_map).supplyMap(supply_map).run(method, options.cs_factor);
                if (profile != nullptr) profile->run += seconds(clock::now() - run_start).count();
                status_code = (int)status;
                if (status == CostScalingSolver::OPTIMAL) {
                    cs.flowMap(flow_map);
                    cs.potentialMap(pot_map);
                    total_cost = cs.template totalCost<double>();
                }
            }
        }

        if (status_code == (int)NetworkSimplexSolver::OPTIMAL) {
            for (size_t i = 0; i < nodes.size(); ++i) potp[i] = pot_map[nodes[i]];

            for (size_t e = 0; e < arcs.size(); ++e) {
                auto a = arcs[e];
                const double x = flow_map[a];
                flowp[e] = x;

                const double pi_u = pot_map[g.source(a)];
                const double pi_v = pot_map[g.target(a)];
                const double rc = cost_map[a] + pi_u - pi_v;
                redp[e] = rc;

                const double up = cap_map[a];
                capm[e] = (std::abs(x - up) <= tol);
            }
        } else {
            for (size_t e = 0; e < arcs.size(); ++e) {
                flowp[e] = 0.0;
                redp[e] = 0.0;
                capm[e] = false;
            }
            for (size_t i = 0; i < nodes.size(); ++i) potp[i] = 0.0;
        }
        if (profile != nullptr) profile->extract += seconds(clock::now() - t0).count();

        return {status_code, total_cost};
    }
};

class PersistentWorkerPool {
public:
    static PersistentWorkerPool& instance() {
        static PersistentWorkerPool pool;
        return pool;
    }

    void run(long long workers, const std::function<void(long long)>& task) {
        if (workers <= 0) return;
        ensure_threads((size_t)workers);

        std::unique_lock<std::mutex> lock(mutex_);
        errors_.assign((size_t)workers, nullptr);
        current_task_ = task;
        active_workers_ = workers;
        remaining_workers_ = workers;
        ++generation_;
        cv_.notify_all();
        done_cv_.wait(lock, [this] { return remaining_workers_ == 0; });

        auto errors = errors_;
        current_task_ = {};
        active_workers_ = 0;
        lock.unlock();

        for (const auto& error : errors) {
            if (error) std::rethrow_exception(error);
        }
    }

    SolveWorkspace& workspace_for(long long worker, long long n, long long m, const long long* srcp, const long long* dstp) {
        auto& slot = workspaces_.at((size_t)worker);
        if (!slot || !slot->matches(n, m, srcp, dstp)) {
            slot = std::make_unique<SolveWorkspace>(n, m, srcp, dstp);
        }
        return *slot;
    }

private:
    PersistentWorkerPool() = default;

    ~PersistentWorkerPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            ++generation_;
        }
        cv_.notify_all();
        for (auto& thread : threads_) {
            if (thread.joinable()) thread.join();
        }
    }

    void ensure_threads(size_t count) {
        std::lock_guard<std::mutex> lock(mutex_);
        while (threads_.size() < count) {
            const size_t id = threads_.size();
            workspaces_.push_back(nullptr);
            threads_.emplace_back([this, id] { worker_loop(id); });
        }
    }

    void worker_loop(size_t id) {
        size_t seen_generation = 0;
        for (;;) {
            std::function<void(long long)> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this, &seen_generation] {
                    return stopping_ || generation_ != seen_generation;
                });
                if (stopping_) return;
                seen_generation = generation_;
                if ((long long)id >= active_workers_) continue;
                task = current_task_;
            }

            try {
                task((long long)id);
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (id < errors_.size()) errors_[id] = std::current_exception();
            }

            {
                std::lock_guard<std::mutex> lock(mutex_);
                --remaining_workers_;
                if (remaining_workers_ == 0) done_cv_.notify_one();
            }
        }
    }

    std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> threads_;
    std::vector<std::unique_ptr<SolveWorkspace>> workspaces_;
    std::function<void(long long)> current_task_;
    std::vector<std::exception_ptr> errors_;
    long long active_workers_ = 0;
    long long remaining_workers_ = 0;
    size_t generation_ = 0;
    bool stopping_ = false;
};

static py::dict solve_mcf_impl(
    long long n,
    py::array_t<long long, py::array::c_style | py::array::forcecast> src,
    py::array_t<long long, py::array::c_style | py::array::forcecast> dst,
    py::array_t<double, py::array::c_style | py::array::forcecast> cost,
    py::array_t<double, py::array::c_style | py::array::forcecast> cap,
    py::array_t<double, py::array::c_style | py::array::forcecast> supply,
    double tol,
    bool with_profile,
    const SolverOptions& options
) {
    using clock = std::chrono::steady_clock;
    using seconds = std::chrono::duration<double>;

    if (n <= 0) throw std::runtime_error("n must be > 0");

    auto srcb = src.request();
    auto dstb = dst.request();
    auto cb = cost.request();
    auto capb = cap.request();
    auto bb = supply.request();

    if (srcb.ndim != 1 || dstb.ndim != 1) throw std::runtime_error("src/dst must be 1D arrays");
    if (cb.ndim != 1 || capb.ndim != 1) throw std::runtime_error("cost/cap must be 1D arrays");
    if (bb.ndim != 1 && bb.ndim != 2) throw std::runtime_error("supply must be 1D or 2D array");

    const long long m = (long long)srcb.size;
    if ((long long)dstb.size != m) throw std::runtime_error("src/dst must have the same length m");
    if ((long long)cb.size != m || (long long)capb.size != m) throw std::runtime_error("cost/cap must have length m");

    auto srcp = (const long long*)srcb.ptr;
    auto dstp = (const long long*)dstb.ptr;
    auto cp = (const double*)cb.ptr;
    auto capp = (const double*)capb.ptr;
    auto bp = (const double*)bb.ptr;

    long long batch = 0;
    long long stride = 0;
    if (bb.ndim == 1) {
        if ((long long)bb.size != n) throw std::runtime_error("1D supply must have length n");
        batch = 1;
        stride = n;
    } else {
        if ((long long)bb.shape[1] != n) throw std::runtime_error("2D supply must have shape (batch, n)");
        batch = (long long)bb.shape[0];
        stride = n;
    }

    py::array_t<int> status(batch);
    py::array_t<double> total_cost(batch);
    py::array_t<double> flow({batch, m});
    py::array_t<double> potential({batch, n});
    py::array_t<double> reduced_cost({batch, m});
    py::array_t<bool> at_capacity({batch, m});

    auto statusp = (int*)status.request().ptr;
    auto totalp = (double*)total_cost.request().ptr;
    auto flowp = (double*)flow.request().ptr;
    auto potp = (double*)potential.request().ptr;
    auto redp = (double*)reduced_cost.request().ptr;
    auto capmp = (bool*)at_capacity.request().ptr;

    auto total_start = clock::now();
    SolveProfile profile;

    const long long workers = choose_worker_count(batch);
    profile.workers = workers;

    {
        py::gil_scoped_release release;

        if (workers == 1) {
            SolveWorkspace workspace(n, m, srcp, dstp);
            workspace.set_arc_data(cp, capp, options, with_profile ? &profile : nullptr);
            for (long long b = 0; b < batch; ++b) {
                auto result = workspace.solve_row(
                    bp + b * stride,
                    tol,
                    options,
                    flowp + b * m,
                    potp + b * n,
                    redp + b * m,
                    capmp + b * m,
                    with_profile ? &profile : nullptr
                );
                statusp[b] = result.status;
                totalp[b] = result.total_cost;
            }
        } else {
            std::vector<SolveProfile> thread_profiles((size_t)workers);
            std::atomic<long long> next_row{0};
            PersistentWorkerPool::instance().run(
                workers,
                [srcp, dstp, cp, capp, bp, stride, tol, n, m, batch, statusp, totalp, flowp, potp, redp, capmp, with_profile, &thread_profiles, &next_row, options](long long worker) {
                    SolveWorkspace& workspace = PersistentWorkerPool::instance().workspace_for(worker, n, m, srcp, dstp);
                    SolveProfile* local_profile = with_profile ? &thread_profiles[(size_t)worker] : nullptr;
                    if (local_profile != nullptr) *local_profile = SolveProfile{};
                    workspace.set_arc_data(cp, capp, options, local_profile);

                    while (true) {
                        const long long b = next_row.fetch_add(1, std::memory_order_relaxed);
                        if (b >= batch) break;
                        auto result = workspace.solve_row(
                            bp + b * stride,
                            tol,
                            options,
                            flowp + b * m,
                            potp + b * n,
                            redp + b * m,
                            capmp + b * m,
                            local_profile
                        );
                        statusp[b] = result.status;
                        totalp[b] = result.total_cost;
                    }
                }
            );
            if (with_profile) {
                for (const auto& local : thread_profiles) {
                    profile.arc_update += local.arc_update;
                    profile.set_supply += local.set_supply;
                    profile.run += local.run;
                    profile.extract += local.extract;
                }
            }
        }
    }

    profile.total = seconds(clock::now() - total_start).count();

    py::dict out;
    out["status"] = status;
    out["total_cost"] = total_cost;
    out["flow"] = flow;
    out["potential"] = potential;
    out["reduced_cost"] = reduced_cost;
    out["at_capacity"] = at_capacity;

    if (!with_profile) return out;

    py::dict prof;
    prof["arc_update"] = profile.arc_update;
    prof["set_supply"] = profile.set_supply;
    prof["run"] = profile.run;
    prof["extract"] = profile.extract;
    prof["total"] = profile.total;
    prof["batch"] = batch;
    prof["workers"] = profile.workers;

    py::dict ret;
    ret["result"] = out;
    ret["profile"] = prof;
    return ret;
}

py::dict solve_mcf(
    long long n,
    py::array_t<long long, py::array::c_style | py::array::forcecast> src,
    py::array_t<long long, py::array::c_style | py::array::forcecast> dst,
    py::array_t<double, py::array::c_style | py::array::forcecast> cost,
    py::array_t<double, py::array::c_style | py::array::forcecast> cap,
    py::array_t<double, py::array::c_style | py::array::forcecast> supply,
    double tol
) {
    return solve_mcf_impl(n, src, dst, cost, cap, supply, tol, false, SolverOptions{});
}

py::dict max_flow(
    long long n,
    py::array_t<long long, py::array::c_style | py::array::forcecast> src,
    py::array_t<long long, py::array::c_style | py::array::forcecast> dst,
    py::array_t<double, py::array::c_style | py::array::forcecast> cap,
    long long s,
    long long t
) {
    if (n <= 0) throw std::runtime_error("n must be > 0");
    if (s < 0 || s >= n) throw std::runtime_error("source s out of range");
    if (t < 0 || t >= n) throw std::runtime_error("sink t out of range");
    if (s == t) throw std::runtime_error("source and sink must be different");

    auto srcb = src.request(), dstb = dst.request(), capb = cap.request();
    if (srcb.ndim != 1 || dstb.ndim != 1 || capb.ndim != 1)
        throw std::runtime_error("src/dst/cap must be 1D arrays");

    const long long m = (long long)srcb.size;
    if ((long long)dstb.size != m || (long long)capb.size != m)
        throw std::runtime_error("src/dst/cap must have the same length m");

    auto srcp = (long long*)srcb.ptr;
    auto dstp = (long long*)dstb.ptr;
    auto capp = (double*)capb.ptr;

    Graph g;
    std::vector<Graph::Node> nodes(n);
    for (long long i = 0; i < n; ++i) nodes[i] = g.addNode();

    std::vector<Graph::Arc> arcs(m);
    for (long long e = 0; e < m; ++e) {
        if (srcp[e] < 0 || srcp[e] >= n) throw std::runtime_error("src index out of range");
        if (dstp[e] < 0 || dstp[e] >= n) throw std::runtime_error("dst index out of range");
        if (capp[e] < 0.0) throw std::runtime_error("capacity must be nonnegative");
        arcs[e] = g.addArc(nodes[srcp[e]], nodes[dstp[e]]);
    }

    Graph::ArcMap<double> capMap(g);
    for (long long e = 0; e < m; ++e) capMap[arcs[e]] = capp[e];

    lemon::Preflow<Graph, Graph::ArcMap<double>> pf(g, capMap, nodes[s], nodes[t]);
    pf.run();

    py::array_t<double> flow(m);
    auto flowp = (double*)flow.request().ptr;
    for (long long e = 0; e < m; ++e) flowp[e] = pf.flow(arcs[e]);

    py::dict out;
    out["value"] = (double)pf.flowValue();
    out["flow"] = flow;
    return out;
}

PYBIND11_MODULE(lemon_mcf, m) {
    m.def("solve_mcf", &solve_mcf,
          py::arg("n"), py::arg("src"), py::arg("dst"),
          py::arg("cost"), py::arg("cap"), py::arg("supply"),
          py::arg("tol") = 1e-9);

    m.def("max_flow", &max_flow,
          py::arg("n"), py::arg("src"), py::arg("dst"), py::arg("cap"),
          py::arg("s"), py::arg("t"));
}
