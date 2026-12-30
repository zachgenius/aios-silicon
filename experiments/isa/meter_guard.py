"""Abort only the selected benchmark group if the host becomes overloaded."""
import os
import signal
import sys
import subprocess


def supervise(command, limit, sample, period=1):
    load = sample()
    print("one minute load", round(load, 2), "abort threshold", limit, flush=True)
    if load >= limit:
        raise RuntimeError("high host load before timing")
    # A dedicated session keeps the terminal, other projects and trace writer
    # outside the process group. Reap the child even on an interrupted run.
    child = subprocess.Popen(command, start_new_session=True)
    peak = load
    try:
        while True:
            try:
                rc = child.wait(timeout=period)
                break
            except subprocess.TimeoutExpired:
                peak = max(peak, sample())
                if peak >= limit:
                    raise RuntimeError(f"high host load during timing {peak:.2f}")
        print("peak sampled one minute load", round(peak, 2), flush=True)
        return rc
    finally:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            child.wait()


def test():
    # Synthetic readings only. The long sleep should be interrupted immediately.
    for readings in ([16], [1, 17]):
        try:
            supervise([sys.executable, "-c", "import time; time.sleep(20)"],
                      16, iter(readings).__next__, .05)
        except RuntimeError as error:
            assert "high host load" in str(error)
        else:
            raise AssertionError("missing overload rejection")
    assert supervise([sys.executable, "-c", "pass"], 16, lambda: 1) == 0
    assert supervise([sys.executable, "-c", "raise SystemExit(7)"], 16, lambda: 1) == 7
    print("PASS overload at entry and mid-run, clean exit and failure propagation")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        test()
    else:
        stage, = sys.argv[1:]
        if stage in ("lookup_bind","lookup_spaced"):
            args = ["experiments/isa/lookup_panel.py",stage.removeprefix("lookup_")]
        elif stage in ("compact_build","compact_time","compact_spaced"):
            args = ["experiments/isa/compact.py",stage]
        elif stage in ("context_check","context_depth","context_whole","prefix_build","prefix_time","prefix_mixed"):
            args = ["experiments/isa/context.py",stage]
        elif stage in ("branch_check","branch_time"):
            args = ["experiments/isa/branch.py",stage]
        elif stage in ("branch_verify","branch_memory"):
            args = ["experiments/isa/speculate.py",stage]
        elif stage in ("sketch_quality","sketch_time","precision_panel","precision_check",
                       "precision_quality","precision_time"):
            args = ["experiments/isa/summary.py",stage]
        elif stage in ("operand_build","operand_time","shape_build","shape_time"):
            args = ["experiments/isa/operands.py",stage]
        elif stage in ("dense_check",):
            args = ["experiments/isa/dense.py",stage]
        elif stage in ("dense_repeat",):
            args = ["experiments/isa/dense_repeat.py",stage]
        elif stage in ("matrix_contract","matrix_forward","matrix_bf16"):
            args = ["experiments/graph/test_dense.py",stage]
        elif stage in ("matrix_time","matrix_bias","matrix_tiles"):
            args = ["experiments/graph/dense_bench.py",stage]
        elif stage == "matrix_confirm":
            args = ["experiments/graph/confirm_dense.py"]
        elif stage in ("cached_check","cached_time"):
            args = ["experiments/graph/test_cached_window.py",stage]
        elif stage in ("cached_chain","chain_time"):
            args = ["experiments/graph/chain_window.py",stage]
        elif stage in ("binding_plan","binding_build","binding_check","binding_time"):
            args = ["experiments/graph/test_binding.py",stage]
        elif stage in ("binding_tile","binding_width"):
            args = ["experiments/graph/test_bound_tile.py",stage]
        elif stage=="matched_time":
            args=["experiments/graph/wide_time.py","matched"]
        elif stage in ("layer_stock","layer_replay","continuation","continuation_group","replay_cost","wide_build","wide_check","wide_time","wide_switch"):
            args = ["experiments/graph/"+stage+".py"]
        elif stage in ("pair_screen","pair_time"):
            args = ["experiments/graph/pair_time.py",stage]
        elif stage in ("launch_audit","launch_check","launch_time","mixed_check","mixed_time","mixed_smoke"):
            args = ["experiments/graph/test_launch.py",stage]
        elif stage == "cached_link":
            args = ["experiments/graph/cached_window.py",stage]
        elif stage == "cached_replay":
            args = ["experiments/graph/test_cached.py"]
        elif stage == "lookup_panel":
            args = ["experiments/isa/lookup_panel.py"]
        elif stage in ("lookup_build","lookup_check","lookup_time"):
            args = ["experiments/isa/lookup.py", stage]
        elif stage == "meter_repeat":
            args = ["experiments/isa/in_request_repeat.py"]
        elif stage in ("meter_bands", "meter_screen"):
            args = ["experiments/isa/in_request.py", stage]
        else:
            raise ValueError(stage)
        sys.exit(supervise([sys.executable, "-B", "-u", *args], os.cpu_count() or 16,
                           lambda: os.getloadavg()[0]))
