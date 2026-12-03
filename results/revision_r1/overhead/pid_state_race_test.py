import importlib.util, sys, threading, time, random
def load(path):
    spec = importlib.util.spec_from_file_location("m_" + path.replace(".", "_"), path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def run(path, seconds=20):
    m = load(path)
    mgr = m.PIDStateManager()
    for pid in range(1_000_000, 1_004_000):          # fake PIDs: /proc/<pid>/stat does not exist
        mgr.get_or_create(pid, "x", 0.0)
    stop = threading.Event()
    def worker():                                    # plays the inference worker thread
        pid = 2_000_000
        while not stop.is_set():
            pid += 1
            mgr.get_or_create(pid, "w", 0.0)
            if pid % 50 == 0: time.sleep(0)
    t = threading.Thread(target=worker, daemon=True); t.start()
    errors = calls = 0
    end = time.time() + seconds
    while time.time() < end:
        mgr._last_cleanup = 0.0                      # force the cleanup to run
        try:
            mgr.cleanup_stale(time.monotonic()); calls += 1
        except RuntimeError as e:
            errors += 1; last = str(e)
        for pid in range(1_000_000, 1_000_300):      # keep the dict populated
            mgr.get_or_create(pid, "x", 0.0)
    stop.set(); t.join()
    return calls, errors, (last if errors else "")
for p in ("pid_state_orig.py", "pid_state_fixed.py"):
    c, e, msg = run(p, 20)
    print(f"{p:20s} cleanup calls ok={c:5d}  RuntimeError={e:5d} {msg}")
