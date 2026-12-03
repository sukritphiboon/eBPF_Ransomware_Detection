import importlib
for m in ("torch", "pyarrow", "pandas", "numpy"):
    try:
        mod = importlib.import_module(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "MISSING", repr(e))
