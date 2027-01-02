"""Compatibility entry for the native LIBERO seed audit."""
from cap_harness.libero.audit import main


if __name__ == "__main__":
    raise SystemExit(main())
