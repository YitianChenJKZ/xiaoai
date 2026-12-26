import sys

# Checked before anything else is imported: without the package's metadata
# (`pip install -r deploy/requirements.txt` and `python -m xiaobrain`) nothing
# else stops an older Python, and it would fail with an obscure import error.
if sys.version_info < (3, 12):
    sys.exit(
        "xiaobrain needs Python 3.12 or newer; this is Python "
        f"{sys.version_info[0]}.{sys.version_info[1]}."
    )

from xiaobrain.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
