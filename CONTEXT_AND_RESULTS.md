# Context and Results

## Overview

This repository ([shikhar-gangwar/pgvector-python](https://github.com/shikhar-gangwar/pgvector-python)) is an attributed MIT-licensed fork of [pgvector/pgvector-python](https://github.com/pgvector/pgvector-python) by Andrew Kane. It preserves all upstream functionality, copyright notices, and MIT license terms while adding SQLAlchemy `BIT` literal-bind compilation support, `pgvector.Bit` value normalization, documentation, and verified local Windows + Docker execution results.

## Problem Context and Implemented Fix

### Root Cause
In `pgvector/sqlalchemy/bit.py`, `VECTOR`, `HALFVEC`, and `SPARSEVEC` implemented `literal_processor` for SQLAlchemy, whereas `BIT` inherited the default from SQLAlchemy's `PGBit` (which returns `None`). Compiling queries with `compile_kwargs={'literal_binds': True}` (for example, `hamming_distance` or `jaccard_distance` expressions on a `BIT` column) failed with:

```text
sqlalchemy.exc.CompileError: No literal value renderer is available for literal value "'101'" with datatype BIT
```

Additionally, passing a `pgvector.Bit` instance directly into SQLAlchemy `BIT` bind/literal paths required explicit conversion to bit-string text.

### Code Changes (`pgvector/sqlalchemy/bit.py` & `tests/test_sqlalchemy.py`)
- **`pgvector/sqlalchemy/bit.py`**:
  - Added `_string = String()` and implemented `BIT.literal_processor(self, dialect: Dialect)` using `self._string._cached_literal_processor(dialect)` while converting `pgvector.Bit` instances via `.to_text()`.
  - Updated `BIT.process_bind_param` so `pgvector.Bit` instances are converted via `.to_text()` before `asyncpg.BitString` conversion or return.
- **`tests/test_sqlalchemy.py`**:
  - Added regression assertions inside `TestSqlalchemy.test_literal_binds` verifying `compile_kwargs={'literal_binds': True}` for:
    - `Item.binary_embedding.hamming_distance('101')`
    - `Item.binary_embedding.hamming_distance(Bit('101'))`
    - `Item.binary_embedding.jaccard_distance('101')`

## Local Environment and Step-by-Step Execution (Windows + Docker)

### Environment Verified
- **OS / Shell**: Windows (PowerShell)
- **Python**: `3.14.3` inside `pgvector-python\.venv`
- **Package / Dependencies**: Editable install of `pgvector-0.5.1` with `dev`, `numpy`, and `scipy` dependency groups from `pyproject.toml`
- **Database**: Docker container `pgvector/pgvector:pg17` exposed on `localhost:5432`

### Step-by-Step Setup & Run Commands

1. **Start PostgreSQL with `pgvector` in Docker**
   ```powershell
   docker run -d --name pgvector-test `
     -e POSTGRES_USER=bit `
     -e POSTGRES_DB=pgvector_python_test `
     -e POSTGRES_HOST_AUTH_METHOD=trust `
     -p 5432:5432 `
     pgvector/pgvector:pg17
   docker exec -it pgvector-test createdb -U bit pgvector_example
   ```

2. **Create and populate the virtual environment (from `pgvector-python`)**
   ```powershell
   cd "pgvector-python"
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -e . --group dev --group numpy --group scipy
   ```

3. **Run offline unit tests (no database required)**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/test_bit.py tests/test_half_vector.py tests/test_sparse_vector.py tests/test_vector.py
   ```

4. **Run the full 581-test suite on Windows**
   On Windows, Python's default `asyncio.ProactorEventLoop` is rejected by `psycopg` async connections (`psycopg.InterfaceError`). Running `pytest` with `WindowsSelectorEventLoopPolicy` enables all sync and async tests across all drivers and ORMs:
   ```powershell
   $env:PGHOST = "localhost"
   $env:PGUSER = "bit"
   .\.venv\Scripts\python.exe -c "import asyncio, sys, pytest; asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy()); sys.exit(pytest.main())"
   ```

5. **Run the bulk loading example (`examples/loading/example.py`)**
   ```powershell
   $env:PGHOST = "localhost"
   $env:PGUSER = "bit"
   .\.venv\Scripts\python.exe examples\loading\example.py
   ```

## Observed Test and Run Results

| Check | Command / Mode | Result | Notes |
| --- | --- | --- | --- |
| Offline unit tests | `pytest tests/test_bit.py tests/test_half_vector.py tests/test_sparse_vector.py tests/test_vector.py` | **122 passed** (`1.25s`) | Pure Python, NumPy, and SciPy vector/bit tests |
| Offline SQLAlchemy `BIT` compilation | `Item.binary_embedding.hamming_distance('101' / Bit('101'))` & `jaccard_distance('101')` with `literal_binds=True` | **Passed** | Compiled cleanly to `<~> '101'` and `<%%> '101'` |
| Full suite (default Windows event loop) | `.\.venv\Scripts\python.exe -m pytest` | **568 passed, 13 failed** (`67.54s`) | All 13 failures were `psycopg` async tests due to Windows default `ProactorEventLoop` |
| Full suite (`WindowsSelectorEventLoopPolicy`) | `pytest.main()` with `WindowsSelectorEventLoopPolicy` | **581 passed** (`25.43s`) | All 12 test modules passed (`asyncpg`, `bit`, `django`, `half_vector`, `peewee`, `pg8000`, `psycopg`, `psycopg2`, `sparse_vector`, `sqlalchemy`, `sqlmodel`, `vector`) |
| Bulk loading example | `.\.venv\Scripts\python.exe examples\loading\example.py` | **Success** | Loaded `1000000` 128-dimensional vector rows via binary `COPY` into `pgvector_example` |
