# Release PG packages

**Maintained by PG.** Each GitHub Release includes a Python wheel, a source distribution, and a SHA-256 manifest. GitHub also provides repository-wide source archives from the tagged commit.

## Install a published package

Download the wheel and run `python -m pip install ./pg_llava_runtime-0.1.0-py3-none-any.whl`. Run `pg-llava --version` to check the installation. To verify all three attached files, download them into one directory and run `sha256sum --check --strict SHA256SUMS`. For the wheel alone, run `sha256sum pg_llava_runtime-0.1.0-py3-none-any.whl` and compare the result with the wheel entry in `SHA256SUMS`.

The runtime wheel installs the standalone LLaVA inference CLI. Use the full source checkout for document extraction, evaluation and acceptance workflows. See the [Ascend runtime guide](ASCEND_RUNTIME.md) for model and device dependencies.

## Build a candidate

Run from the repository root using Python 3.11.

```bash
python -m pip install build==1.2.2.post1
python -m build --outdir dist ascend
python scripts/verify-pg-release.py dist pg-llava-runtime 0.1.0
(cd dist && sha256sum -- *.whl *.tar.gz > SHA256SUMS)
```

Keep each version's build outputs in a clean directory. The package index is used for build tools and declared runtime dependencies. Model weights and accelerator runtimes are supplied separately.

## Publish a GitHub Release

1. Update the PG version in `ascend/pyproject.toml` and add `docs/releases/vVERSION.md`. Push the reviewed change to `main` and confirm that **PG multimodal CPU verification** passed on that commit.
2. In GitHub Actions, select **Publish PG release** on `main` and enter the version without the `v`. Leave **Publish a GitHub Release after validation** unchecked to build and validate the artifacts only. Enable it to also publish the checked artifacts.
3. Check the published tag and download the attached files. The publishing job rechecks their checksums and verifies that the tag points to the commit used for the build.

A CPU CI pass enables software packaging. Record accelerator model, CANN and framework versions, and results in a separate hardware qualification run.
