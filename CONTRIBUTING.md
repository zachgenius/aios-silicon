# Contributing

Start with a small reproducible case. Include the target hardware or emulator, input, exact command, expected result and observed result. Check [the license](LICENSE) before submitting original work. Identify upstream material and its terms separately. Submit only changes you have authority to license. Contributions intended for inclusion must be offered under [ANCL-1.0](LICENSE), including its runtime exception and patent terms. Keep the provenance of third-party components explicit.

## Run the checks

With Python 3.11+ and NumPy installed, run the local tests from the repository root. These use a temporary Unix socket. They do not require a model, SSH access or a hypervisor.

```sh
python3 -B -m unittest discover -s experiments/baremetal -p 'test_*.py'
```

Run `scripts/demo.sh` for the packed CPU demo and `experiments/tiny/run.sh` for the reference export. On macOS, `VM_STAGE=release-smoke scripts/trace.sh` records the packed demo, local tests and two freestanding runtime rebuilds under `build/traces/`. Set `TEST_PYTHON` to a Python executable with NumPy if needed.

On x86-64 Ubuntu with the [CI dependencies](.github/workflows/checks.yml), the following emulates a UEFI boot with no weights or host disks. Use a fresh output directory each time.

```sh
mkdir -p build
QEMU_TEST=1 experiments/baremetal/image.sh --probe build/probe
python3 -B experiments/baremetal/boot_test.py build/probe --probe --cpu qemu64
```

## Public contributions

Keep public changes focused on source, self-contained tests, user guides and licensing. Keep research plans, notebooks, reports, measurements and traces in a separate private repository. Never commit checkpoints, credentials, personal paths or generated VM images.

Run `python3 -BS scripts/test_public_tree.py` before publishing. It checks the staged files, approved documentation and test data against the release policy. New public guides or data files require an explicit entry in `scripts/release.py`. Review the content of each diff as well. Keep private device interfaces opt-in and boot guests only in disposable VMs.
