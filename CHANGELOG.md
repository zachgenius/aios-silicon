# Changelog

## 0.13.0

- Package a decoder, weights and tokenizer in one read-only q35 UEFI disk with `--machine`.
- Process supported UTF-8 prompts in the guest with `--guest-text`. Existing raw token ID sessions remain available.
- Compile a bounded weighted-sum verifier with `--search-plan` and submit a target with `--goal`.
- Validate the CLI version when building source archives.

See the [machine image guide](docs/MACHINE_IMAGE.md) for requirements and examples. Physical boot remains unverified.
