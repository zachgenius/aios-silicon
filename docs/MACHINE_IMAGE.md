# Single-drive q35 machines

A single disk can serve generation requests and optionally solve bounded weighted sums. Use trusted inputs and regular files only. This experiment assumes q35, OVMF, legacy VirtIO PCI at slot 7, a virtual APIC and COM1. It has no physical installation procedure.

## Build and boot

Use the [Linux build dependencies](RELEASE.md#x86-64-ubuntu-2404) and an AVX-512F KVM host for this example. Set MODEL and DEFINITION to the [SmolLM2-360M checkpoint and matching modeling_llama.py](../README.md#compile-a-local-checkpoint). The definition is read statically. Start with unused output paths.

```sh
mkdir -p build
python3 -B aios capture "$MODEL" --definition "$DEFINITION" --capacity 512 -o build/s.json
python3 -B aios compile "$MODEL" --graph build/s.json --target q35-zmm \
  --parallel --prefill-tile 32 --machine --guest-text \
  --search-plan experiments/baremetal/digit_symbols.json -o build/service.img
python3 -BS aios inspect build/service.img
printf '%s\n' 'The capital of Italy is' \
  | python3 -BS aios session build/service.img --accel kvm --cores 4 --tokens 3
printf '%s\n' 'Choose three digits from 0, 1, 2.' \
  | python3 -BS aios session build/service.img --accel kvm --cores 4 --goal 14
printf '%s\n' '[21197,1296,18638]' '{"ids":[21197,1296,18638],"goal":14}' \
  | python3 -BS aios session build/service.img --accel kvm --cores 4 --raw-ids --tokens 3
```

Omit `--search-plan` for generation alone. The single file is sufficient model storage. It contains the weights, so keep redistribution rights in mind. The host validates the image, starts QEMU and transfers one frame per request. With `--guest-text`, the guest processes text. Omitting that flag keeps host tokenization for text sessions. Raw mode bypasses tokenization. The guest owns token feedback, EOS, branch selection and writable state. It permits 32 frames per boot and at most 64 output tokens per generation. A blank line ends the session. Ctrl-C during a running request signals cancellation. Send one frame at a time.

## AIOSIMG1

The raw GPT disk uses 512-byte sectors. A 64 MiB EFI system partition starts at 1 MiB. The immutable weight partition begins at 65 MiB. The tokenizer starts at the next MiB boundary after the weights. At offset 64 KiB a little-endian header contains eight magic bytes, a 32-bit JSON length and a 32-byte SHA-256 digest followed by the JSON. The digest covers the entire file except the digest field. The [reader and builder](../experiments/baremetal/machine_image.py) check the target, extents, arena geometry, hashes and optional plan. This unsigned format detects damage and requires a trusted source.

Firmware loads the compiled service. After firmware exit the guest reads the compiled sector range into private memory and checks capacity, read-only status, CRC32 and padding. The host manifest check and guest weight check have different coverage. A virtual reboot discards request state.

## Guest text

The compiler embeds a read-only byte alphabet, merge ranks, token bytes, special tokens and Unicode class table in the EFI payload. After firmware exit the guest performs splitting, BPE, generation or bounded search, and byte decoding. The Python client starts QEMU, frames requests and displays responses. Both text commands above run with Python site packages disabled. The reference tests use the separate `tokenizers` library on the host.

The accepted tokenizer uses individual digits followed by ByteLevel with regex splitting, no prefix insertion, normalizer, postprocessor, padding or truncation, and a ByteLevel decoder. Use only the tested subset. Compilation rejects incompatible settings. Unknown Unicode classes and missing byte symbols reject a request. The host Unicode database version is in the manifest. Each text request carries 1–64 UTF-8 **bytes**. Generation still uses the model context limit and the 64-token output cap. Use raw IDs for longer contexts. A decoded token can occupy 1–256 bytes. The CLI renders incomplete output sequences with replacement characters.

On COM1, bit 31 of the first decimal field marks a byte count. The next fields are the generation limit and EOS ID, followed by the unsigned byte values. A zero limit selects search and replaces EOS with the goal. A successful generation or verified search appends an `AIOS TEXT` line containing hexadecimal output bytes. Refusals, cancellation and unsuccessful search return no text. A request with bit 31 clear keeps the old ID protocol.

Use `symbols` for one-character choices in printable ASCII from ! through ~. The compiler resolves them against the verified vocabulary and writes numeric IDs into the plan. Each symbol must name one byte token. An explicit `tokens` plan remains available for numeric callers. The two fields are mutually exclusive. The same three digits use IDs 32–34 in SmolLM2 and 34–36 in Granite. Do not transplant raw prompts or numeric plans between vocabularies.

## Bounded search

The plan maps 2–8 distinct vocabulary IDs to byte values and supplies 2–6 positive byte coefficients. A raw search request supplies a nonempty prefix and a 32-bit unsigned goal. The guest orders candidates by next-token score, breaking ties in plan order. Each expanded prefix gets a clean model replay. Only a full path is tested against the compiled weighted sum. Failed edges roll back. The goal goes to the verifier. The model only sees the prefix and earlier choices.

The response counts visited edges, model evaluations and rollbacks. Only `verified` returns IDs. The host also checks the witness. `unsat` means complete exhaustion, `limit` means the compiled node budget interrupted the search, and `cancelled` means an interrupted request. The node cap is at most 64. A prefix of length N needs N + depth − 1 context slots.

## Validate the installation

Run the following without a model download on x86-64 Linux with the VM build dependencies installed.

```sh
python3 -B scripts/test_machine.py
python3 -B scripts/test_guest_fixture.py
python3 -B scripts/test_search.py
```

The tests exercise a synthetic decoder, malformed requests, restart, image corruption and search limits. For Granite 3.3 2B Base use its own definition, graph and tokenizer with `--target q35-8g-zmm`. The raw ID example above is specific to SmolLM2.
