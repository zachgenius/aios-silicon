# Security and trust boundaries

Use local trusted inputs, disposable VMs and isolated build environments. Never write a test disk image to a physical drive. The Proxmox controller is specific to a dedicated test VM and changes firmware and boot configuration. Neither the demo nor the rebuild guide needs it.

- Compare downloaded checksums with the published release. A checksum verifies content against the digest you trust. These assets have no independent signing key.
- Treat generated C++, scripts, serialized models, device profiles and firmware as executable inputs. Do not run unknown packages. VM checks and the sampled disk check do not authenticate a guest or weight disk.
- Review optional dependencies independently before installing them.
- Keep private interfaces and device experiments separate from production. Never attach private prompts, credentials, weights or raw host traces to an issue.
- Report a suspected security problem privately through GitHub private vulnerability reporting if available. Otherwise request a private contact through the maintainer’s GitHub profile. Avoid posting technical details publicly until coordinated.
