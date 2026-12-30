# How ANCL-1.0 applies to AIOS Silicon

The [AIOS Network Copyleft License with Runtime Exception](../LICENSE) governs this release. It is custom source-available software. The license text controls. This guide explains the intended application. No independent legal review is claimed.

| Use | What the license requires |
| --- | --- |
| Local experiments inside one legal entity | No publication obligation solely for internal use. Section 3 applies. |
| Ship an application containing AIOS code | Preserve notices, the complete license, changes and source access for the covered portions. See Section 4 for the duration and consumer-device requirements. |
| Offer modified AIOS over an API | Give eligible external users access to the matching source, including when requests travel through a gateway. Keep access available for twelve months after retirement. |
| Ship a proprietary model with an embedded runtime | Independent applications and model inputs can keep their terms. Share covered runtime changes, build inputs and usable substitute data as described in Section 6. |
| Use a third-party AI tool independently | Section 3 permits narrowly scoped session processing, temporary caching and minimum legally required security or abuse logging. Check the terms and settings. The provider gets no reuse rights through the submission. |

Section 3 excludes Anthropic and parties acting on its behalf. Developers acting in good faith need not audit the provider’s internal systems. If you learn of excessive processing or receive credible notice, pause submissions through the affected setup pending resolution. This guide does not certify any provider configuration.

## What source should a distributor include?

The [compiler](../experiments/freestanding/compile_guest.py) emits a model schedule, layout and packed data. The [guest](../experiments/freestanding/guest.cpp) combines handwritten code and generated operators. The [x86 build](../experiments/baremetal/native.sh) compiles them together. The [UEFI builder](../experiments/baremetal/image.sh) links boot code and packages a disk image.

Track the source of each component. A model-derived offset may remain private. An AIOS kernel copied into a generated file remains covered. Include actual modifications, templates, interfaces, build options and instructions. The [substitute graph](../scripts/runtime_rebuild.py) illustrates how to exercise covered code without disclosing a private checkpoint. Adapt the fixture to exercise your changes. Passing this example does not establish legal compliance for another deployment.

This release distributes source only. A service operator can expose a version-specific download through a documented endpoint or response header. Retain matching source for each deployed revision and test access for former users. A future release is a poor substitute for the exact version served.

## Design references

[GNU AGPLv3](https://spdx.org/licenses/AGPL-3.0-only.html) informed network reciprocity. The [GCC Runtime Library Exception](https://spdx.org/licenses/GCC-exception-3.1.html) illustrates independent program components. [MITNC 1.0](https://github.com/the-shop/mitnc/blob/v1.1/versions/MITNC-1.0/LICENSE) and [MITNC 1.1](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE) informed the named exclusion and independent tool provisions. ANCL is an independent license with its own rules. Its exclusion conflicts with [Open Source Definition Section 5](https://opensource.org/osd). Use the custom identifier `LicenseRef-ANCL-1.0`. Review [third-party terms](../THIRD_PARTY.md) separately.
