CXX := xcrun clang++
FLAGS := -std=c++20 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation
.PHONY: probe archive projection
probe: build/probe
	./build/probe

build/probe: experiments/metal/probe.mm
	mkdir -p build
	$(CXX) $(FLAGS) $< -o $@

TOKEN ?= 42
projection: build/project
	@test -n "$(MODEL)" || { echo 'Set MODEL to a trusted Qwen4 Q8_0 projection GGUF'; exit 2; }
	@python3 experiments/projection/run.py "$(MODEL)" --token $(TOKEN)

build/project: experiments/projection/project.mm
	mkdir -p build
	$(CXX) $(FLAGS) -mcpu=native $< -o $@

archive: build/archive
	./build/archive
	file build/projection.archive
	cd build && python3 ../experiments/archive/inspect_archive.py

build/archive: experiments/archive/archive.m
	mkdir -p build
	xcrun clang -fobjc-arc -framework Metal -framework Foundation $< -o $@

.PHONY: decode
decode: build/decode
	experiments/tiny/fetch.sh
	./build/decode

build/decode: experiments/decode/check.mm $(wildcard experiments/decode/*.hpp experiments/tiny/*.hpp)
	mkdir -p build
	$(CXX) $(FLAGS) -mmacosx-version-min=26.0 $< -o $@

.PHONY: intervals
intervals: build/decode
	experiments/tiny/fetch.sh
	./build/decode --benchmark

.PHONY: image
image: build/decode build/archive
	experiments/pack/image.sh

.PHONY: branches
branches: build/decode
	experiments/tiny/fetch.sh
	./build/decode --branches

.PHONY: verification
verification: build/decode
	experiments/tiny/fetch.sh
	./build/decode --verification-tests

.PHONY: search
search: build/decode
	experiments/tiny/fetch.sh
	./build/decode --search-tests

.PHONY: hybrid
hybrid: build/decode
	experiments/tiny/fetch.sh
	./build/decode --hybrid-tests

.PHONY: qwen qwen-test
qwen:
	experiments/qwen/fetch.sh
	python3 experiments/qwen/compile.py
	cp models/qwen3/tokenizer.json models/qwen3/LICENSE build/qwen/
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen experiments/qwen/main.mm -o build/qwen/qwen
	./build/qwen/qwen --export
	python3 experiments/pack/library.py build/qwen/qwen.archive

qwen-test: qwen
	python3 experiments/qwen/test_image.py
	./build/qwen/qwen --test
	otool -L build/qwen/qwen

.PHONY: qwen-observe
qwen-observe: qwen
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen experiments/qwen/observe.mm -framework IOKit -lIOReport -o build/qwen/observe
	./build/qwen/observe

.PHONY: qwen-profile
qwen-profile: qwen
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen experiments/qwen/profile.mm -o build/qwen/profile
	./build/qwen/profile

.PHONY: qwen-quant-compile
build/qwen-pack.dylib: experiments/qwen/pack.cpp
	mkdir -p build
	$(CXX) -std=c++20 -O3 -Wall -Wextra -dynamiclib $< -o $@

qwen-quant-compile: build/qwen-pack.dylib
	experiments/qwen/fetch.sh
	python3 experiments/qwen/compile.py --bits 8
	python3 experiments/qwen/compile.py --bits 4
	python3 experiments/qwen/test_pack.py

# Build each standalone archive with the exact matching layout and Metal symbols.
.PHONY: qwen-quant qwen-quant-native qwen-quant-check
qwen-quant: qwen-quant-compile
	$(MAKE) qwen-quant-native

qwen-quant-native:
	set -e; for b in 8 4; do \
	    dir=build/qwen-q$$b; \
	    cp models/qwen3/tokenizer.json models/qwen3/LICENSE $$dir/; \
	    $(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -I$$dir experiments/qwen/quantized.mm -o $$dir/qwen; \
	    ./$$dir/qwen --export; \
	    python3 experiments/pack/library.py $$dir/qwen.archive; \
	done

qwen-quant-check: qwen-quant-native
	./build/qwen-q8/qwen --check
	./build/qwen-q4/qwen --check

.PHONY: qwen-quant-artifacts
qwen-quant-artifacts: qwen
	python3 experiments/qwen/test_quant_image.py
	otool -L build/qwen-q8/qwen
	otool -L build/qwen-q4/qwen

# E30 fidelity only. Use the two pinned E29 control images.
.PHONY: qwen-mix-screen
qwen-mix-screen:
	@test -f build/qwen-q4/weights.q4 && test -f build/qwen-q8/weights.q8 && test -f build/qwen-q4/layout.h || $(MAKE) qwen-quant-compile
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen-q4 experiments/qwen/mixed_study.mm -o build/mixed-study
	nice -n 10 ./build/mixed-study

.PHONY: qwen-mix-compile qwen-mix-held
qwen-mix-compile: build/qwen-pack.dylib
	experiments/qwen/fetch.sh
	nice -n 10 python3 experiments/qwen/compile.py --mix 6

qwen-mix-held: qwen-mix-compile
	@test -f build/qwen-q4/manifest.json && test -f build/qwen-q8/manifest.json && test -f build/qwen-q4/weights.q4 && test -f build/qwen-q8/weights.q8 || $(MAKE) qwen-quant-compile
	nice -n 10 python3 experiments/qwen/test_mixed.py
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen-mixed experiments/qwen/mixed_study.mm -o build/mixed-held
	nice -n 10 ./build/mixed-held

.PHONY: qwen-mix qwen-mix-native qwen-mix-check
qwen-mix: qwen-mix-compile
	$(MAKE) qwen-mix-native

qwen-mix-native:
	cp models/qwen3/tokenizer.json models/qwen3/LICENSE build/qwen-mixed/
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen-mixed experiments/qwen/quantized.mm -o build/qwen-mixed/qwen
	./build/qwen-mixed/qwen --export
	python3 experiments/pack/library.py build/qwen-mixed/qwen.archive

# Run after qwen-mix-held. Use a Q4-only archive as a negative control.
qwen-mix-check: qwen-mix-native
	@test -f build/qwen-q4/qwen.archive && test -f build/qwen-q4/qwen.metallib || $(MAKE) qwen-quant-native
	nice -n 10 ./build/qwen-mixed/qwen --check
	nice -n 10 python3 experiments/qwen/test_quant_image.py --mixed
	otool -L build/qwen-mixed/qwen

.PHONY: qwen-mix-controls
qwen-mix-controls:
	nice -n 10 $(MAKE) qwen-quant
	nice -n 10 $(MAKE) qwen
	nice -n 10 python3 experiments/qwen/test_mixed.py --controls

# E31. Keep all calibration and quality work separate from timing targets.
.PHONY: qwen-layer-fit
qwen-layer-fit:
	@test -f build/qwen-q4/weights.q4 && test -f build/qwen-q8/weights.q8 && test -f build/qwen-q4/layout.h || $(MAKE) qwen-quant-compile
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen-q4 experiments/qwen/layer_fit.mm -o build/layer-fit
	nice -n 10 ./build/layer-fit > build/layer-cost.csv
	cat build/layer-cost.csv
	python3 experiments/qwen/allocate.py build/layer-cost.csv

.PHONY: qwen-layer-compile qwen-layer-verify
qwen-layer-compile: build/qwen-pack.dylib
	experiments/qwen/fetch.sh
	nice -n 10 python3 experiments/qwen/compile.py --layers experiments/qwen/layers.json

qwen-layer-verify: qwen-layer-compile
	@test -f build/qwen-q4/weights.q4 && test -f build/qwen-q8/weights.q8 && test -f build/qwen-q4/manifest.json && test -f build/qwen-q8/manifest.json || $(MAKE) qwen-quant-compile
	nice -n 10 python3 experiments/qwen/test_layers.py

.PHONY: qwen-layer-held
qwen-layer-held:
	@test -f build/qwen-mixed/weights.mix || $(MAKE) qwen-mix-compile
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen-layers experiments/qwen/layer_eval.mm -o build/layer-eval
	nice -n 10 ./build/layer-eval

.PHONY: qwen-layers qwen-layer-native qwen-layer-check qwen-layer-controls
qwen-layers: qwen-layer-compile
	$(MAKE) qwen-layer-native

qwen-layer-native:
	cp models/qwen3/tokenizer.json models/qwen3/LICENSE build/qwen-layers/
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen-layers experiments/qwen/quantized.mm -o build/qwen-layers/qwen
	./build/qwen-layers/qwen --export
	python3 experiments/pack/library.py build/qwen-layers/qwen.archive

# Run after layer-verify and layer-held, including the equal-size E30 control.
qwen-layer-check: qwen-layer-native
	@test -f build/qwen-q4/qwen.archive && test -f build/qwen-q4/qwen.metallib || $(MAKE) qwen-quant-native
	nice -n 10 ./build/qwen-layers/qwen --check
	nice -n 10 python3 experiments/qwen/test_quant_image.py --layers
	otool -L build/qwen-layers/qwen

qwen-layer-controls:
	$(MAKE) qwen-mix-controls
	nice -n 10 $(MAKE) qwen-mix
	nice -n 10 python3 experiments/qwen/test_mixed.py
	nice -n 10 python3 experiments/qwen/test_quant_image.py --mixed

# E32. Offline allocation, calibration and validation only.
.PHONY: qwen-sens-scan
qwen-sens-scan:
	@test -f build/qwen-q4/weights.q4 && test -f build/qwen-q8/weights.q8 && test -f build/qwen-q4/layout.h || $(MAKE) qwen-quant-compile
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen-q4 experiments/qwen/sensitivity_scan.mm -o build/sensitivity-scan
	nice -n 10 ./build/sensitivity-scan > build/sensitivity-scan.csv
	cat build/sensitivity-scan.csv

.PHONY: qwen-sens-rank
qwen-sens-rank:
	@test -f build/qwen-mixed/weights.mix || $(MAKE) qwen-mix-compile
	@test -f build/qwen-layers/weights.layers || $(MAKE) qwen-layer-compile
	python3 scripts/qwen_sensitivity.py --propose build/sensitivity-scan.csv > build/sensitivity-proposals.txt
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen-q4 experiments/qwen/sensitivity_eval.mm -o build/sensitivity-rank
	nice -n 10 ./build/sensitivity-rank rank

.PHONY: qwen-sens-compile qwen-sens-verify qwen-sens-held
qwen-sens-compile: build/qwen-pack.dylib
	experiments/qwen/fetch.sh
	nice -n 10 python3 experiments/qwen/compile.py --sensitivity experiments/qwen/sensitivity.json

qwen-sens-verify: qwen-sens-compile
	@test -f build/qwen-q4/weights.q4 && test -f build/qwen-q8/weights.q8 && test -f build/qwen-q4/manifest.json && test -f build/qwen-q8/manifest.json || $(MAKE) qwen-quant-compile
	nice -n 10 python3 experiments/qwen/test_layers.py --sensitivity
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen-sensitivity experiments/qwen/sensitivity_eval.mm -o build/sensitivity-eval
	nice -n 10 ./build/sensitivity-eval parity

# The held stage consumes the exact executable and weights from the parity stage.
qwen-sens-held:
	nice -n 10 ./build/sensitivity-eval held

.PHONY: qwen-sensitivity qwen-sens-native qwen-sens-check qwen-sens-controls
qwen-sensitivity: qwen-sens-compile
	$(MAKE) qwen-sens-native

qwen-sens-native:
	cp models/qwen3/tokenizer.json models/qwen3/LICENSE build/qwen-sensitivity/
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen-sensitivity experiments/qwen/quantized.mm -o build/qwen-sensitivity/qwen
	./build/qwen-sensitivity/qwen --export
	python3 experiments/pack/library.py build/qwen-sensitivity/qwen.archive

qwen-sens-check: qwen-sens-native
	@test -f build/qwen-q4/qwen.archive && test -f build/qwen-q4/qwen.metallib || $(MAKE) qwen-quant-native
	nice -n 10 ./build/qwen-sensitivity/qwen --check
	nice -n 10 python3 experiments/qwen/test_quant_image.py --sensitivity
	otool -L build/qwen-sensitivity/qwen

qwen-sens-controls:
	$(MAKE) qwen-layer-controls
	nice -n 10 $(MAKE) qwen-layers
	nice -n 10 python3 experiments/qwen/test_layers.py
	nice -n 10 python3 experiments/qwen/test_quant_image.py --layers

# Correctness-only reasoning stages reuse verified E27/E30 deployments.
.PHONY: qwen-reason
qwen-reason: build/qwen-reason
	nice -n 10 ./build/qwen-reason $(STAGE)

build/qwen-reason: experiments/qwen/reason.mm $(wildcard experiments/qwen/*.hpp) build/qwen/layout.h
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen experiments/qwen/reason.mm -o $@

.PHONY: qwen-reason-mixed
qwen-reason-mixed: build/qwen-reason-mixed
	nice -n 10 ./build/qwen-reason-mixed $(STAGE)

build/qwen-reason-mixed: experiments/qwen/reason.mm $(wildcard experiments/qwen/*.hpp) build/qwen-mixed/layout.h
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen-mixed experiments/qwen/reason.mm -o $@

.PHONY: qwen-reason-cli
qwen-reason-cli: build/qwen-reason build/qwen-reason-mixed
	nice -n 10 python3 -B scripts/test_qwen_requests.py

.PHONY: qwen-tools-study
qwen-tools-study: build/qwen-tools
	nice -n 10 ./build/qwen-tools --study

build/qwen-tools: experiments/qwen/tools.mm $(wildcard experiments/qwen/*.hpp) build/qwen/layout.h
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen experiments/qwen/tools.mm -o $@

.PHONY: qwen-tools-select
qwen-tools-select: build/qwen-tools
	nice -n 10 ./build/qwen-tools --select --study

.PHONY: qwen-decision-cli
qwen-decision-cli: build/qwen-reason build/qwen-tools
	nice -n 10 python3 -B scripts/test_qwen_decision_cli.py

VM := experiments/vm
VM_IMAGES := $(patsubst $(VM)/programs/%.asm,build/vm/%.rvm,$(wildcard $(VM)/programs/*.asm))
.PHONY: vm
vm: build/vm/run build/vm/runtime.metal $(VM_IMAGES)

build/vm/run: $(VM)/main.mm $(VM)/native.hpp $(VM)/cpu.hpp $(VM)/abi.h $(VM)/ops.inc $(wildcard experiments/qwen/*.hpp) build/qwen/layout.h
	mkdir -p build/vm
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -Ibuild/qwen $< -o $@

build/vm/runtime.metal: $(VM)/abi.h $(VM)/ops.inc $(VM)/interpreter.metal
	mkdir -p build/vm
	xcrun clang -E -P -x c++ $< -o $@
	cat $(VM)/interpreter.metal >> $@

build/vm/%.rvm: $(VM)/programs/%.asm $(VM)/ops.inc $(VM)/assemble.py
	mkdir -p build/vm
	python3 -B $(VM)/assemble.py $< $@

.PHONY: vm-native
vm-native: vm
	build/vm/run --export
	python3 -B experiments/pack/library.py build/vm/vm.archive

.PHONY: head-check
head-check: build/ane/head
	$(CXX) -std=c++17 -Wall -Wextra -fobjc-arc -fsyntax-only experiments/ane/project.mm
	build/ane/head

build/ane/head: experiments/ane/head.mm experiments/ane/runtime.hpp experiments/ane/fixture.hpp
	mkdir -p build/ane
	$(CXX) $(FLAGS) -framework IOSurface $< -o $@

build/ane/query: experiments/ane/head.mm experiments/ane/runtime.hpp experiments/ane/fixture.hpp
	mkdir -p build/ane
	$(CXX) $(FLAGS) -DFULL_QUERY -framework IOSurface $< -o $@

Q4 := experiments/q4
LLAMA_ROOT ?= /opt/homebrew/opt/llama.cpp
GGML_ROOT ?= /opt/homebrew/opt/ggml
build/q4/oracle: $(Q4)/oracle.cpp $(Q4)/protocol.hpp
	mkdir -p build/q4
	$(CXX) -std=c++20 -O3 -Wno-deprecated-declarations -I$(LLAMA_ROOT)/include -I$(GGML_ROOT)/include $< -L$(LLAMA_ROOT)/lib -L$(GGML_ROOT)/lib -lllama -lggml -lggml-base -o $@

build/q4/target: $(Q4)/target.mm $(Q4)/replay.hpp $(Q4)/protocol.hpp $(Q4)/target.metal build/q4/layout.hpp
	$(CXX) $(FLAGS) -Ibuild/q4 $< -o $@

build/q4/protocol-test: $(Q4)/protocol_test.cpp $(Q4)/protocol.hpp
	mkdir -p build/q4
	$(CXX) -std=c++20 -O2 -Wall -Wextra $< -o $@

# E54 snapshot built with exactly its original program and shader. Run from build/q4/ref.
Q4_BASE := e8bf330802c1492055b4c386751ba219d241c6bb
build/q4/ref/target: build/q4/layout.hpp Makefile
	mkdir -p build/q4/ref/experiments/q4
	for f in target.mm target.metal protocol.hpp; do git show $(Q4_BASE):$(Q4)/$$f > build/q4/ref/$(Q4)/$$f || exit 1; done
	$(CXX) $(FLAGS) -Ibuild/q4 build/q4/ref/$(Q4)/target.mm -o $@

build/ane/segment: experiments/ane/segment.mm experiments/ane/segment.metal experiments/ane/runtime.hpp experiments/ane/fixture.hpp
	mkdir -p build/ane
	$(CXX) $(FLAGS) -DFULL_QUERY -framework IOSurface $< -o $@

build/q4/operators: $(Q4)/operators.mm $(Q4)/meter.hpp $(Q4)/target.mm $(Q4)/replay.hpp $(Q4)/protocol.hpp $(Q4)/target.metal build/q4/layout.hpp
	$(CXX) $(FLAGS) -Ibuild/q4 $< -o $@

build/q4/lab: $(Q4)/target.mm $(Q4)/replay.hpp $(Q4)/protocol.hpp $(Q4)/target.metal build/q4/layout.hpp
	$(CXX) $(FLAGS) -DQ4_LAB -Ibuild/q4 $< -o $@

# Last pre-profiling Qwen4 engine. Run in its own directory for the matching shader.
Q4_E59 := 56bb86dc14de68e0595e59ee905f920e97f23570
build/q4/e59/target: build/q4/layout.hpp Makefile
	mkdir -p build/q4/e59/experiments/q4
	for f in target.mm target.metal protocol.hpp; do git show $(Q4_E59):$(Q4)/$$f > build/q4/e59/$(Q4)/$$f || exit 1; done
	$(CXX) $(FLAGS) -Ibuild/q4 build/q4/e59/$(Q4)/target.mm -o $@

build/q4/draft_layout.hpp: $(Q4)/compile_draft.py $(Q4)/compile.py
	python3 -B $(Q4)/compile_draft.py

build/q4/flash build/q4/flashlab: $(Q4)/target.mm $(Q4)/replay.hpp $(Q4)/protocol.hpp $(Q4)/target.metal $(Q4)/dflash.hpp $(Q4)/draft_reference.hpp build/q4/layout.hpp build/q4/draft_layout.hpp
	$(CXX) $(FLAGS) -DQ4_FLASH $(if $(filter %flashlab,$@),-DQ4_LAB,) -Ibuild/q4 $< -o $@

build/q4/windows: $(Q4)/windows.mm $(Q4)/target.mm $(Q4)/replay.hpp $(Q4)/protocol.hpp $(Q4)/target.metal $(Q4)/dflash.hpp $(Q4)/draft_reference.hpp build/q4/layout.hpp build/q4/draft_layout.hpp
	$(CXX) $(FLAGS) -DQ4_FLASH -Ibuild/q4 $< -o $@

AOT := build/aot/qwen
AOT_FLAGS := $(FLAGS) -DAIOS_AOT -mcpu=native -mmacosx-version-min=26.0 -iquote $(AOT) -iquote experiments/qwen
.PHONY: qwen-aot qwen-aot-test
qwen-aot:
	python3 -B experiments/aot/lower.py
	cp models/qwen3/tokenizer.json models/qwen3/LICENSE $(AOT)/
	$(CXX) $(AOT_FLAGS) experiments/aot/main.mm -o $(AOT)/run
	$(AOT)/run --export
	python3 -B experiments/pack/library.py $(AOT)/qwen.archive
	$(AOT)/run --raw "The capital of France is" 4
	otool -L $(AOT)/run

qwen-aot-test: qwen-aot
	$(CXX) $(AOT_FLAGS) -DAOT_TEST experiments/aot/main.mm -o $(AOT)/check-aot
	$(AOT)/check-aot
	python3 -B experiments/aot/standalone.py

.PHONY: qwen-aot-debug
qwen-aot-debug:
	$(CXX) $(AOT_FLAGS) -DAOT_TEST experiments/aot/main.mm -o $(AOT)/check-aot
	$(AOT)/check-aot

BIG := build/aot/8b
BIG_FLAGS := $(FLAGS) -DAIOS_AOT -mcpu=native -mmacosx-version-min=26.0 -iquote $(BIG) -iquote experiments/qwen
.PHONY: aot-8b aot-8b-test
aot-8b:
	python3 -B -u experiments/aot/big.py
	$(CXX) $(BIG_FLAGS) experiments/aot/main.mm -o $(BIG)/run
	$(BIG)/run --export
	python3 -B experiments/pack/library.py $(BIG)/qwen.archive
	otool -L $(BIG)/run
	$(BIG)/run --raw "The capital of France is" 6

aot-8b-test: aot-8b
	$(CXX) $(BIG_FLAGS) -DAOT_TEST experiments/aot/main.mm -o $(BIG)/check-aot
	$(BIG)/check-aot

.PHONY: qwen4-block
qwen4-block:
	python3 -B experiments/aot/block.py
	$(CXX) $(FLAGS) -iquote build/aot/block experiments/aot/block.mm -o build/aot/block/check-block
	build/aot/block/check-block

.PHONY: aot-arm
aot-arm:
	python3 -B experiments/aot/arm.py
	xcrun clang -arch arm64 -mmacosx-version-min=26.0 -c $(BIG)/rows.S -o $(BIG)/rows.o
	xcrun otool -tv $(BIG)/rows.o
	$(CXX) -std=c++20 -O3 -fobjc-arc -mcpu=native -Wall -Wextra -framework Foundation -DAIOS_ARM_IMAGE -iquote $(BIG) -iquote experiments/qwen experiments/aot/arm.mm $(BIG)/rows.o -o $(BIG)/arm
	otool -L $(BIG)/arm
	$(BIG)/arm --check

.PHONY: vm-8b
vm-8b: build/vm/runtime.metal $(VM_IMAGES)
	python3 -B experiments/aot/replay.py 8b
	python3 -B experiments/aot/score.py
	cp build/vm/choose.rvm $(BIG)/choose.rvm
	cat build/vm/runtime.metal experiments/aot/score.metal > $(BIG)/runtime.metal
	python3 -B experiments/aot/arm.py
	xcrun clang -arch arm64 -mmacosx-version-min=26.0 -c $(BIG)/rows.S -o $(BIG)/rows.o
	$(CXX) $(BIG_FLAGS) -DAOT_VM -DAIOS_ARM_IMAGE $(VM)/main.mm $(BIG)/rows.o -o $(BIG)/reason
	$(BIG)/reason --export
	python3 -B experiments/pack/library.py $(BIG)/vm.archive
	otool -L $(BIG)/reason

.PHONY: vm-8b-test
vm-8b-test: vm-8b vm
	$(CXX) $(filter-out -framework Metal Foundation,$(BIG_FLAGS)) -fsyntax-only -DAOT_TEST experiments/aot/main.mm
	nice -n 10 python3 -B experiments/aot/test_vm.py release

.PHONY: aot-syntax
aot-syntax:
	$(CXX) $(filter-out -framework Metal Foundation,$(AOT_FLAGS)) -fsyntax-only -DAOT_TEST experiments/aot/main.mm
	$(CXX) $(filter-out -framework Metal Foundation,$(BIG_FLAGS)) -fsyntax-only -DAOT_TEST experiments/aot/main.mm

.PHONY: replay-small replay-big
replay-small:
	python3 -B experiments/aot/replay.py qwen
	$(CXX) $(AOT_FLAGS) experiments/aot/main.mm -o $(AOT)/run
	$(AOT)/run --export
	python3 -B experiments/pack/library.py $(AOT)/qwen.archive
	$(CXX) $(AOT_FLAGS) -DAOT_TEST experiments/aot/main.mm -o $(AOT)/check-aot
	$(CXX) $(AOT_FLAGS) -DAOT_TEST -DAOT_SPLIT experiments/aot/main.mm -o $(AOT)/check-split
	nice -n 10 $(AOT)/check-aot
	nice -n 10 $(AOT)/check-split
	nice -n 10 python3 -B experiments/aot/standalone.py

replay-big:
	python3 -B experiments/aot/replay.py 8b
	$(CXX) $(BIG_FLAGS) experiments/aot/main.mm -o $(BIG)/run
	$(BIG)/run --export
	python3 -B experiments/pack/library.py $(BIG)/qwen.archive
	$(CXX) $(BIG_FLAGS) -DAOT_TEST experiments/aot/main.mm -o $(BIG)/check-aot
	$(CXX) $(BIG_FLAGS) -DAOT_TEST -DAOT_SPLIT experiments/aot/main.mm -o $(BIG)/check-split
	nice -n 10 $(BIG)/check-aot
	nice -n 10 $(BIG)/check-split

.PHONY: replay-vm
replay-vm: vm-8b vm-native
	$(CXX) $(BIG_FLAGS) -DAOT_VM -DAIOS_ARM_IMAGE -DAOT_SPLIT $(VM)/main.mm $(BIG)/rows.o -o $(BIG)/reason-split
	nice -n 10 python3 -B scripts/test_vm_native.py
	nice -n 10 python3 -B experiments/aot/test_vm.py replay

.PHONY: replay-legacy-export
replay-legacy-export: build/qwen/layout.h
	mkdir -p build/aot/legacy
	$(CXX) $(FLAGS) -mcpu=native -mmacosx-version-min=26.0 -iquote build/qwen experiments/qwen/main.mm -o build/aot/legacy/exporter
	build/aot/legacy/exporter --export
