PREFIX ?= $(HOME)/.local
BINDIR ?= $(PREFIX)/bin
PYTHON ?= python3
ENGINE_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))

.PHONY: install uninstall check

install:
	mkdir -p $(BINDIR)
	printf '#!/bin/sh\nexec $(PYTHON) "$(ENGINE_DIR)/server.py" "$$@"\n' > $(BINDIR)/bare-openbind0-tpu
	chmod +x $(BINDIR)/bare-openbind0-tpu
	@echo "Installed $(BINDIR)/bare-openbind0-tpu"

uninstall:
	rm -f $(BINDIR)/bare-openbind0-tpu

check:
	$(PYTHON) -m py_compile af3_tpu_pallas.py bench_openbind0_tpu.py bench_core_compute_tpu.py server.py tests/test_openbind0_tpu.py
	$(PYTHON) -m unittest discover -s tests -v
