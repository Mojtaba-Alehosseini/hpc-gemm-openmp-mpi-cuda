# Phase 2 OpenMP variant. Same compiler-picker as serial Makefile.

ifeq ($(origin CC), default)
    ifneq ($(shell command -v icx 2>/dev/null),)
        CC := icx
    else ifneq ($(shell command -v icc 2>/dev/null),)
        CC := icc
    else
        CC := gcc
    endif
endif

BS ?= 64
COMMON := -std=c11 -DNDEBUG -DBS=$(BS) -I../common
WARN   := -Wall -Wextra

ifneq (,$(findstring ic,$(CC)))
    OPT     := -O3 -xHost -qopt-zmm-usage=high
    OMP     := -qopenmp
    REPORT  := -qopt-report=5 -qopt-report-file=gemm_omp.optrpt
else ifneq (,$(findstring clang,$(CC)))
    OPT     := -O3 -march=native -ffast-math
    OMP     := -fopenmp
    REPORT  := -fsave-optimization-record
else
    OPT     := -O3 -march=native -ffast-math -funroll-loops
    OMP     := -fopenmp
    REPORT  := -fopt-info-vec-all=opt.txt
endif

CFLAGS := $(COMMON) $(WARN) $(OPT) $(OMP)

TARGET := gemm_omp
SRC    := gemm_omp.c
HDR    := ../common/gemm_common.h

.PHONY: all clean report show
all: $(TARGET)

$(TARGET): $(SRC) $(HDR) Makefile
	@echo "==> $(CC) $(CFLAGS) $(SRC) -o $@"
	@$(CC) $(CFLAGS) $(SRC) -o $@
	@echo "==> built $@ (CC=$(CC), BS=$(BS))"

report: $(SRC) $(HDR) Makefile
	@$(CC) $(CFLAGS) $(REPORT) $(SRC) -o $(TARGET)
	@ls -la *.optrpt opt.txt 2>/dev/null || true

show:
	@echo "CC=$(CC) BS=$(BS) CFLAGS=$(CFLAGS)"

clean:
	rm -f $(TARGET) *.o *.optrpt opt.txt *.opt.yaml
